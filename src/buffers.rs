use std::ffi::{c_void, CStr};
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, RwLock};

use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyCapsule, PyDict, PyTuple};

use xla_ir::{q4_layout, DType};
use xla_runtime::{
    sys, BufferSlice, DeviceContext, GpuEvent, GpuStream, PinnedBuffer, PooledPinnedBuffer,
    ThreeRegionArena, VramArena,
};

use crate::error::{map_ir_err, map_runtime_err, XlaRuntimeError};
use crate::runtime::{PyGpuEvent, PyGpuStream};

/// Send wrapper for a raw immutable pointer borrowed from a pinned Python buffer
/// kept alive outside `py.detach(...)`.
#[derive(Copy, Clone)]
pub struct SendPtr<T>(pub *const T);
// SAFETY: Caller guarantees the backing Python buffer stays alive, unresized,
// and unmutated for the duration of the `py.detach` closure.
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

/// Send wrapper for a raw mutable pointer borrowed from a writable Python buffer
/// kept alive outside `py.detach(...)`.
#[derive(Copy, Clone)]
pub struct SendMutPtr<T>(pub *mut T);
// SAFETY: Caller guarantees exclusive access and that the backing Python buffer
// stays alive and unresized for the duration of the `py.detach` closure.
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

/// RAII wrapper around CPython's `Py_buffer` that correctly handles 0-D scalar buffers
/// where `ndim == 0` and CPython/NumPy legitimately set `shape = NULL`, `strides = NULL`
/// (PyO3 0.30.1's `PyUntypedBuffer::get` rejects null `shape` unconditionally).
pub struct RawPyBuffer {
    raw: Box<ffi::Py_buffer>,
}

impl RawPyBuffer {
    pub fn get(obj: &Bound<'_, PyAny>, writable: bool) -> PyResult<Self> {
        let mut raw = Box::new(ffi::Py_buffer {
            buf: std::ptr::null_mut(),
            obj: std::ptr::null_mut(),
            len: 0,
            itemsize: 0,
            readonly: 0,
            ndim: 0,
            format: std::ptr::null_mut(),
            shape: std::ptr::null_mut(),
            strides: std::ptr::null_mut(),
            suboffsets: std::ptr::null_mut(),
            internal: std::ptr::null_mut(),
        });
        let flags = if writable {
            ffi::PyBUF_FULL
        } else {
            ffi::PyBUF_FULL_RO
        };
        let rc = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), raw.as_mut(), flags) };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        let buf = Self { raw };
        if buf.raw.ndim < 0 {
            return Err(PyBufferError::new_err("Py_buffer has negative ndim"));
        }
        if buf.raw.itemsize <= 0 {
            return Err(PyBufferError::new_err("Py_buffer has non-positive itemsize"));
        }
        if buf.raw.len < 0 {
            return Err(PyBufferError::new_err("Py_buffer has negative length"));
        }
        if buf.raw.ndim > 0 && buf.raw.shape.is_null() {
            return Err(PyBufferError::new_err("Py_buffer has null shape for ndim > 0"));
        }
        Ok(buf)
    }

    #[inline]
    pub fn buf_ptr(&self) -> *mut c_void {
        self.raw.buf
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.raw.len as usize
    }

    #[inline]
    pub fn item_size(&self) -> usize {
        self.raw.itemsize as usize
    }

    #[inline]
    pub fn item_count(&self) -> usize {
        self.len_bytes() / self.item_size()
    }

    #[inline]
    pub fn readonly(&self) -> bool {
        self.raw.readonly != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub fn ndim(&self) -> usize {
        self.raw.ndim as usize
    }

    #[inline]
    pub fn format(&self) -> &CStr {
        if self.raw.format.is_null() {
            c"B"
        } else {
            unsafe { CStr::from_ptr(self.raw.format) }
        }
    }

    pub fn shape(&self) -> Vec<usize> {
        if self.raw.ndim == 0 || self.raw.shape.is_null() {
            return Vec::new();
        }
        let s = unsafe { std::slice::from_raw_parts(self.raw.shape, self.raw.ndim as usize) };
        s.iter().map(|&d| d.max(0) as usize).collect()
    }

    #[inline]
    pub fn is_c_contiguous(&self) -> bool {
        unsafe { ffi::PyBuffer_IsContiguous(self.raw.as_ref(), b'C' as std::ffi::c_char) != 0 }
    }
}

impl Drop for RawPyBuffer {
    fn drop(&mut self) {
        unsafe {
            ffi::PyBuffer_Release(self.raw.as_mut());
        }
    }
}

/// Zero-copy borrowed immutable byte view over a C-contiguous Python buffer.
pub struct BorrowedBytes {
    buf: RawPyBuffer,
    ptr: *const u8,
    len: usize,
}

impl BorrowedBytes {
    pub fn from_obj(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let buf = RawPyBuffer::get(obj, false)?;
        if !buf.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "expected a C-contiguous buffer (call np.ascontiguousarray first)",
            ));
        }
        let len = buf.len_bytes();
        let ptr = buf.buf_ptr() as *const u8;
        Ok(Self { buf, ptr, len })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn format(&self) -> &CStr {
        self.buf.format()
    }

    #[inline]
    pub fn item_size(&self) -> usize {
        self.buf.item_size()
    }

    #[inline]
    pub fn send_ptr(&self) -> SendPtr<u8> {
        SendPtr(self.ptr)
    }

    /// SAFETY: Caller must ensure the buffer is not mutated while the slice is live.
    #[inline]
    pub unsafe fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

/// Zero-copy borrowed mutable byte view over a writable C-contiguous Python buffer.
pub struct BorrowedMutBytes {
    _buf: RawPyBuffer,
    ptr: *mut u8,
    len: usize,
}

impl BorrowedMutBytes {
    pub fn from_obj(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let buf = RawPyBuffer::get(obj, true)?;
        if buf.readonly() {
            return Err(PyBufferError::new_err("expected a writable buffer"));
        }
        if !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("expected a C-contiguous buffer"));
        }
        let len = buf.len_bytes();
        let ptr = buf.buf_ptr() as *mut u8;
        Ok(Self {
            _buf: buf,
            ptr,
            len,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn send_mut_ptr(&self) -> SendMutPtr<u8> {
        SendMutPtr(self.ptr)
    }
}

/// Element types supported for typed zero-copy buffer borrowing.
pub trait BufferElem: Copy + 'static {
    const TYPE_NAME: &'static str;
    fn format_matches(fmt: &CStr, item_size: usize) -> bool;
}

fn strip_endian(s: &str) -> Option<&str> {
    if let Some(rest) = s.strip_prefix(['=', '<', '@']) {
        Some(rest)
    } else if s.starts_with('>') {
        None
    } else {
        Some(s)
    }
}

impl BufferElem for f32 {
    const TYPE_NAME: &'static str = "float32";
    fn format_matches(fmt: &CStr, item_size: usize) -> bool {
        item_size == 4
            && fmt
                .to_str()
                .ok()
                .and_then(strip_endian)
                .is_some_and(|c| c == "f")
    }
}

impl BufferElem for u16 {
    const TYPE_NAME: &'static str = "float16/uint16";
    fn format_matches(fmt: &CStr, item_size: usize) -> bool {
        item_size == 2
            && fmt
                .to_str()
                .ok()
                .and_then(strip_endian)
                .is_some_and(|c| c == "e" || c == "H")
    }
}

impl BufferElem for i8 {
    const TYPE_NAME: &'static str = "int8";
    fn format_matches(fmt: &CStr, item_size: usize) -> bool {
        item_size == 1
            && fmt
                .to_str()
                .ok()
                .and_then(strip_endian)
                .is_some_and(|c| c == "b")
    }
}

impl BufferElem for u8 {
    const TYPE_NAME: &'static str = "uint8";
    fn format_matches(fmt: &CStr, item_size: usize) -> bool {
        item_size == 1
            && fmt
                .to_str()
                .ok()
                .and_then(strip_endian)
                .is_some_and(|c| c == "B")
    }
}

impl BufferElem for u32 {
    const TYPE_NAME: &'static str = "uint32";
    fn format_matches(fmt: &CStr, item_size: usize) -> bool {
        item_size == 4
            && fmt
                .to_str()
                .ok()
                .and_then(strip_endian)
                .is_some_and(|c| c == "I" || c == "L")
    }
}

impl BufferElem for i32 {
    const TYPE_NAME: &'static str = "int32";
    fn format_matches(fmt: &CStr, item_size: usize) -> bool {
        item_size == 4
            && fmt
                .to_str()
                .ok()
                .and_then(strip_endian)
                .is_some_and(|c| c == "i" || c == "l")
    }
}

/// Zero-copy borrowed typed slice over a C-contiguous Python buffer.
pub struct BorrowedSlice<T: BufferElem> {
    buf: RawPyBuffer,
    ptr: *const T,
    len: usize,
    shape: Vec<usize>,
    _marker: PhantomData<[T]>,
}

impl<T: BufferElem> BorrowedSlice<T> {
    pub fn from_obj(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let buf = RawPyBuffer::get(obj, false)?;
        let item_size = buf.item_size();
        let fmt = buf.format();
        if !T::format_matches(fmt, item_size) {
            return Err(PyTypeError::new_err(format!(
                "expected contiguous {} buffer, got format={:?} item_size={}",
                T::TYPE_NAME,
                fmt,
                item_size
            )));
        }
        if !buf.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "expected a C-contiguous {} buffer (call np.ascontiguousarray first)",
                T::TYPE_NAME
            )));
        }
        let len = buf.item_count();
        let ptr = buf.buf_ptr() as *const T;
        if len > 0 && !(ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
            return Err(PyValueError::new_err(format!(
                "buffer pointer {:p} is not aligned for {}",
                ptr,
                T::TYPE_NAME
            )));
        }
        let shape = buf.shape();
        Ok(Self {
            buf,
            ptr,
            len,
            shape,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[inline]
    pub fn send_ptr(&self) -> SendPtr<T> {
        SendPtr(self.ptr)
    }

    /// SAFETY: Caller must guarantee the buffer is not mutated while the slice is live.
    #[inline]
    pub unsafe fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Keep reference to ensure `_buf` isn't flagged unused.
    #[allow(dead_code)]
    pub fn byte_len(&self) -> usize {
        self.buf.len_bytes()
    }
}

/// Borrow a `float16` buffer specifically checking format `"e"` (strict dtype check).
pub fn borrow_f16_as_u16(obj: &Bound<'_, PyAny>) -> PyResult<BorrowedSlice<u16>> {
    let buf = RawPyBuffer::get(obj, false)?;
    let fmt_ok = buf
        .format()
        .to_str()
        .ok()
        .and_then(strip_endian)
        .is_some_and(|c| c == "e");
    if !fmt_ok || buf.item_size() != 2 {
        return Err(PyTypeError::new_err(format!(
            "expected float16 buffer, got format={:?} item_size={}",
            buf.format(),
            buf.item_size()
        )));
    }
    drop(buf);
    BorrowedSlice::<u16>::from_obj(obj)
}

/// Extended dtype for GPU `DeviceBuffer` objects (covers IR dtypes + integer interop dtypes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferDType {
    F32,
    F16,
    I8,
    U8,
    U32,
    I32,
    Q4Block { group_size: usize },
}

impl BufferDType {
    pub fn from_ir_dtype(dt: DType) -> Self {
        match dt {
            DType::F32 => BufferDType::F32,
            DType::F16 => BufferDType::F16,
            DType::I8 => BufferDType::I8,
            DType::Q4Block { group_size } => BufferDType::Q4Block { group_size },
        }
    }

    pub fn to_ir_dtype(self) -> Option<DType> {
        match self {
            BufferDType::F32 => Some(DType::F32),
            BufferDType::F16 => Some(DType::F16),
            BufferDType::I8 => Some(DType::I8),
            BufferDType::Q4Block { group_size } => Some(DType::Q4Block { group_size }),
            BufferDType::U8 | BufferDType::U32 | BufferDType::I32 => None,
        }
    }

    pub fn element_bytes(self) -> Option<usize> {
        match self {
            BufferDType::F32 | BufferDType::U32 | BufferDType::I32 => Some(4),
            BufferDType::F16 => Some(2),
            BufferDType::I8 | BufferDType::U8 => Some(1),
            BufferDType::Q4Block { .. } => None,
        }
    }

    pub fn storage_bytes(self, numel: usize) -> PyResult<usize> {
        match self {
            BufferDType::F32 | BufferDType::U32 | BufferDType::I32 => {
                numel.checked_mul(4).ok_or_else(|| PyValueError::new_err("byte size overflow"))
            }
            BufferDType::F16 => {
                numel.checked_mul(2).ok_or_else(|| PyValueError::new_err("byte size overflow"))
            }
            BufferDType::I8 | BufferDType::U8 => Ok(numel),
            BufferDType::Q4Block { group_size } => Ok(q4_layout(numel, group_size)
                .map_err(map_ir_err)?
                .total_bytes),
        }
    }

    pub fn dtype_name(self) -> String {
        match self {
            BufferDType::F32 => "float32".into(),
            BufferDType::F16 => "float16".into(),
            BufferDType::I8 => "int8".into(),
            BufferDType::U8 => "uint8".into(),
            BufferDType::U32 => "uint32".into(),
            BufferDType::I32 => "int32".into(),
            BufferDType::Q4Block { group_size } => format!("q4_g{group_size}"),
        }
    }

    pub fn numpy_typestr(self) -> Option<&'static str> {
        match self {
            BufferDType::F32 => Some("<f4"),
            BufferDType::F16 => Some("<f2"),
            BufferDType::I8 => Some("|i1"),
            BufferDType::U8 => Some("|u1"),
            BufferDType::U32 => Some("<u4"),
            BufferDType::I32 => Some("<i4"),
            BufferDType::Q4Block { .. } => None,
        }
    }

    pub fn numpy_dtype_name(self) -> Option<&'static str> {
        match self {
            BufferDType::F32 => Some("float32"),
            BufferDType::F16 => Some("float16"),
            BufferDType::I8 => Some("int8"),
            BufferDType::U8 => Some("uint8"),
            BufferDType::U32 => Some("uint32"),
            BufferDType::I32 => Some("int32"),
            BufferDType::Q4Block { .. } => None,
        }
    }

    pub fn dlpack_type(self) -> Option<(u8, u8, u16)> {
        // (code, bits, lanes): kDLInt=0, kDLUInt=1, kDLFloat=2
        match self {
            BufferDType::F32 => Some((2, 32, 1)),
            BufferDType::F16 => Some((2, 16, 1)),
            BufferDType::I8 => Some((0, 8, 1)),
            BufferDType::U8 => Some((1, 8, 1)),
            BufferDType::U32 => Some((1, 32, 1)),
            BufferDType::I32 => Some((0, 32, 1)),
            BufferDType::Q4Block { .. } => None,
        }
    }

    pub fn from_str_name(s: &str) -> PyResult<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "f32" | "float32" | "<f4" | "=f4" | "f" => Ok(BufferDType::F32),
            "f16" | "float16" | "<f2" | "=f2" | "e" => Ok(BufferDType::F16),
            "i8" | "int8" | "|i1" | "i1" | "b" => Ok(BufferDType::I8),
            "u8" | "uint8" | "|u1" | "u1" => Ok(BufferDType::U8),
            "u32" | "uint32" | "<u4" | "=u4" => Ok(BufferDType::U32),
            "i32" | "int32" | "<i4" | "=i4" => Ok(BufferDType::I32),
            _ if lower.starts_with("q4_g") => {
                let gs: usize = lower[4..].parse().map_err(|_| {
                    PyValueError::new_err(format!("invalid Q4 dtype string: {s:?}"))
                })?;
                DType::q4(gs).map_err(map_ir_err)?;
                Ok(BufferDType::Q4Block { group_size: gs })
            }
            _ => Err(PyTypeError::new_err(format!("unsupported dtype: {s:?}"))),
        }
    }

    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(s) = obj.extract::<String>() {
            return Self::from_str_name(&s);
        }
        // Check if it is an xla1080 DType-like object via attribute (avoids circular dependency before Phase 2)
        if let Ok(dt_attr) = obj.getattr("_is_xla_dtype") {
            if dt_attr.extract::<bool>().unwrap_or(false) {
                let name: String = obj.getattr("name")?.extract()?;
                return Self::from_str_name(&name);
            }
        }
        // Accept numpy dtype or numpy scalar class (`np.float32`, `np.dtype('float32')`, etc.)
        let np = obj.py().import("numpy")?;
        let np_dt = np.call_method1("dtype", (obj,))?;
        let name: String = np_dt.getattr("name")?.extract()?;
        Self::from_str_name(&name)
    }

    pub fn from_buffer_format(fmt: &CStr, item_size: usize) -> PyResult<Self> {
        let s = fmt
            .to_str()
            .map_err(|_| PyTypeError::new_err("non-UTF8 buffer format"))?;
        let code = strip_endian(s).ok_or_else(|| {
            PyTypeError::new_err(format!("big-endian buffer format {s:?} is not supported"))
        })?;
        match (code, item_size) {
            ("f", 4) => Ok(BufferDType::F32),
            ("e", 2) => Ok(BufferDType::F16),
            ("b", 1) => Ok(BufferDType::I8),
            ("B", 1) => Ok(BufferDType::U8),
            ("I" | "L", 4) => Ok(BufferDType::U32),
            ("i" | "l", 4) => Ok(BufferDType::I32),
            _ => Err(PyTypeError::new_err(format!(
                "unsupported buffer dtype: format={s:?}, item_size={item_size}"
            ))),
        }
    }
}

/// Allocate an uninitialized C-contiguous NumPy array of `(shape, dtype_name)`.
pub fn alloc_numpy_array<'py>(
    py: Python<'py>,
    shape: &[usize],
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let py_shape = PyTuple::new(py, shape)?;
    np.call_method1("empty", (py_shape, dtype_name))
}

/// Shared arena provenance handle keeping the underlying CUDA memory alive.
#[derive(Clone)]
pub enum ArenaBacking {
    Vram(Arc<RwLock<VramArena>>),
    ThreeRegion(Arc<ThreeRegionArena>),
    PlannedStep(Arc<xla_codegen::PlannedTrainingStep>),
}

impl ArenaBacking {
    pub fn with_arena<R>(&self, f: impl FnOnce(&VramArena) -> PyResult<R>) -> PyResult<R> {
        match self {
            ArenaBacking::Vram(lock) => {
                let guard = lock
                    .read()
                    .map_err(|_| XlaRuntimeError::new_err("VramArena lock poisoned"))?;
                f(&guard)
            }
            ArenaBacking::ThreeRegion(tr) => f(tr.arena()),
            ArenaBacking::PlannedStep(ps) => f(ps.arena().arena()),
        }
    }

    pub fn same_arena(&self, other: &ArenaBacking) -> bool {
        match (self, other) {
            (ArenaBacking::Vram(a), ArenaBacking::Vram(b)) => Arc::ptr_eq(a, b),
            (ArenaBacking::ThreeRegion(a), ArenaBacking::ThreeRegion(b)) => Arc::ptr_eq(a, b),
            (ArenaBacking::PlannedStep(a), ArenaBacking::PlannedStep(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    pub fn device_ptr(&self, slice: BufferSlice) -> PyResult<sys::CUdeviceptr> {
        self.with_arena(|arena| arena.device_ptr(slice).map_err(map_runtime_err))
    }

    pub fn validate_slice(&self, slice: BufferSlice) -> PyResult<()> {
        let _ = self.device_ptr(slice)?;
        Ok(())
    }
}

/// Internal storage for `PinnedBuffer` and `PooledPinnedBuffer` tracking active DMA events
/// and Python Buffer Protocol exports.
pub struct PinnedStorage {
    pub buf: Option<PinnedBuffer>,
    pub pooled: Option<PooledPinnedBuffer>,
    pub in_flight: Vec<Arc<GpuEvent>>,
}

impl PinnedStorage {
    pub fn as_pinned(&self) -> PyResult<&PinnedBuffer> {
        if let Some(ref b) = self.buf {
            Ok(b)
        } else if let Some(ref p) = self.pooled {
            Ok(p)
        } else {
            Err(XlaRuntimeError::new_err("pinned buffer has been released"))
        }
    }

    pub fn as_pinned_mut(&mut self) -> PyResult<&mut PinnedBuffer> {
        if let Some(ref mut b) = self.buf {
            Ok(b)
        } else if let Some(ref mut p) = self.pooled {
            Ok(p)
        } else {
            Err(XlaRuntimeError::new_err("pinned buffer has been released"))
        }
    }

    pub fn sync_in_flight(&mut self) -> PyResult<()> {
        let mut first_err = None;
        for ev in self.in_flight.drain(..) {
            if let Ok(false) = ev.is_complete() {
                if let Err(e) = ev.synchronize() {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(map_runtime_err(e)),
            None => Ok(()),
        }
    }

    pub fn prune_completed(&mut self) {
        self.in_flight
            .retain(|ev| matches!(ev.is_complete(), Ok(false)));
    }
}

impl Drop for PinnedStorage {
    fn drop(&mut self) {
        // Ensure any queued async DMA targeting this host buffer completes before freeing
        // or returning it to the PinnedBufferPool.
        let _ = self.sync_in_flight();
        self.pooled.take();
        self.buf.take();
    }
}

/// Keep-alive handle for an in-flight asynchronous DMA transfer backed by a `PinnedBuffer`.
///
/// Synchronizes the completion event on `Drop` if still pending so pinned host memory and
/// device VRAM cannot be freed or mutated while the GPU DMA engine is active.
#[pyclass(name = "AsyncTransfer")]
pub struct PyAsyncTransfer {
    event: Arc<GpuEvent>,
    _pinned: Arc<Mutex<PinnedStorage>>,
    _backing: ArenaBacking,
    // MUST remain last for CUDA drop order safety.
    #[allow(dead_code)]
    ctx: Arc<DeviceContext>,
}

impl PyAsyncTransfer {
    pub fn new(
        event: Arc<GpuEvent>,
        pinned: Arc<Mutex<PinnedStorage>>,
        backing: ArenaBacking,
        ctx: Arc<DeviceContext>,
    ) -> Self {
        Self {
            event,
            _pinned: pinned,
            _backing: backing,
            ctx,
        }
    }
}

#[pymethods]
impl PyAsyncTransfer {
    /// Block the calling thread until the async DMA transfer completes (releases the GIL).
    pub fn wait(&self, py: Python<'_>) -> PyResult<()> {
        let ev = Arc::clone(&self.event);
        py.detach(move || ev.synchronize().map_err(map_runtime_err))
    }

    /// Alias for `wait()`.
    pub fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        self.wait(py)
    }

    /// Non-blocking check returning `True` if the transfer has finished.
    pub fn is_complete(&self) -> PyResult<bool> {
        self.event.is_complete().map_err(map_runtime_err)
    }

    /// Enqueue a GPU-side wait for this transfer on `stream` without blocking the host.
    pub fn stream_wait(&self, stream: &PyGpuStream) -> PyResult<()> {
        let target = stream.inner_stream();
        self.event.stream_wait(target).map_err(map_runtime_err)
    }

    /// Completion `GpuEvent` recorded after the DMA copy.
    #[getter]
    pub fn event(&self) -> PyGpuEvent {
        PyGpuEvent::from_arc(Arc::clone(&self.event), Arc::clone(&self.ctx))
    }
}

impl Drop for PyAsyncTransfer {
    fn drop(&mut self) {
        if let Ok(false) = self.event.is_complete() {
            let _ = self.event.synchronize();
        }
    }
}

// ============================================================================
// DLPack C ABI (Version 0.x `dltensor` capsule)
// ============================================================================

const K_DL_CUDA: i32 = 2;
const DLPACK_NAME: &CStr = c"dltensor";

#[repr(C)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

struct DlPackManagerCtx {
    _shape: Vec<i64>,
    _strides: Vec<i64>,
    _backing: ArenaBacking,
    // MUST remain last for CUDA drop order safety.
    _ctx: Arc<DeviceContext>,
}

unsafe extern "C" fn dlpack_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    let m = unsafe { Box::from_raw(managed) };
    if !m.manager_ctx.is_null() {
        let _ = unsafe { Box::from_raw(m.manager_ctx as *mut DlPackManagerCtx) };
    }
}

unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    // Per DLPack protocol: if consumer renamed the capsule (e.g. to "used_dltensor"),
    // the consumer owns calling `deleter`. Only delete when name is still "dltensor".
    if unsafe { ffi::PyCapsule_IsValid(capsule, DLPACK_NAME.as_ptr()) } != 0 {
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, DLPACK_NAME.as_ptr()) };
        if !ptr.is_null() {
            let managed = ptr as *mut DLManagedTensor;
            if let Some(deleter) = unsafe { (*managed).deleter } {
                unsafe { deleter(managed) };
            }
        }
    }
}

fn c_contiguous_strides(shape: &[usize]) -> Vec<i64> {
    let mut strides = vec![0i64; shape.len()];
    let mut acc: i64 = 1;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i] as i64);
    }
    strides
}

/// Bounds-checked GPU buffer view holding an `Arc` keep-alive to its owning arena and
/// `DeviceContext`, supporting zero-copy `__cuda_array_interface__` v3 and DLPack interop.
#[pyclass(name = "DeviceBuffer")]
#[derive(Clone)]
pub struct PyDeviceBuffer {
    backing: ArenaBacking,
    slice: BufferSlice,
    shape: Vec<usize>,
    dtype: BufferDType,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

impl PyDeviceBuffer {
    pub fn new(
        backing: ArenaBacking,
        slice: BufferSlice,
        shape: Vec<usize>,
        dtype: BufferDType,
        ctx: Arc<DeviceContext>,
    ) -> PyResult<Self> {
        backing.validate_slice(slice)?;
        let numel: usize = shape.iter().try_fold(1usize, |a, &d| {
            a.checked_mul(d)
                .ok_or_else(|| PyValueError::new_err("shape numel overflow"))
        })?;
        let needed = dtype.storage_bytes(numel)?;
        if slice.len < needed {
            return Err(PyValueError::new_err(format!(
                "buffer slice too small for shape {shape:?} dtype {}: have {} bytes, need {needed}",
                dtype.dtype_name(),
                slice.len
            )));
        }
        Ok(Self {
            backing,
            slice,
            shape,
            dtype,
            ctx,
        })
    }

    pub fn from_raw_slice(
        backing: ArenaBacking,
        slice: BufferSlice,
        ctx: Arc<DeviceContext>,
    ) -> PyResult<Self> {
        backing.validate_slice(slice)?;
        Ok(Self {
            backing,
            slice,
            shape: vec![slice.len],
            dtype: BufferDType::U8,
            ctx,
        })
    }

    #[inline]
    pub fn slice(&self) -> BufferSlice {
        self.slice
    }

    #[inline]
    pub fn backing(&self) -> &ArenaBacking {
        &self.backing
    }

    #[inline]
    pub fn ctx(&self) -> &Arc<DeviceContext> {
        &self.ctx
    }

    #[inline]
    pub fn buffer_dtype(&self) -> BufferDType {
        self.dtype
    }

    pub fn ensure_same_arena(&self, other_backing: &ArenaBacking, label: &str) -> PyResult<()> {
        if !self.backing.same_arena(other_backing) {
            return Err(XlaRuntimeError::new_err(format!(
                "{label}: DeviceBuffer belongs to a different arena"
            )));
        }
        Ok(())
    }

    pub fn ensure_same_device(&self, other_ctx: &Arc<DeviceContext>, label: &str) -> PyResult<()> {
        if !Arc::ptr_eq(&self.ctx, other_ctx)
            && self.ctx.props().ordinal != other_ctx.props().ordinal
        {
            return Err(XlaRuntimeError::new_err(format!(
                "{label}: DeviceBuffer belongs to a different CUDA device"
            )));
        }
        Ok(())
    }

    pub fn resolve_stream<'a>(&'a self, stream: Option<&'a PyGpuStream>) -> &'a GpuStream {
        match stream {
            Some(s) => s.inner_stream(),
            None => self.ctx.compute_stream(),
        }
    }
}

#[pymethods]
impl PyDeviceBuffer {
    #[getter]
    pub fn shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    #[getter]
    pub fn dtype(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(ir_dt) = self.dtype.to_ir_dtype() {
            if let Ok(mod_core) = py.import("xla1080._core") {
                if let Ok(cls) = mod_core.getattr("DType") {
                    let obj = match ir_dt {
                        DType::F32 => cls.getattr("F32")?,
                        DType::F16 => cls.getattr("F16")?,
                        DType::I8 => cls.getattr("I8")?,
                        DType::Q4Block { group_size } => cls.call_method1("q4", (group_size,))?,
                    };
                    return Ok(obj.unbind());
                }
            }
        }
        Ok(self.dtype.dtype_name().into_pyobject(py)?.into_any().unbind())
    }

    #[getter]
    pub fn dtype_name(&self) -> String {
        self.dtype.dtype_name()
    }

    #[getter]
    pub fn nbytes(&self) -> usize {
        self.slice.len
    }

    #[getter]
    pub fn offset(&self) -> usize {
        self.slice.offset
    }

    #[getter]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    #[getter]
    pub fn device_ptr(&self) -> PyResult<u64> {
        self.backing.device_ptr(self.slice)
    }

    #[getter]
    pub fn device_ordinal(&self) -> usize {
        self.ctx.props().ordinal
    }

    /// Bounds-checked byte sub-slice returning a new `uint8` `DeviceBuffer`.
    pub fn subslice(&self, rel_offset: usize, len: usize) -> PyResult<PyDeviceBuffer> {
        let sub = self.slice.subslice(rel_offset, len).map_err(map_runtime_err)?;
        PyDeviceBuffer::from_raw_slice(self.backing.clone(), sub, Arc::clone(&self.ctx))
    }

    /// Zero-copy view with a new shape (and optional dtype).
    #[pyo3(signature = (shape, dtype=None))]
    pub fn reshape(
        &self,
        shape: Vec<usize>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyDeviceBuffer> {
        let dt = match dtype {
            Some(obj) => BufferDType::from_py(obj)?,
            None => self.dtype,
        };
        PyDeviceBuffer::new(
            self.backing.clone(),
            self.slice,
            shape,
            dt,
            Arc::clone(&self.ctx),
        )
    }

    /// Return a zero-copy raw `uint8` 1-D view over the exact bytes of this buffer.
    pub fn as_raw_u8(&self) -> PyResult<PyDeviceBuffer> {
        PyDeviceBuffer::from_raw_slice(self.backing.clone(), self.slice, Arc::clone(&self.ctx))
    }

    /// Zero-copy synchronous H2D copy from a C-contiguous NumPy array / buffer (releases GIL).
    #[pyo3(signature = (array, stream=None))]
    pub fn copy_from_numpy(
        &self,
        py: Python<'_>,
        array: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let borrowed = BorrowedBytes::from_obj(array)?;
        if let Some(elem_bytes) = self.dtype.element_bytes() {
            let arr_dt = BufferDType::from_buffer_format(borrowed.format(), borrowed.item_size())?;
            if arr_dt != self.dtype {
                return Err(PyTypeError::new_err(format!(
                    "dtype mismatch: DeviceBuffer is {}, array is {}",
                    self.dtype.dtype_name(),
                    arr_dt.dtype_name()
                )));
            }
            let _ = elem_bytes;
        }
        let expected_bytes = self.dtype.storage_bytes(self.numel())?;
        if borrowed.len() != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "size mismatch: DeviceBuffer expects {} bytes, array has {} bytes",
                expected_bytes,
                borrowed.len()
            )));
        }
        let backing = self.backing.clone();
        let slice = self.slice;
        let target_stream = self.resolve_stream(stream).kind();
        let ctx = Arc::clone(&self.ctx);
        let ptr = borrowed.send_ptr();
        let nbytes = borrowed.len();
        py.detach(move || {
            let ptr = ptr;
            let st = ctx.stream(target_stream);
            let sub = slice.subslice(0, nbytes).map_err(map_runtime_err)?;
            backing.with_arena(|arena| {
                // SAFETY: `borrowed` stays alive on the caller frame until `detach` returns,
                // and `st.synchronize()` completes the DMA before `detach` returns.
                let src = if nbytes == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(ptr.0, nbytes) }
                };
                unsafe {
                    arena.copy_htod_async(sub, src, st).map_err(map_runtime_err)?;
                }
                st.synchronize().map_err(map_runtime_err)
            })
        })
    }

    /// Synchronous H2D copy from raw bytes (releases GIL).
    #[pyo3(signature = (data, stream=None))]
    pub fn copy_from_bytes(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let borrowed = BorrowedBytes::from_obj(data)?;
        if borrowed.len() != self.slice.len {
            return Err(PyValueError::new_err(format!(
                "size mismatch: DeviceBuffer expects {} bytes, got {}",
                self.slice.len,
                borrowed.len()
            )));
        }
        let backing = self.backing.clone();
        let slice = self.slice;
        let target_stream = self.resolve_stream(stream).kind();
        let ctx = Arc::clone(&self.ctx);
        let ptr = borrowed.send_ptr();
        let nbytes = borrowed.len();
        py.detach(move || {
            let ptr = ptr;
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| {
                let src = if nbytes == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(ptr.0, nbytes) }
                };
                unsafe {
                    arena.copy_htod_async(slice, src, st).map_err(map_runtime_err)?;
                }
                st.synchronize().map_err(map_runtime_err)
            })
        })
    }

    /// Zero-copy synchronous D2H copy directly into a newly allocated NumPy array (releases GIL).
    #[pyo3(signature = (stream=None))]
    pub fn to_numpy<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let np_name = self.dtype.numpy_dtype_name().ok_or_else(|| {
            PyTypeError::new_err(format!(
                "dtype {} cannot be exported directly as NumPy array; use to_bytes() or as_raw_u8().to_numpy()",
                self.dtype.dtype_name()
            ))
        })?;
        let arr = alloc_numpy_array(py, &self.shape, np_name)?;
        let out_buf = BorrowedMutBytes::from_obj(&arr)?;
        let nbytes = out_buf.len();
        let ptr = out_buf.send_mut_ptr();
        let backing = self.backing.clone();
        let slice = self.slice;
        let target_stream = self.resolve_stream(stream).kind();
        let ctx = Arc::clone(&self.ctx);
        py.detach(move || {
            let ptr = ptr;
            let st = ctx.stream(target_stream);
            let sub = slice.subslice(0, nbytes).map_err(map_runtime_err)?;
            backing.with_arena(|arena| {
                let dst = if nbytes == 0 {
                    &mut []
                } else {
                    unsafe { std::slice::from_raw_parts_mut(ptr.0, nbytes) }
                };
                unsafe {
                    arena.copy_dtoh_async(dst, sub, st).map_err(map_runtime_err)?;
                }
                st.synchronize().map_err(map_runtime_err)
            })
        })?;
        drop(out_buf);
        Ok(arr)
    }

    /// Synchronous D2H copy returning Python `bytes` (releases GIL).
    #[pyo3(signature = (stream=None))]
    pub fn to_bytes<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let backing = self.backing.clone();
        let slice = self.slice;
        let target_stream = self.resolve_stream(stream).kind();
        let ctx = Arc::clone(&self.ctx);
        let data = py.detach(move || -> PyResult<Vec<u8>> {
            let st = ctx.stream(target_stream);
            let mut out = vec![0u8; slice.len];
            backing.with_arena(|arena| {
                unsafe {
                    arena
                        .copy_dtoh_async(&mut out, slice, st)
                        .map_err(map_runtime_err)?;
                }
                st.synchronize().map_err(map_runtime_err)
            })?;
            Ok(out)
        })?;
        Ok(PyBytes::new(py, &data))
    }

    /// Asynchronous D2D copy from another `DeviceBuffer` on the same CUDA context (releases GIL).
    #[pyo3(signature = (src, stream=None))]
    pub fn copy_from_device(
        &self,
        py: Python<'_>,
        src: &PyDeviceBuffer,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        if self.slice.len != src.slice.len {
            return Err(PyValueError::new_err(format!(
                "size mismatch: dst has {} bytes, src has {} bytes",
                self.slice.len, src.slice.len
            )));
        }
        let target_stream = self.resolve_stream(stream).kind();
        let ctx = Arc::clone(&self.ctx);
        if self.backing.same_arena(&src.backing) {
            let backing = self.backing.clone();
            let dst_slice = self.slice;
            let src_slice = src.slice;
            py.detach(move || {
                let st = ctx.stream(target_stream);
                backing.with_arena(|arena| {
                    arena
                        .copy_dtod_async(dst_slice, src_slice, st)
                        .map_err(map_runtime_err)
                })
            })
        } else {
            let dst_ptr = self.backing.device_ptr(self.slice)?;
            let src_ptr = src.backing.device_ptr(src.slice)?;
            let nbytes = self.slice.len;
            if nbytes == 0 {
                return Ok(());
            }
            if !Arc::ptr_eq(&self.ctx, &src.ctx)
                && self.ctx.props().ordinal != src.ctx.props().ordinal
            {
                return Err(XlaRuntimeError::new_err(
                    "copy_from_device: buffers belong to different CUDA devices",
                ));
            }
            py.detach(move || {
                ctx.bind_to_thread().map_err(map_runtime_err)?;
                let st = ctx.stream(target_stream);
                let res =
                    unsafe { sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, st.raw()) };
                if res != sys::CUresult::CUDA_SUCCESS {
                    Err(map_runtime_err(xla_runtime::RuntimeError::from_cu_result(
                        "cuMemcpyDtoDAsync_v2",
                        res,
                    )))
                } else {
                    Ok(())
                }
            })
        }
    }

    /// Zero-host-copy D2D import from any object implementing `__cuda_array_interface__` (v2/v3).
    #[pyo3(signature = (obj, stream=None))]
    pub fn copy_from_cuda_array(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let iface = obj.getattr("__cuda_array_interface__")?;
        let data_tuple = iface.get_item("data")?;
        let src_ptr: u64 = data_tuple.get_item(0)?.extract()?;
        let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
        let typestr: String = iface.get_item("typestr")?.extract()?;
        let strides_obj = iface.get_item("strides").ok();
        if let Some(st) = strides_obj {
            if !st.is_none() {
                let strides: Vec<usize> = st.extract()?;
                let item_size: usize = typestr[typestr.len() - 1..]
                    .parse()
                    .map_err(|_| PyValueError::new_err(format!("invalid typestr {typestr:?}")))?;
                let expected = c_contiguous_strides(&shape);
                let ok = strides
                    .iter()
                    .zip(expected.iter())
                    .all(|(&a, &b)| a == (b as usize) * item_size);
                if !ok {
                    return Err(PyValueError::new_err(
                        "copy_from_cuda_array requires a C-contiguous source array",
                    ));
                }
            }
        }
        let item_size: usize = typestr[typestr.len() - 1..]
            .parse()
            .map_err(|_| PyValueError::new_err(format!("invalid typestr {typestr:?}")))?;
        let numel: usize = shape.iter().try_fold(1usize, |a, &d| {
            a.checked_mul(d)
                .ok_or_else(|| PyValueError::new_err("shape numel overflow"))
        })?;
        let nbytes = numel
            .checked_mul(item_size)
            .ok_or_else(|| PyValueError::new_err("byte size overflow"))?;
        if nbytes != self.slice.len {
            return Err(PyValueError::new_err(format!(
                "size mismatch: DeviceBuffer has {} bytes, source CUDA array has {nbytes} bytes",
                self.slice.len
            )));
        }
        if nbytes == 0 {
            return Ok(());
        }
        let dst_ptr = self.backing.device_ptr(self.slice)?;
        let target_stream = self.resolve_stream(stream).kind();
        let ctx = Arc::clone(&self.ctx);
        py.detach(move || {
            ctx.bind_to_thread().map_err(map_runtime_err)?;
            let st = ctx.stream(target_stream);
            let res = unsafe { sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, st.raw()) };
            if res != sys::CUresult::CUDA_SUCCESS {
                Err(map_runtime_err(xla_runtime::RuntimeError::from_cu_result(
                    "cuMemcpyDtoDAsync_v2",
                    res,
                )))
            } else {
                Ok(())
            }
        })
    }

    /// Safe async H2D DMA from a `PinnedBuffer` or `PooledPinnedBuffer`.
    /// Returns an `AsyncTransfer` holding keep-alives until completion.
    #[pyo3(signature = (pinned, stream=None))]
    pub fn copy_from_pinned_async(
        &self,
        py: Python<'_>,
        pinned: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyAsyncTransfer> {
        let storage = crate::runtime::extract_pinned_storage(pinned)?;
        let target_stream = match stream {
            Some(s) => s.inner_stream().kind(),
            None => xla_runtime::StreamKind::Rx,
        };
        let backing = self.backing.clone();
        let slice = self.slice;
        let ctx = Arc::clone(&self.ctx);
        let ev = py.detach(move || -> PyResult<Arc<GpuEvent>> {
            let st = ctx.stream(target_stream);
            let mut guard = storage
                .lock()
                .map_err(|_| XlaRuntimeError::new_err("PinnedBuffer lock poisoned"))?;
            guard.prune_completed();
            let pb = guard.as_pinned()?;
            let sub = slice.subslice(0, pb.len()).map_err(map_runtime_err)?;
            if slice.len != pb.len() {
                return Err(PyValueError::new_err(format!(
                    "size mismatch: DeviceBuffer expects {} bytes, PinnedBuffer has {} bytes",
                    slice.len,
                    pb.len()
                )));
            }
            backing.with_arena(|arena| unsafe {
                arena
                    .copy_htod_pinned_async(sub, pb, st)
                    .map_err(map_runtime_err)
            })?;
            let ev = Arc::new(GpuEvent::new(&ctx).map_err(map_runtime_err)?);
            ev.record(st).map_err(map_runtime_err)?;
            guard.in_flight.push(Arc::clone(&ev));
            Ok(ev)
        })?;
        let storage = crate::runtime::extract_pinned_storage(pinned)?;
        Ok(PyAsyncTransfer::new(
            ev,
            storage,
            self.backing.clone(),
            Arc::clone(&self.ctx),
        ))
    }

    /// Safe async D2H DMA into a `PinnedBuffer` or `PooledPinnedBuffer`.
    /// Returns an `AsyncTransfer` holding keep-alives until completion.
    #[pyo3(signature = (pinned, stream=None))]
    pub fn copy_to_pinned_async(
        &self,
        py: Python<'_>,
        pinned: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyAsyncTransfer> {
        let storage = crate::runtime::extract_pinned_storage(pinned)?;
        let target_stream = match stream {
            Some(s) => s.inner_stream().kind(),
            None => xla_runtime::StreamKind::Tx,
        };
        let backing = self.backing.clone();
        let slice = self.slice;
        let ctx = Arc::clone(&self.ctx);
        let ev = py.detach(move || -> PyResult<Arc<GpuEvent>> {
            let st = ctx.stream(target_stream);
            let mut guard = storage
                .lock()
                .map_err(|_| XlaRuntimeError::new_err("PinnedBuffer lock poisoned"))?;
            guard.prune_completed();
            let pb = guard.as_pinned_mut()?;
            if pb.len() != slice.len {
                return Err(PyValueError::new_err(format!(
                    "size mismatch: DeviceBuffer has {} bytes, PinnedBuffer has {} bytes",
                    slice.len,
                    pb.len()
                )));
            }
            backing.with_arena(|arena| unsafe {
                arena
                    .copy_dtoh_pinned_async(pb, slice, st)
                    .map_err(map_runtime_err)
            })?;
            let ev = Arc::new(GpuEvent::new(&ctx).map_runtime_err_compat()?);
            ev.record(st).map_err(map_runtime_err)?;
            guard.in_flight.push(Arc::clone(&ev));
            Ok(ev)
        })?;
        let storage = crate::runtime::extract_pinned_storage(pinned)?;
        Ok(PyAsyncTransfer::new(
            ev,
            storage,
            self.backing.clone(),
            Arc::clone(&self.ctx),
        ))
    }

    /// Asynchronously zero-fill this buffer.
    #[pyo3(signature = (stream=None))]
    pub fn zero_async(&self, py: Python<'_>, stream: Option<&PyGpuStream>) -> PyResult<()> {
        let backing = self.backing.clone();
        let slice = self.slice;
        let target_stream = self.resolve_stream(stream).kind();
        let ctx = Arc::clone(&self.ctx);
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| arena.memset_zero_async(slice, st).map_err(map_runtime_err))
        })
    }

    /// Asynchronously byte-fill this buffer with `value`.
    #[pyo3(signature = (value, stream=None))]
    pub fn fill_u8_async(
        &self,
        py: Python<'_>,
        value: u8,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = self.backing.clone();
        let slice = self.slice;
        let target_stream = self.resolve_stream(stream).kind();
        let ctx = Arc::clone(&self.ctx);
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing
                .with_arena(|arena| arena.memset_u8_async(slice, value, st).map_err(map_runtime_err))
        })
    }

    /// `__cuda_array_interface__` version 3 dict for zero-copy CuPy/Numba/PyTorch interop.
    #[getter]
    pub fn __cuda_array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let typestr = self.dtype.numpy_typestr().ok_or_else(|| {
            PyTypeError::new_err(format!(
                "Q4Block dtype {} has no standard __cuda_array_interface__ typestr; use .as_raw_u8()",
                self.dtype.dtype_name()
            ))
        })?;
        let ptr = self.backing.device_ptr(self.slice)?;
        let dict = PyDict::new(py);
        dict.set_item("shape", PyTuple::new(py, &self.shape)?)?;
        dict.set_item("typestr", typestr)?;
        dict.set_item("data", (ptr, false))?;
        dict.set_item("version", 3)?;
        dict.set_item("strides", py.None())?;
        dict.set_item("stream", py.None())?;
        Ok(dict)
    }

    /// DLPack device tuple `(kDLCUDA=2, device_ordinal)`.
    pub fn __dlpack_device__(&self) -> (i32, usize) {
        (K_DL_CUDA, self.ctx.props().ordinal)
    }

    /// Export a zero-copy DLPack `dltensor` capsule with an `Arc` arena keep-alive.
    #[pyo3(signature = (stream=None, max_version=None, dl_device=None, copy=None))]
    pub fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<&Bound<'py, PyAny>>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = max_version;
        if let Some(true) = copy {
            return Err(PyValueError::new_err(
                "copy=True is not supported by zero-copy DeviceBuffer.__dlpack__",
            ));
        }
        if let Some((dev_type, dev_id)) = dl_device {
            if dev_type != K_DL_CUDA || dev_id != self.ctx.props().ordinal as i32 {
                return Err(PyValueError::new_err(format!(
                    "requested dl_device ({dev_type}, {dev_id}) does not match CUDA device ({K_DL_CUDA}, {})",
                    self.ctx.props().ordinal
                )));
            }
        }
        if let Some(stream_obj) = stream {
            if let Ok(gpu_stream) = stream_obj.extract::<PyRef<'_, PyGpuStream>>() {
                if gpu_stream.kind_raw() != xla_runtime::StreamKind::Compute {
                    let ev = GpuEvent::new(&self.ctx).map_err(map_runtime_err)?;
                    ev.record(self.ctx.compute_stream()).map_err(map_runtime_err)?;
                    ev.stream_wait(gpu_stream.inner_stream())
                        .map_err(map_runtime_err)?;
                }
            } else if let Ok(stream_id) = stream_obj.extract::<i64>() {
                match stream_id {
                    -1 => {}
                    0 => {
                        return Err(PyValueError::new_err(
                            "stream=0 is invalid for CUDA DLPack",
                        ));
                    }
                    s if s > 0 => {
                        let ctx = Arc::clone(&self.ctx);
                        py.detach(move || ctx.compute_stream().synchronize().map_err(map_runtime_err))?;
                    }
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "invalid CUDA DLPack stream value: {other}"
                        )));
                    }
                }
            } else if !stream_obj.is_none() {
                return Err(PyTypeError::new_err(
                    "stream must be None, an int CUDA stream handle, or a GpuStream",
                ));
            }
        }

        let (code, bits, lanes) = self.dtype.dlpack_type().ok_or_else(|| {
            PyTypeError::new_err(format!(
                "Q4Block dtype {} cannot be exported via DLPack directly; use .as_raw_u8()",
                self.dtype.dtype_name()
            ))
        })?;
        let ptr = self.backing.device_ptr(self.slice)?;

        let shape_i64: Vec<i64> = self.shape.iter().map(|&d| d as i64).collect();
        let strides_i64 = c_contiguous_strides(&self.shape);
        let ndim = shape_i64.len() as i32;

        let mut manager = Box::new(DlPackManagerCtx {
            _shape: shape_i64,
            _strides: strides_i64,
            _backing: self.backing.clone(),
            _ctx: Arc::clone(&self.ctx),
        });
        let shape_ptr = if ndim == 0 {
            std::ptr::null_mut()
        } else {
            manager._shape.as_mut_ptr()
        };
        let strides_ptr = if ndim == 0 {
            std::ptr::null_mut()
        } else {
            manager._strides.as_mut_ptr()
        };

        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: ptr as *mut c_void,
                device: DLDevice {
                    device_type: K_DL_CUDA,
                    device_id: self.ctx.props().ordinal as i32,
                },
                ndim,
                dtype: DLDataType { code, bits, lanes },
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: 0,
            },
            manager_ctx: Box::into_raw(manager) as *mut c_void,
            deleter: Some(dlpack_deleter),
        });

        let managed_ptr = NonNull::new(Box::into_raw(managed) as *mut c_void)
            .ok_or_else(|| XlaRuntimeError::new_err("failed to allocate DLManagedTensor"))?;

        // SAFETY: `dlpack_capsule_destructor` cleans up if unconsumed; consumer calls `deleter` if consumed.
        unsafe {
            PyCapsule::new_with_pointer_and_destructor(
                py,
                managed_ptr,
                DLPACK_NAME,
                Some(dlpack_capsule_destructor),
            )
        }
    }

    pub fn __repr__(&self) -> String {
        format!(
            "DeviceBuffer(shape={:?}, dtype={}, nbytes={}, offset={}, device=cuda:{})",
            self.shape,
            self.dtype.dtype_name(),
            self.slice.len,
            self.slice.offset,
            self.ctx.props().ordinal
        )
    }
}

trait MapRtCompat<T> {
    fn map_runtime_err_compat(self) -> PyResult<T>;
}

impl<T> MapRtCompat<T> for xla_runtime::Result<T> {
    fn map_runtime_err_compat(self) -> PyResult<T> {
        self.map_err(map_runtime_err)
    }
}

/// Inspect a `dltensor` `PyCapsule` and optionally mark it consumed (`used_dltensor`) and run its deleter.
#[pyfunction]
#[pyo3(signature = (capsule, consume=false))]
pub fn _inspect_dlpack_capsule<'py>(
    py: Python<'py>,
    capsule: &Bound<'py, PyCapsule>,
    consume: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let raw_cap = capsule.as_ptr();
    if unsafe { ffi::PyCapsule_IsValid(raw_cap, DLPACK_NAME.as_ptr()) } == 0 {
        return Err(PyValueError::new_err("capsule is not a valid 'dltensor'"));
    }
    let ptr = unsafe { ffi::PyCapsule_GetPointer(raw_cap, DLPACK_NAME.as_ptr()) };
    if ptr.is_null() {
        return Err(PyValueError::new_err("dltensor capsule pointer is null"));
    }
    let managed = ptr as *mut DLManagedTensor;
    let dict = PyDict::new(py);
    unsafe {
        let t = &(*managed).dl_tensor;
        let shape = if t.ndim <= 0 || t.shape.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(t.shape, t.ndim as usize).to_vec()
        };
        let strides = if t.ndim <= 0 || t.strides.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(t.strides, t.ndim as usize).to_vec()
        };
        dict.set_item("data_ptr", t.data as u64)?;
        dict.set_item("device_type", t.device.device_type)?;
        dict.set_item("device_id", t.device.device_id)?;
        dict.set_item("ndim", t.ndim)?;
        dict.set_item("dtype_code", t.dtype.code)?;
        dict.set_item("dtype_bits", t.dtype.bits)?;
        dict.set_item("dtype_lanes", t.dtype.lanes)?;
        dict.set_item("shape", shape)?;
        dict.set_item("strides", strides)?;
        dict.set_item("byte_offset", t.byte_offset)?;
    }
    if consume {
        let rc = unsafe { ffi::PyCapsule_SetName(raw_cap, c"used_dltensor".as_ptr()) };
        if rc != 0 {
            return Err(PyErr::fetch(py));
        }
        if let Some(deleter) = unsafe { (*managed).deleter } {
            unsafe { deleter(managed) };
        }
    }
    Ok(dict)
}
