use std::ffi::{c_int, c_void, CString};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use xla_runtime::{
    host_mem_available_bytes, process_vm_hwm_bytes, sys, DeviceContext, DeviceProps, GpuEvent,
    GpuStream, JitStats, PinnedBuffer, PinnedBufferPool, PinnedPoolStats, PtxKernel, PtxModule,
    RegionKind, StreamKind, ThreeRegionArena, ThreeRegionSpec, TimingEvent, VramArena,
    DEFAULT_ALIGN,
};

use crate::buffers::{
    alloc_numpy_array, ArenaBacking, BorrowedBytes, BorrowedMutBytes, BufferDType, PinnedStorage,
    PyDeviceBuffer,
};
use crate::error::{map_lock_err, map_runtime_err, XlaRuntimeError};

// ============================================================================
// DeviceProps & StreamKind
// ============================================================================

#[pyclass(name = "StreamKind", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyStreamKind {
    Compute = 0,
    Tx = 1,
    Rx = 2,
}

impl PyStreamKind {
    #[inline]
    pub fn to_rust(self) -> StreamKind {
        match self {
            PyStreamKind::Compute => StreamKind::Compute,
            PyStreamKind::Tx => StreamKind::Tx,
            PyStreamKind::Rx => StreamKind::Rx,
        }
    }

    #[inline]
    pub fn from_rust(k: StreamKind) -> Self {
        match k {
            StreamKind::Compute => PyStreamKind::Compute,
            StreamKind::Tx => PyStreamKind::Tx,
            StreamKind::Rx => PyStreamKind::Rx,
        }
    }
}

#[pyclass(name = "DeviceProps", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyDeviceProps {
    #[pyo3(get)]
    pub ordinal: usize,
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub compute_major: i32,
    #[pyo3(get)]
    pub compute_minor: i32,
    #[pyo3(get)]
    pub total_vram_bytes: usize,
    #[pyo3(get)]
    pub sm_count: i32,
    #[pyo3(get)]
    pub warp_size: i32,
    #[pyo3(get)]
    pub max_threads_per_block: i32,
    #[pyo3(get)]
    pub max_smem_per_block: i32,
    #[pyo3(get)]
    pub max_smem_per_sm: i32,
    #[pyo3(get)]
    pub max_regs_per_block: i32,
    #[pyo3(get)]
    pub max_regs_per_sm: i32,
    #[pyo3(get)]
    pub async_engine_count: i32,
}

impl From<&DeviceProps> for PyDeviceProps {
    fn from(p: &DeviceProps) -> Self {
        Self {
            ordinal: p.ordinal,
            name: p.name.clone(),
            compute_major: p.compute_major,
            compute_minor: p.compute_minor,
            total_vram_bytes: p.total_vram_bytes,
            sm_count: p.sm_count,
            warp_size: p.warp_size,
            max_threads_per_block: p.max_threads_per_block,
            max_smem_per_block: p.max_smem_per_block,
            max_smem_per_sm: p.max_smem_per_sm,
            max_regs_per_block: p.max_regs_per_block,
            max_regs_per_sm: p.max_regs_per_sm,
            async_engine_count: p.async_engine_count,
        }
    }
}

#[pymethods]
impl PyDeviceProps {
    #[getter]
    pub fn sm_version(&self) -> (i32, i32) {
        (self.compute_major, self.compute_minor)
    }

    #[getter]
    pub fn target_arch(&self) -> String {
        format!("sm_{}{}", self.compute_major, self.compute_minor)
    }

    pub fn __repr__(&self) -> String {
        format!(
            "DeviceProps(ordinal={}, name={:?}, sm={}.{}, vram={} MiB, sms={})",
            self.ordinal,
            self.name,
            self.compute_major,
            self.compute_minor,
            self.total_vram_bytes / (1024 * 1024),
            self.sm_count
        )
    }
}

// ============================================================================
// GpuStream, GpuEvent, TimingEvent, DeviceContext
// ============================================================================

#[pyclass(name = "GpuStream")]
#[derive(Clone)]
pub struct PyGpuStream {
    kind: StreamKind,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

impl PyGpuStream {
    pub fn new(ctx: Arc<DeviceContext>, kind: StreamKind) -> Self {
        Self { kind, ctx }
    }

    #[inline]
    pub fn inner_stream(&self) -> &GpuStream {
        self.ctx.stream(self.kind)
    }

    #[inline]
    pub fn kind_raw(&self) -> StreamKind {
        self.kind
    }

    #[inline]
    pub fn ctx(&self) -> &Arc<DeviceContext> {
        &self.ctx
    }
}

#[pymethods]
impl PyGpuStream {
    #[getter]
    pub fn kind(&self) -> PyStreamKind {
        PyStreamKind::from_rust(self.kind)
    }

    pub fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        let ctx = Arc::clone(&self.ctx);
        let kind = self.kind;
        py.detach(move || ctx.stream(kind).synchronize().map_err(map_runtime_err))
    }

    pub fn is_idle(&self) -> PyResult<bool> {
        self.ctx.stream(self.kind).is_idle().map_err(map_runtime_err)
    }

    pub fn wait_event(&self, event: &PyGpuEvent) -> PyResult<()> {
        self.ctx
            .stream(self.kind)
            .wait_event(&event.event)
            .map_err(map_runtime_err)
    }

    pub fn wait_timing_event(&self, event: &PyTimingEvent) -> PyResult<()> {
        self.ctx
            .stream(self.kind)
            .wait_timing_event(&event.event)
            .map_err(map_runtime_err)
    }

    pub fn __repr__(&self) -> String {
        format!("GpuStream(kind={:?}, device=cuda:{})", self.kind, self.ctx.props().ordinal)
    }
}

#[pyclass(name = "GpuEvent")]
#[derive(Clone)]
pub struct PyGpuEvent {
    pub(crate) event: Arc<GpuEvent>,
    // MUST remain last for CUDA drop order safety.
    #[allow(dead_code)]
    ctx: Arc<DeviceContext>,
}

impl PyGpuEvent {
    pub fn from_arc(event: Arc<GpuEvent>, ctx: Arc<DeviceContext>) -> Self {
        Self { event, ctx }
    }
}

#[pymethods]
impl PyGpuEvent {
    #[new]
    pub fn new(ctx: &PyDeviceContext) -> PyResult<Self> {
        let ev = GpuEvent::new(&ctx.inner).map_err(map_runtime_err)?;
        Ok(Self {
            event: Arc::new(ev),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    pub fn record(&self, stream: &PyGpuStream) -> PyResult<()> {
        self.event
            .record(stream.inner_stream())
            .map_err(map_runtime_err)
    }

    pub fn stream_wait(&self, stream: &PyGpuStream) -> PyResult<()> {
        self.event
            .stream_wait(stream.inner_stream())
            .map_err(map_runtime_err)
    }

    pub fn is_complete(&self) -> PyResult<bool> {
        self.event.is_complete().map_err(map_runtime_err)
    }

    pub fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        let ev = Arc::clone(&self.event);
        py.detach(move || ev.synchronize().map_err(map_runtime_err))
    }
}

#[pyclass(name = "TimingEvent")]
#[derive(Clone)]
pub struct PyTimingEvent {
    pub(crate) event: Arc<TimingEvent>,
    // MUST remain last for CUDA drop order safety.
    #[allow(dead_code)]
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyTimingEvent {
    #[new]
    pub fn new(ctx: &PyDeviceContext) -> PyResult<Self> {
        let ev = TimingEvent::new(&ctx.inner).map_err(map_runtime_err)?;
        Ok(Self {
            event: Arc::new(ev),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    pub fn record(&self, stream: &PyGpuStream) -> PyResult<()> {
        self.event
            .record(stream.inner_stream())
            .map_err(map_runtime_err)
    }

    pub fn stream_wait(&self, stream: &PyGpuStream) -> PyResult<()> {
        self.event
            .stream_wait(stream.inner_stream())
            .map_err(map_runtime_err)
    }

    pub fn is_complete(&self) -> PyResult<bool> {
        self.event.is_complete().map_err(map_runtime_err)
    }

    pub fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        let ev = Arc::clone(&self.event);
        py.detach(move || ev.synchronize().map_err(map_runtime_err))
    }

    #[staticmethod]
    pub fn elapsed_ms(start: &PyTimingEvent, end: &PyTimingEvent) -> PyResult<f32> {
        TimingEvent::elapsed_ms(&start.event, &end.event).map_err(map_runtime_err)
    }
}

#[pyclass(name = "DeviceContext")]
#[derive(Clone)]
pub struct PyDeviceContext {
    pub(crate) inner: Arc<DeviceContext>,
}

#[pymethods]
impl PyDeviceContext {
    #[new]
    #[pyo3(signature = (ordinal=0))]
    pub fn new(py: Python<'_>, ordinal: usize) -> PyResult<Self> {
        let inner = py.detach(move || DeviceContext::new(ordinal).map_err(map_runtime_err))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    pub fn props(&self) -> PyDeviceProps {
        PyDeviceProps::from(self.inner.props())
    }

    #[getter]
    pub fn ordinal(&self) -> usize {
        self.inner.props().ordinal
    }

    pub fn bind_to_thread(&self) -> PyResult<()> {
        self.inner.bind_to_thread().map_err(map_runtime_err)
    }

    pub fn stream(&self, kind: PyStreamKind) -> PyGpuStream {
        PyGpuStream::new(Arc::clone(&self.inner), kind.to_rust())
    }

    pub fn compute_stream(&self) -> PyGpuStream {
        PyGpuStream::new(Arc::clone(&self.inner), StreamKind::Compute)
    }

    pub fn tx_stream(&self) -> PyGpuStream {
        PyGpuStream::new(Arc::clone(&self.inner), StreamKind::Tx)
    }

    pub fn rx_stream(&self) -> PyGpuStream {
        PyGpuStream::new(Arc::clone(&self.inner), StreamKind::Rx)
    }

    pub fn sync_stream(&self, py: Python<'_>, kind: PyStreamKind) -> PyResult<()> {
        let ctx = Arc::clone(&self.inner);
        let k = kind.to_rust();
        py.detach(move || ctx.sync_stream(k).map_err(map_runtime_err))
    }

    pub fn sync_all(&self, py: Python<'_>) -> PyResult<()> {
        let ctx = Arc::clone(&self.inner);
        py.detach(move || ctx.sync_all().map_err(map_runtime_err))
    }

    pub fn create_event(&self) -> PyResult<PyGpuEvent> {
        PyGpuEvent::new(self)
    }

    pub fn create_timing_event(&self) -> PyResult<PyTimingEvent> {
        PyTimingEvent::new(self)
    }

    /// Query live `(free_bytes, total_bytes)` of CUDA-visible VRAM via `cuMemGetInfo_v2`.
    pub fn mem_info(&self, py: Python<'_>) -> PyResult<(usize, usize)> {
        let ctx = Arc::clone(&self.inner);
        py.detach(move || ctx.mem_info().map_err(map_runtime_err))
    }

    /// Return the default architecture string (`"sm_61"` or `"sm_52"`).
    pub fn default_arch(&self) -> &'static str {
        match self.inner.props().sm_version() {
            (5, _) => "sm_52",
            _ => "sm_61",
        }
    }

    /// Return the default [`TargetArch`] enum for this GPU (`TargetArch.Sm61` or `TargetArch.Sm52`).
    #[getter]
    pub fn target_arch(&self) -> crate::codegen::PyTargetArch {
        match self.inner.props().sm_version() {
            (5, _) => crate::codegen::PyTargetArch::Sm52,
            _ => crate::codegen::PyTargetArch::Sm61,
        }
    }

    pub fn __repr__(&self) -> String {
        let p = self.inner.props();
        format!(
            "DeviceContext(ordinal={}, name={:?}, arch={})",
            p.ordinal,
            p.name,
            p.target_arch()
        )
    }
}

// ============================================================================
// VramArena & ThreeRegionArena
// ============================================================================

#[pyclass(name = "VramArena")]
#[derive(Clone)]
pub struct PyVramArena {
    pub(crate) arena: Arc<RwLock<VramArena>>,
    // MUST remain last for CUDA drop order safety.
    pub(crate) ctx: Arc<DeviceContext>,
}

impl PyVramArena {
    pub fn backing(&self) -> ArenaBacking {
        ArenaBacking::Vram(Arc::clone(&self.arena))
    }
}

#[pymethods]
impl PyVramArena {
    #[new]
    pub fn new(py: Python<'_>, ctx: &PyDeviceContext, capacity: usize) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let arena = py.detach(move || VramArena::new(&inner_ctx, capacity).map_err(map_runtime_err))?;
        Ok(Self {
            arena: Arc::new(RwLock::new(arena)),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn capacity(&self) -> PyResult<usize> {
        Ok(self.arena.read().map_err(map_lock_err)?.capacity())
    }

    #[getter]
    pub fn used(&self) -> PyResult<usize> {
        Ok(self.arena.read().map_err(map_lock_err)?.used())
    }

    #[getter]
    pub fn remaining(&self) -> PyResult<usize> {
        Ok(self.arena.read().map_err(map_lock_err)?.remaining())
    }

    pub fn checkpoint(&self) -> PyResult<usize> {
        Ok(self.arena.read().map_err(map_lock_err)?.checkpoint())
    }

    pub fn restore(&self, mark: usize) -> PyResult<()> {
        let mut guard = self.arena.write().map_err(map_lock_err)?;
        if mark > guard.capacity() {
            return Err(XlaRuntimeError::new_err(format!(
                "VramArena.restore mark ({mark}) exceeds capacity ({})",
                guard.capacity()
            )));
        }
        guard.restore(mark);
        Ok(())
    }

    pub fn reset(&self) -> PyResult<()> {
        self.arena.write().map_err(map_lock_err)?.reset();
        Ok(())
    }

    /// Bump-allocate `nbytes` aligned to `align` (default 256) and return a `uint8` `DeviceBuffer`.
    #[pyo3(signature = (nbytes, align=DEFAULT_ALIGN))]
    pub fn alloc_bytes(&self, nbytes: usize, align: usize) -> PyResult<PyDeviceBuffer> {
        let slice = self
            .arena
            .write()
            .map_err(map_lock_err)?
            .alloc(nbytes, align)
            .map_err(map_runtime_err)?;
        PyDeviceBuffer::from_raw_slice(self.backing(), slice, Arc::clone(&self.ctx))
    }

    /// Bump-allocate a typed `DeviceBuffer` for `shape` and `dtype` (`DType`, `str`, or NumPy dtype).
    #[pyo3(signature = (shape, dtype=None, align=DEFAULT_ALIGN))]
    pub fn alloc_tensor(
        &self,
        shape: Vec<usize>,
        dtype: Option<&Bound<'_, PyAny>>,
        align: usize,
    ) -> PyResult<PyDeviceBuffer> {
        let dt = match dtype {
            Some(obj) => BufferDType::from_py(obj)?,
            None => BufferDType::F32,
        };
        let numel: usize = shape.iter().try_fold(1usize, |a, &d| {
            a.checked_mul(d)
                .ok_or_else(|| PyValueError::new_err("shape numel overflow"))
        })?;
        let nbytes = dt.storage_bytes(numel)?;
        let slice = self
            .arena
            .write()
            .map_err(map_lock_err)?
            .alloc(nbytes, align)
            .map_err(map_runtime_err)?;
        PyDeviceBuffer::new(self.backing(), slice, shape, dt, Arc::clone(&self.ctx))
    }

    /// Friendly alias for `alloc_from_numpy`: allocate & upload a C-contiguous NumPy array in one call.
    #[pyo3(signature = (array, stream=None, align=DEFAULT_ALIGN))]
    #[allow(clippy::wrong_self_convention)]
    pub fn from_numpy(
        &self,
        py: Python<'_>,
        array: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
        align: usize,
    ) -> PyResult<PyDeviceBuffer> {
        self.alloc_from_numpy(py, array, stream, align)
    }

    /// Bump-allocate a `DeviceBuffer` matching a C-contiguous NumPy array and copy its bytes to GPU (releases GIL).
    #[pyo3(signature = (array, stream=None, align=DEFAULT_ALIGN))]
    pub fn alloc_from_numpy(
        &self,
        py: Python<'_>,
        array: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
        align: usize,
    ) -> PyResult<PyDeviceBuffer> {
        let buf_meta = crate::buffers::RawPyBuffer::get(array, false)?;
        let dt = BufferDType::from_buffer_format(buf_meta.format(), buf_meta.item_size())?;
        let shape = buf_meta.shape();
        drop(buf_meta);

        let borrowed = BorrowedBytes::from_obj(array)?;
        let nbytes = borrowed.len();
        let slice = self
            .arena
            .write()
            .map_err(map_lock_err)?
            .alloc(nbytes, align)
            .map_err(map_runtime_err)?;
        let ptr = borrowed.send_ptr();
        let arena_arc = Arc::clone(&self.arena);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let ptr = ptr;
            let st = ctx.stream(target_stream);
            let guard = arena_arc.read().map_err(map_lock_err)?;
            let src = if nbytes == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.0, nbytes) }
            };
            unsafe {
                guard.copy_htod_async(slice, src, st).map_err(map_runtime_err)?;
            }
            st.synchronize().map_err(map_runtime_err)
        })?;
        PyDeviceBuffer::new(self.backing(), slice, shape, dt, Arc::clone(&self.ctx))
    }

    /// Bounds-checked view at explicit `(offset, nbytes)` inside this arena.
    pub fn slice_at(&self, offset: usize, nbytes: usize) -> PyResult<PyDeviceBuffer> {
        let slice = self
            .arena
            .read()
            .map_err(map_lock_err)?
            .slice_at(offset, nbytes)
            .map_err(map_runtime_err)?;
        PyDeviceBuffer::from_raw_slice(self.backing(), slice, Arc::clone(&self.ctx))
    }

    pub fn __repr__(&self) -> PyResult<String> {
        let g = self.arena.read().map_err(map_lock_err)?;
        Ok(format!(
            "VramArena(used={}, capacity={}, device=cuda:{})",
            g.used(),
            g.capacity(),
            self.ctx.props().ordinal
        ))
    }
}

#[pyclass(name = "RegionKind", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyRegionKind {
    WeightsAndOptimizer = 0,
    SavedActivations = 1,
    TransientScratchpad = 2,
}

impl PyRegionKind {
    fn to_rust(self) -> RegionKind {
        match self {
            PyRegionKind::WeightsAndOptimizer => RegionKind::WeightsAndOptimizer,
            PyRegionKind::SavedActivations => RegionKind::SavedActivations,
            PyRegionKind::TransientScratchpad => RegionKind::TransientScratchpad,
        }
    }
}

#[pyclass(name = "ThreeRegionSpec", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyThreeRegionSpec {
    pub inner: ThreeRegionSpec,
}

#[pymethods]
impl PyThreeRegionSpec {
    #[new]
    #[pyo3(signature = (weights_bytes, slot_bytes, num_slots, transient_bytes, align=DEFAULT_ALIGN))]
    pub fn new(
        weights_bytes: usize,
        slot_bytes: usize,
        num_slots: usize,
        transient_bytes: usize,
        align: usize,
    ) -> PyResult<Self> {
        let spec = ThreeRegionSpec::new(weights_bytes, slot_bytes, num_slots, transient_bytes)
            .with_align(align);
        spec.validate().map_err(map_runtime_err)?;
        Ok(Self { inner: spec })
    }

    #[getter]
    pub fn weights_bytes(&self) -> usize {
        self.inner.weights_bytes
    }

    #[getter]
    pub fn slot_bytes(&self) -> usize {
        self.inner.slot_bytes
    }

    #[getter]
    pub fn num_slots(&self) -> usize {
        self.inner.num_slots
    }

    #[getter]
    pub fn transient_bytes(&self) -> usize {
        self.inner.transient_bytes
    }

    #[getter]
    pub fn align(&self) -> usize {
        self.inner.align
    }

    pub fn total_bytes(&self) -> PyResult<usize> {
        self.inner.total_bytes().map_err(map_runtime_err)
    }
}

#[pyclass(name = "ThreeRegionArena")]
#[derive(Clone)]
pub struct PyThreeRegionArena {
    pub(crate) arena: Arc<ThreeRegionArena>,
    // MUST remain last for CUDA drop order safety.
    pub(crate) ctx: Arc<DeviceContext>,
}

impl PyThreeRegionArena {
    pub fn backing(&self) -> ArenaBacking {
        ArenaBacking::ThreeRegion(Arc::clone(&self.arena))
    }
}

#[pymethods]
impl PyThreeRegionArena {
    #[new]
    pub fn new(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        spec: PyThreeRegionSpec,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let arena = py.detach(move || ThreeRegionArena::new(&inner_ctx, spec.inner).map_err(map_runtime_err))?;
        Ok(Self {
            arena: Arc::new(arena),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn num_slots(&self) -> usize {
        self.arena.num_slots()
    }

    #[getter]
    pub fn slot_stride_bytes(&self) -> usize {
        self.arena.slot_stride_bytes()
    }

    #[getter]
    pub fn total_bytes(&self) -> usize {
        self.arena.total_bytes()
    }

    #[getter]
    pub fn capacity(&self) -> usize {
        self.arena.arena().capacity()
    }

    pub fn weights_region(&self) -> PyResult<PyDeviceBuffer> {
        PyDeviceBuffer::from_raw_slice(
            self.backing(),
            self.arena.weights_region(),
            Arc::clone(&self.ctx),
        )
    }

    pub fn saved_region(&self) -> PyResult<PyDeviceBuffer> {
        PyDeviceBuffer::from_raw_slice(
            self.backing(),
            self.arena.saved_region(),
            Arc::clone(&self.ctx),
        )
    }

    pub fn transient_region(&self) -> PyResult<PyDeviceBuffer> {
        PyDeviceBuffer::from_raw_slice(
            self.backing(),
            self.arena.transient_region(),
            Arc::clone(&self.ctx),
        )
    }

    pub fn region(&self, kind: PyRegionKind) -> PyResult<PyDeviceBuffer> {
        PyDeviceBuffer::from_raw_slice(
            self.backing(),
            self.arena.region(kind.to_rust()),
            Arc::clone(&self.ctx),
        )
    }

    pub fn slot(&self, slot_idx: usize) -> PyResult<PyDeviceBuffer> {
        let s = self.arena.slot(slot_idx).map_err(map_runtime_err)?;
        PyDeviceBuffer::from_raw_slice(self.backing(), s, Arc::clone(&self.ctx))
    }

    pub fn weight_subslice(&self, rel_offset: usize, len: usize) -> PyResult<PyDeviceBuffer> {
        let s = self
            .arena
            .layout()
            .weight_subslice(rel_offset, len)
            .map_err(map_runtime_err)?;
        PyDeviceBuffer::from_raw_slice(self.backing(), s, Arc::clone(&self.ctx))
    }

    pub fn slot_subslice(
        &self,
        slot_idx: usize,
        rel_offset: usize,
        len: usize,
    ) -> PyResult<PyDeviceBuffer> {
        let s = self
            .arena
            .layout()
            .slot_subslice(slot_idx, rel_offset, len)
            .map_err(map_runtime_err)?;
        PyDeviceBuffer::from_raw_slice(self.backing(), s, Arc::clone(&self.ctx))
    }

    pub fn transient_subslice(&self, rel_offset: usize, len: usize) -> PyResult<PyDeviceBuffer> {
        let s = self
            .arena
            .layout()
            .transient_subslice(rel_offset, len)
            .map_err(map_runtime_err)?;
        PyDeviceBuffer::from_raw_slice(self.backing(), s, Arc::clone(&self.ctx))
    }
}

// ============================================================================
// PinnedBuffer, PooledPinnedBuffer, PinnedBufferPool (CPython Buffer Protocol)
// ============================================================================

struct PinnedViewMeta {
    shape: [ffi::Py_ssize_t; 1],
    strides: [ffi::Py_ssize_t; 1],
    _format: CString,
    _keepalive: Arc<Mutex<PinnedStorage>>,
}

unsafe fn fill_pinned_buffer_view(
    slf: Py<PyAny>,
    storage: Arc<Mutex<PinnedStorage>>,
    export_count: &AtomicUsize,
    view: *mut ffi::Py_buffer,
    flags: c_int,
) -> PyResult<()> {
    if view.is_null() {
        return Err(PyBufferError::new_err("Py_buffer view pointer is null"));
    }
    let guard = storage.lock().map_err(map_lock_err)?;
    let pb = guard.as_pinned()?;
    let ptr = pb.as_ptr() as *mut c_void;
    let len = pb.len() as ffi::Py_ssize_t;
    // Increment export_count while holding `storage` lock so concurrent `set_len`/`release`
    // under free-threaded Python cannot race past this view export.
    export_count.fetch_add(1, Ordering::AcqRel);
    drop(guard);

    let want_format = (flags & ffi::PyBUF_FORMAT) != 0;
    let format = CString::new("B").expect("valid format");
    let format_ptr = if want_format {
        format.as_ptr() as *mut std::ffi::c_char
    } else {
        std::ptr::null_mut()
    };

    let mut meta = Box::new(PinnedViewMeta {
        shape: [len],
        strides: [1],
        _format: format,
        _keepalive: storage,
    });

    unsafe {
        (*view).buf = ptr;
        (*view).obj = slf.into_ptr();
        (*view).len = len;
        (*view).readonly = 0;
        (*view).itemsize = 1;
        (*view).format = format_ptr;
        (*view).ndim = 1;
        (*view).shape = if (flags & ffi::PyBUF_ND) != 0 {
            meta.shape.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        (*view).strides = if (flags & ffi::PyBUF_STRIDES) != 0 {
            meta.strides.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        (*view).suboffsets = std::ptr::null_mut();
        (*view).internal = Box::into_raw(meta) as *mut c_void;
    }
    Ok(())
}

unsafe fn release_pinned_buffer_view(export_count: &AtomicUsize, view: *mut ffi::Py_buffer) {
    if !view.is_null() {
        let internal = unsafe { (*view).internal };
        if !internal.is_null() {
            let _ = unsafe { Box::from_raw(internal as *mut PinnedViewMeta) };
            unsafe { (*view).internal = std::ptr::null_mut() };
        }
    }
    export_count.fetch_sub(1, Ordering::AcqRel);
}

fn pinned_view_numpy<'py>(
    py: Python<'py>,
    owner: &Bound<'py, PyAny>,
    dtype: Option<&Bound<'py, PyAny>>,
    shape: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let dt_str = match dtype {
        Some(obj) => {
            let dt = BufferDType::from_py(obj)?;
            dt.numpy_dtype_name().ok_or_else(|| {
                PyTypeError::new_err(format!("cannot view pinned buffer as {}", dt.dtype_name()))
            })?
        }
        None => "uint8",
    };
    let arr = np.call_method1("frombuffer", (owner, dt_str))?;
    match shape {
        Some(sh) => arr.call_method1("reshape", (PyTuple::new(py, sh)?,)),
        None => Ok(arr),
    }
}

pub fn extract_pinned_storage(obj: &Bound<'_, PyAny>) -> PyResult<Arc<Mutex<PinnedStorage>>> {
    if let Ok(pb) = obj.extract::<PyRef<'_, PyPinnedBuffer>>() {
        return Ok(Arc::clone(&pb.storage));
    }
    if let Ok(ppb) = obj.extract::<PyRef<'_, PyPooledPinnedBuffer>>() {
        return Ok(Arc::clone(&ppb.storage));
    }
    Err(PyTypeError::new_err(
        "expected PinnedBuffer or PooledPinnedBuffer",
    ))
}

#[pyclass(name = "PinnedBuffer")]
pub struct PyPinnedBuffer {
    pub(crate) storage: Arc<Mutex<PinnedStorage>>,
    export_count: AtomicUsize,
    // MUST remain last for CUDA drop order safety.
    #[allow(dead_code)]
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyPinnedBuffer {
    #[new]
    pub fn new(py: Python<'_>, ctx: &PyDeviceContext, capacity: usize) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let buf = py.detach(move || PinnedBuffer::new(&inner_ctx, capacity).map_err(map_runtime_err))?;
        Ok(Self {
            storage: Arc::new(Mutex::new(PinnedStorage {
                buf: Some(buf),
                pooled: None,
                in_flight: Vec::new(),
            })),
            export_count: AtomicUsize::new(0),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn capacity(&self) -> PyResult<usize> {
        Ok(self.storage.lock().map_err(map_lock_err)?.as_pinned()?.capacity())
    }

    #[getter]
    pub fn len(&self) -> PyResult<usize> {
        Ok(self.storage.lock().map_err(map_lock_err)?.as_pinned()?.len())
    }

    pub fn __len__(&self) -> PyResult<usize> {
        self.len()
    }

    pub fn is_empty(&self) -> PyResult<bool> {
        Ok(self.len()? == 0)
    }

    pub fn data_ptr(&self) -> PyResult<u64> {
        Ok(self.storage.lock().map_err(map_lock_err)?.as_pinned()?.as_ptr() as u64)
    }

    pub fn set_len(&self, new_len: usize) -> PyResult<()> {
        let mut g = self.storage.lock().map_err(map_lock_err)?;
        if self.export_count.load(Ordering::Acquire) > 0 {
            return Err(PyBufferError::new_err(
                "cannot resize PinnedBuffer while exported buffer views exist",
            ));
        }
        g.sync_in_flight()?;
        g.as_pinned_mut()?.set_len(new_len).map_err(map_runtime_err)
    }

    /// Return a zero-copy writable NumPy view over this page-locked memory.
    #[pyo3(signature = (dtype=None, shape=None))]
    pub fn view<'py>(
        slf: Bound<'py, Self>,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        shape: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        pinned_view_numpy(py, slf.as_any(), dtype, shape)
    }

    /// Friendly alias for `view(...)`: zero-copy writable NumPy view over this page-locked memory.
    #[pyo3(signature = (dtype=None, shape=None))]
    pub fn as_numpy<'py>(
        slf: Bound<'py, Self>,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        shape: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        pinned_view_numpy(py, slf.as_any(), dtype, shape)
    }

    pub fn copy_from_bytes(&self, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let borrowed = BorrowedBytes::from_obj(data)?;
        let mut g = self.storage.lock().map_err(map_lock_err)?;
        g.sync_in_flight()?;
        let pb = g.as_pinned_mut()?;
        unsafe { pb.copy_from_slice(borrowed.as_slice()) }.map_err(map_runtime_err)
    }

    pub fn copy_from_numpy(&self, array: &Bound<'_, PyAny>) -> PyResult<()> {
        self.copy_from_bytes(array)
    }

    pub fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut g = self.storage.lock().map_err(map_lock_err)?;
        g.sync_in_flight()?;
        Ok(PyBytes::new(py, g.as_pinned()?.as_slice()))
    }

    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut g = self.storage.lock().map_err(map_lock_err)?;
        g.sync_in_flight()?;
        let len = g.as_pinned()?.len();
        let arr = alloc_numpy_array(py, &[len], "uint8")?;
        let out = BorrowedMutBytes::from_obj(&arr)?;
        let dst = unsafe { std::slice::from_raw_parts_mut(out.send_mut_ptr().0, len) };
        dst.copy_from_slice(g.as_pinned()?.as_slice());
        drop(out);
        Ok(arr)
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let this = slf.borrow();
        let storage = Arc::clone(&this.storage);
        let export_ref = &this.export_count;
        let obj = slf.clone().into_any().unbind();
        unsafe { fill_pinned_buffer_view(obj, storage, export_ref, view, flags) }
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        unsafe { release_pinned_buffer_view(&self.export_count, view) };
    }
}

#[pyclass(name = "PinnedPoolStats", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyPinnedPoolStats {
    #[pyo3(get)]
    pub allocations_total: usize,
    #[pyo3(get)]
    pub pool_hits: usize,
    #[pyo3(get)]
    pub pool_misses: usize,
    #[pyo3(get)]
    pub pooled_bytes: usize,
    #[pyo3(get)]
    pub pooled_buffers: usize,
}

impl From<PinnedPoolStats> for PyPinnedPoolStats {
    fn from(s: PinnedPoolStats) -> Self {
        Self {
            allocations_total: s.allocations_total,
            pool_hits: s.pool_hits,
            pool_misses: s.pool_misses,
            pooled_bytes: s.pooled_bytes,
            pooled_buffers: s.pooled_buffers,
        }
    }
}

#[pyclass(name = "PooledPinnedBuffer")]
pub struct PyPooledPinnedBuffer {
    pub(crate) storage: Arc<Mutex<PinnedStorage>>,
    export_count: AtomicUsize,
    // MUST remain last for CUDA drop order safety.
    #[allow(dead_code)]
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyPooledPinnedBuffer {
    #[getter]
    pub fn capacity(&self) -> PyResult<usize> {
        Ok(self.storage.lock().map_err(map_lock_err)?.as_pinned()?.capacity())
    }

    #[getter]
    pub fn len(&self) -> PyResult<usize> {
        Ok(self.storage.lock().map_err(map_lock_err)?.as_pinned()?.len())
    }

    pub fn __len__(&self) -> PyResult<usize> {
        self.len()
    }

    pub fn data_ptr(&self) -> PyResult<u64> {
        Ok(self.storage.lock().map_err(map_lock_err)?.as_pinned()?.as_ptr() as u64)
    }

    pub fn set_len(&self, new_len: usize) -> PyResult<()> {
        let mut g = self.storage.lock().map_err(map_lock_err)?;
        if self.export_count.load(Ordering::Acquire) > 0 {
            return Err(PyBufferError::new_err(
                "cannot resize PooledPinnedBuffer while exported buffer views exist",
            ));
        }
        g.sync_in_flight()?;
        g.as_pinned_mut()?.set_len(new_len).map_err(map_runtime_err)
    }

    /// Return a zero-copy writable NumPy view over this pooled page-locked buffer.
    #[pyo3(signature = (dtype=None, shape=None))]
    pub fn view<'py>(
        slf: Bound<'py, Self>,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        shape: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        pinned_view_numpy(py, slf.as_any(), dtype, shape)
    }

    /// Friendly alias for `view(...)`: zero-copy writable NumPy view over this pooled page-locked buffer.
    #[pyo3(signature = (dtype=None, shape=None))]
    pub fn as_numpy<'py>(
        slf: Bound<'py, Self>,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        shape: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        pinned_view_numpy(py, slf.as_any(), dtype, shape)
    }

    pub fn copy_from_bytes(&self, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let borrowed = BorrowedBytes::from_obj(data)?;
        let mut g = self.storage.lock().map_err(map_lock_err)?;
        g.sync_in_flight()?;
        let pb = g.as_pinned_mut()?;
        unsafe { pb.copy_from_slice(borrowed.as_slice()) }.map_err(map_runtime_err)
    }

    pub fn copy_from_numpy(&self, array: &Bound<'_, PyAny>) -> PyResult<()> {
        self.copy_from_bytes(array)
    }

    pub fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut g = self.storage.lock().map_err(map_lock_err)?;
        g.sync_in_flight()?;
        Ok(PyBytes::new(py, g.as_pinned()?.as_slice()))
    }

    /// Return the buffer back to its owning `PinnedBufferPool`. Fails if NumPy views are alive.
    pub fn release(&self, py: Python<'_>) -> PyResult<()> {
        let storage = Arc::clone(&self.storage);
        let export_count = &self.export_count;
        let mut g = storage.lock().map_err(map_lock_err)?;
        if export_count.load(Ordering::Acquire) > 0 {
            return Err(PyBufferError::new_err(
                "cannot release PooledPinnedBuffer while exported buffer views exist",
            ));
        }
        let pooled = g.pooled.take();
        let in_flight = std::mem::take(&mut g.in_flight);
        drop(g);
        py.detach(move || {
            for ev in in_flight {
                if let Ok(false) = ev.is_complete() {
                    ev.synchronize().map_err(map_runtime_err)?;
                }
            }
            drop(pooled);
            Ok(())
        })
    }

    pub fn __enter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    pub fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.release(py)?;
        Ok(false)
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let this = slf.borrow();
        let storage = Arc::clone(&this.storage);
        let export_ref = &this.export_count;
        let obj = slf.clone().into_any().unbind();
        unsafe { fill_pinned_buffer_view(obj, storage, export_ref, view, flags) }
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        unsafe { release_pinned_buffer_view(&self.export_count, view) };
    }
}

#[pyclass(name = "PinnedBufferPool")]
#[derive(Clone)]
pub struct PyPinnedBufferPool {
    pool: PinnedBufferPool,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyPinnedBufferPool {
    #[new]
    pub fn new(ctx: &PyDeviceContext) -> Self {
        Self {
            pool: PinnedBufferPool::new(&ctx.inner),
            ctx: Arc::clone(&ctx.inner),
        }
    }

    pub fn acquire(&self, py: Python<'_>, min_bytes: usize) -> PyResult<PyPooledPinnedBuffer> {
        let pool = self.pool.clone();
        let buf = py.detach(move || pool.acquire(min_bytes).map_err(map_runtime_err))?;
        Ok(PyPooledPinnedBuffer {
            storage: Arc::new(Mutex::new(PinnedStorage {
                buf: None,
                pooled: Some(buf),
                in_flight: Vec::new(),
            })),
            export_count: AtomicUsize::new(0),
            ctx: Arc::clone(&self.ctx),
        })
    }

    pub fn stats(&self) -> PyPinnedPoolStats {
        PyPinnedPoolStats::from(self.pool.stats())
    }

    pub fn clear(&self) {
        self.pool.clear();
    }
}

// ============================================================================
// JitStats, PtxModule, PtxKernel
// ============================================================================

#[pyclass(name = "JitStats", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyJitStats {
    #[pyo3(get)]
    pub registers: Option<u32>,
    #[pyo3(get)]
    pub stack_frame_bytes: Option<u32>,
    #[pyo3(get)]
    pub spill_stores_bytes: Option<u32>,
    #[pyo3(get)]
    pub spill_loads_bytes: Option<u32>,
    #[pyo3(get)]
    pub smem_bytes: Option<u32>,
    #[pyo3(get)]
    pub cmem0_bytes: Option<u32>,
    #[pyo3(get)]
    pub raw_log: String,
}

impl From<&JitStats> for PyJitStats {
    fn from(s: &JitStats) -> Self {
        Self {
            registers: s.registers,
            stack_frame_bytes: s.stack_frame_bytes,
            spill_stores_bytes: s.spill_stores_bytes,
            spill_loads_bytes: s.spill_loads_bytes,
            smem_bytes: s.smem_bytes,
            cmem0_bytes: s.cmem0_bytes,
            raw_log: s.raw_log.clone(),
        }
    }
}

#[pymethods]
impl PyJitStats {
    pub fn summary(&self) -> String {
        let regs = self
            .registers
            .map_or_else(|| "?".to_string(), |r| r.to_string());
        let spills = self.spill_stores_bytes.unwrap_or(0) + self.spill_loads_bytes.unwrap_or(0);
        let stack = self.stack_frame_bytes.unwrap_or(0);
        let smem = self.smem_bytes.unwrap_or(0);
        format!("regs={regs}, spills={spills} B, stack={stack} B, smem={smem} B")
    }

    pub fn __str__(&self) -> String {
        self.summary()
    }

    pub fn __repr__(&self) -> String {
        format!(
            "JitStats(regs={:?}, stack={:?}, spill_st={:?}, spill_ld={:?}, smem={:?})",
            self.registers,
            self.stack_frame_bytes,
            self.spill_stores_bytes,
            self.spill_loads_bytes,
            self.smem_bytes
        )
    }
}

#[pyclass(name = "PtxModule")]
#[derive(Clone)]
pub struct PyPtxModule {
    module: PtxModule,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyPtxModule {
    #[staticmethod]
    #[pyo3(signature = (ctx, ptx, max_registers=None))]
    pub fn load(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        ptx: String,
        max_registers: Option<u32>,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let module = py.detach(move || {
            PtxModule::load(&inner_ctx, &ptx, max_registers).map_err(map_runtime_err)
        })?;
        Ok(Self {
            module,
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.module.jit_stats())
    }

    pub fn kernel(&self, name: &str) -> PyResult<PyPtxKernel> {
        let k = self.module.kernel(name).map_err(map_runtime_err)?;
        Ok(PyPtxKernel {
            kernel: k,
            ctx: Arc::clone(&self.ctx),
        })
    }
}

#[pyclass(name = "PtxKernel")]
#[derive(Clone)]
pub struct PyPtxKernel {
    kernel: PtxKernel,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

enum LaunchArgValue {
    Ptr(sys::CUdeviceptr),
    U32(u32),
    I32(i32),
    U64(u64),
    F32(f32),
    F64(f64),
}

#[pymethods]
impl PyPtxKernel {
    #[getter]
    pub fn name(&self) -> &str {
        self.kernel.name()
    }

    #[getter]
    pub fn jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.kernel.jit_stats())
    }

    pub fn num_regs(&self) -> PyResult<i32> {
        self.kernel.num_regs().map_err(map_runtime_err)
    }

    pub fn static_shared_mem_bytes(&self) -> PyResult<i32> {
        self.kernel
            .static_shared_mem_bytes()
            .map_err(map_runtime_err)
    }

    pub fn local_mem_bytes(&self) -> PyResult<i32> {
        self.kernel.local_mem_bytes().map_err(map_runtime_err)
    }

    pub fn max_threads_per_block(&self) -> PyResult<i32> {
        self.kernel
            .max_threads_per_block()
            .map_err(map_runtime_err)
    }

    /// Launch this PTX kernel asynchronously with typed arguments:
    /// `DeviceBuffer` (passed as `CUdeviceptr`), `int` (as `u32`), `float` (as `f32`),
    /// or `("u32"|"i32"|"u64"|"f32"|"f64", val)` tuples.
    #[pyo3(signature = (grid, block, args, shared_mem_bytes=0, stream=None))]
    pub fn launch(
        &self,
        py: Python<'_>,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: Vec<Bound<'_, PyAny>>,
        shared_mem_bytes: u32,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let mut parsed: Vec<LaunchArgValue> = Vec::with_capacity(args.len());
        let mut keepalives: Vec<ArenaBacking> = Vec::new();
        for item in &args {
            if let Ok(buf) = item.extract::<PyRef<'_, PyDeviceBuffer>>() {
                buf.ensure_same_device(&self.ctx, "PtxKernel.launch")?;
                let ptr = buf.backing().device_ptr(buf.slice())?;
                keepalives.push(buf.backing().clone());
                parsed.push(LaunchArgValue::Ptr(ptr));
            } else if let Ok(tup) = item.cast::<PyTuple>() {
                if tup.len() != 2 {
                    return Err(PyValueError::new_err(
                        "typed kernel arg tuple must be (type_name, value)",
                    ));
                }
                let ty: String = tup.get_item(0)?.extract()?;
                let val = tup.get_item(1)?;
                match ty.as_str() {
                    "u32" => parsed.push(LaunchArgValue::U32(val.extract()?)),
                    "i32" => parsed.push(LaunchArgValue::I32(val.extract()?)),
                    "u64" => parsed.push(LaunchArgValue::U64(val.extract()?)),
                    "f32" => parsed.push(LaunchArgValue::F32(val.extract()?)),
                    "f64" => parsed.push(LaunchArgValue::F64(val.extract()?)),
                    other => {
                        return Err(PyTypeError::new_err(format!(
                            "unsupported kernel scalar type tag: {other:?}"
                        )))
                    }
                }
            } else if let Ok(v) = item.extract::<u32>() {
                parsed.push(LaunchArgValue::U32(v));
            } else if let Ok(v) = item.extract::<f32>() {
                parsed.push(LaunchArgValue::F32(v));
            } else {
                return Err(PyTypeError::new_err(
                    "kernel args must be DeviceBuffer, u32 int, float, or (type_tag, value) tuple",
                ));
            }
        }
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let kernel = self.kernel.clone();
        let ctx = Arc::clone(&self.ctx);
        let g = [grid.0, grid.1, grid.2];
        let b = [block.0, block.1, block.2];
        py.detach(move || {
            let mut ptrs: Vec<*mut std::ffi::c_void> = parsed
                .iter_mut()
                .map(|arg| match arg {
                    LaunchArgValue::Ptr(p) => (p as *mut sys::CUdeviceptr).cast(),
                    LaunchArgValue::U32(v) => (v as *mut u32).cast(),
                    LaunchArgValue::I32(v) => (v as *mut i32).cast(),
                    LaunchArgValue::U64(v) => (v as *mut u64).cast(),
                    LaunchArgValue::F32(v) => (v as *mut f32).cast(),
                    LaunchArgValue::F64(v) => (v as *mut f64).cast(),
                })
                .collect();
            let _ = &keepalives;
            let st = ctx.stream(target_stream);
            unsafe {
                kernel
                    .launch(st, g, b, shared_mem_bytes, &mut ptrs)
                    .map_err(map_runtime_err)
            }
        })
    }

    /// Return a dict summary of kernel attributes.
    pub fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("name", self.kernel.name())?;
        d.set_item("num_regs", self.num_regs()?)?;
        d.set_item("static_shared_mem_bytes", self.static_shared_mem_bytes()?)?;
        d.set_item("local_mem_bytes", self.local_mem_bytes()?)?;
        d.set_item("max_threads_per_block", self.max_threads_per_block()?)?;
        Ok(d)
    }
}

#[pyfunction(name = "host_mem_available_bytes")]
pub fn py_host_mem_available_bytes() -> Option<usize> {
    host_mem_available_bytes()
}

#[pyfunction(name = "process_vm_hwm_bytes")]
pub fn py_process_vm_hwm_bytes() -> Option<usize> {
    process_vm_hwm_bytes()
}

pub fn register_runtime(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStreamKind>()?;
    m.add_class::<PyDeviceProps>()?;
    m.add_class::<PyGpuStream>()?;
    m.add_class::<PyGpuEvent>()?;
    m.add_class::<PyTimingEvent>()?;
    m.add_class::<PyDeviceContext>()?;
    m.add_class::<PyVramArena>()?;
    m.add_class::<PyRegionKind>()?;
    m.add_class::<PyThreeRegionSpec>()?;
    m.add_class::<PyThreeRegionArena>()?;
    m.add_class::<PyPinnedBuffer>()?;
    m.add_class::<PyPooledPinnedBuffer>()?;
    m.add_class::<PyPinnedPoolStats>()?;
    m.add_class::<PyPinnedBufferPool>()?;
    m.add_class::<PyJitStats>()?;
    m.add_class::<PyPtxModule>()?;
    m.add_class::<PyPtxKernel>()?;
    m.add_class::<crate::buffers::PyDeviceBuffer>()?;
    m.add_class::<crate::buffers::PyAsyncTransfer>()?;
    m.add_function(wrap_pyfunction!(py_host_mem_available_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_process_vm_hwm_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(crate::buffers::_inspect_dlpack_capsule, m)?)?;
    m.add("DEFAULT_ALIGN", DEFAULT_ALIGN)?;
    m.add("MIN_BUCKET_BYTES", xla_runtime::MIN_BUCKET_BYTES)?;
    Ok(())
}
