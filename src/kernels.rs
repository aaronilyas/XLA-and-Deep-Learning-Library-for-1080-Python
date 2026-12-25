use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use xla_codegen::{
    adamw_f32_cpu_ref, adamw_q4_expected_fp32_cpu_ref, flash_attn_bwd_cpu_ref,
    flash_attn_fwd_cpu_ref, flash_attn_lse_bytes, flash_attn_packed_qkv_views,
    flash_attn_workspace_bytes, AdamWF32Kernel, AdamWF32LaunchArgs, AdamWParams, AdamWQ4Config,
    AdamWQ4Expected, AdamWQ4LaunchArgs, AdamWQ4StochasticKernel, FlashAttnBwdKernel,
    FlashAttnBwdLaunchArgs, FlashAttnConfig, FlashAttnFwdKernel, FlashAttnFwdLaunchArgs,
    FlashAttnLayout, FlashAttnQkvStrides, GemmF32Config, GemmF32Kernel, GemmF32LaunchArgs,
    GemmF32Variant, GemmQ4Config, GemmQ4Kernel, GemmQ4LaunchArgs, GemmQ4Variant, TargetArch,
};
use xla_runtime::{DeviceContext, StreamKind};

use crate::buffers::{alloc_numpy_array, BorrowedBytes, BorrowedMutBytes, BorrowedSlice, PyDeviceBuffer};
use crate::codegen::{
    extract_target_arch, PyEpilogueKind, PyOccupancyInfo, PyTargetArch,
};
use crate::error::map_codegen_err;
use crate::runtime::{PyDeviceContext, PyGpuStream, PyJitStats};

// ============================================================================
// GemmF32Kernel
// ============================================================================

#[pyclass(name = "GemmF32Variant", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyGemmF32Variant {
    Skinny16 = 0,
    Skinny32 = 1,
    LargeBk32 = 2,
    Large = 3,
}

impl From<GemmF32Variant> for PyGemmF32Variant {
    fn from(v: GemmF32Variant) -> Self {
        match v {
            GemmF32Variant::Skinny16 => PyGemmF32Variant::Skinny16,
            GemmF32Variant::Skinny32 => PyGemmF32Variant::Skinny32,
            GemmF32Variant::LargeBk32 => PyGemmF32Variant::LargeBk32,
            GemmF32Variant::Large => PyGemmF32Variant::Large,
        }
    }
}

#[pyclass(name = "GemmF32Config", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyGemmF32Config {
    pub inner: GemmF32Config,
}

#[pymethods]
impl PyGemmF32Config {
    #[new]
    #[pyo3(signature = (
        transpose_lhs=false,
        transpose_rhs=false,
        epilogue=None,
        target=PyTargetArch::Sm61,
        bm=128,
        bn=128,
        bk=16,
        tm=8,
        tn=8,
        max_registers=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        transpose_lhs: bool,
        transpose_rhs: bool,
        epilogue: Option<PyEpilogueKind>,
        target: PyTargetArch,
        bm: u32,
        bn: u32,
        bk: u32,
        tm: u32,
        tn: u32,
        max_registers: Option<u32>,
    ) -> PyResult<Self> {
        let ep = epilogue.map_or(xla_codegen::EpilogueKind::None, |e| e.inner);
        let cfg = GemmF32Config {
            bm,
            bn,
            bk,
            tm,
            tn,
            transpose_lhs,
            transpose_rhs,
            epilogue: ep,
            target: target.to_rust(),
            max_registers,
        };
        cfg.validate().map_err(map_codegen_err)?;
        Ok(Self { inner: cfg })
    }

    #[staticmethod]
    #[pyo3(signature = (transpose_lhs=false, transpose_rhs=false, epilogue=None, target=PyTargetArch::Sm61))]
    pub fn baseline(
        transpose_lhs: bool,
        transpose_rhs: bool,
        epilogue: Option<PyEpilogueKind>,
        target: PyTargetArch,
    ) -> Self {
        let ep = epilogue.map_or(xla_codegen::EpilogueKind::None, |e| e.inner);
        Self {
            inner: GemmF32Config::baseline(transpose_lhs, transpose_rhs, ep, target.to_rust()),
        }
    }

    #[getter]
    pub fn kernel_name(&self) -> String {
        self.inner.kernel_name()
    }

    #[getter]
    pub fn num_threads(&self) -> u32 {
        self.inner.num_threads()
    }

    #[getter]
    pub fn smem_bytes(&self) -> u32 {
        self.inner.smem_bytes()
    }

    #[getter]
    pub fn transpose_lhs(&self) -> bool {
        self.inner.transpose_lhs
    }

    #[getter]
    pub fn transpose_rhs(&self) -> bool {
        self.inner.transpose_rhs
    }

    #[getter]
    pub fn epilogue(&self) -> PyEpilogueKind {
        PyEpilogueKind::from(self.inner.epilogue)
    }

    #[getter]
    pub fn target(&self) -> PyTargetArch {
        PyTargetArch::from_rust(self.inner.target)
    }
}

#[pyclass(name = "GemmF32Kernel")]
pub struct PyGemmF32Kernel {
    inner: Arc<GemmF32Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyGemmF32Kernel {
    #[staticmethod]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        config: PyGemmF32Config,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            GemmF32Kernel::compile(&inner_ctx, config.inner).map_err(map_codegen_err)
        })?;
        Ok(Self {
            inner: Arc::new(k),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn config(&self) -> PyGemmF32Config {
        PyGemmF32Config {
            inner: self.inner.config(),
        }
    }

    #[getter]
    pub fn target(&self) -> PyTargetArch {
        PyTargetArch::from_rust(self.inner.target())
    }

    #[getter]
    pub fn ptx_source(&self) -> &str {
        self.inner.ptx_source()
    }

    #[getter]
    pub fn jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.jit_stats())
    }

    #[getter]
    pub fn occupancy(&self) -> Option<PyOccupancyInfo> {
        self.inner.occupancy().map(PyOccupancyInfo::from)
    }

    #[pyo3(signature = (m, n, k, batch=1))]
    pub fn select_variant(&self, m: u32, n: u32, k: u32, batch: u32) -> PyGemmF32Variant {
        PyGemmF32Variant::from(self.inner.select_variant(m, n, k, batch))
    }

    #[pyo3(signature = (m, n, k, batch=1))]
    pub fn splitk_workspace_bytes(&self, m: u32, n: u32, k: u32, batch: u32) -> usize {
        self.inner.splitk_workspace_bytes(m, n, k, batch)
    }

    #[pyo3(signature = (
        a, b, c, m, n, k,
        bias=None,
        batch=1,
        batch_stride_a_bytes=None,
        batch_stride_b_bytes=None,
        batch_stride_c_bytes=None,
        splitk_workspace=None,
        stream=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        a: &PyDeviceBuffer,
        b: &PyDeviceBuffer,
        c: &PyDeviceBuffer,
        m: u32,
        n: u32,
        k: u32,
        bias: Option<&PyDeviceBuffer>,
        batch: u32,
        batch_stride_a_bytes: Option<u64>,
        batch_stride_b_bytes: Option<u64>,
        batch_stride_c_bytes: Option<u64>,
        splitk_workspace: Option<&PyDeviceBuffer>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = a.backing().clone();
        b.ensure_same_arena(&backing, "GemmF32Kernel.launch b")?;
        c.ensure_same_arena(&backing, "GemmF32Kernel.launch c")?;
        let bias_slice = match bias {
            Some(buf) => {
                buf.ensure_same_arena(&backing, "GemmF32Kernel.launch bias")?;
                Some(buf.slice())
            }
            None => None,
        };
        let ws_slice = match splitk_workspace {
            Some(buf) => {
                buf.ensure_same_arena(&backing, "GemmF32Kernel.launch splitk_workspace")?;
                Some(buf.slice())
            }
            None => None,
        };
        let ep = self.inner.config().epilogue;
        let args = if batch > 1 && batch_stride_a_bytes.is_none() && batch_stride_b_bytes.is_none() && batch_stride_c_bytes.is_none() {
            GemmF32LaunchArgs::gemm_batched(a.slice(), b.slice(), c.slice(), bias_slice, batch, m, n, k, ep)
        } else {
            GemmF32LaunchArgs {
                a: a.slice(),
                b: b.slice(),
                c: c.slice(),
                bias: bias_slice,
                m,
                n,
                k,
                batch,
                batch_stride_a_bytes: batch_stride_a_bytes.unwrap_or(0),
                batch_stride_b_bytes: batch_stride_b_bytes.unwrap_or(0),
                batch_stride_c_bytes: batch_stride_c_bytes.unwrap_or(0),
            }
        };
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| {
                inner
                    .launch_with_workspace(arena, st, &args, ws_slice)
                    .map_err(map_codegen_err)
            })
        })
    }
}

// ============================================================================
// GemmQ4Kernel
// ============================================================================

#[pyclass(name = "GemmQ4Variant", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyGemmQ4Variant {
    Gemv = 0,
    GemvBatch = 1,
    Skinny = 2,
    Large = 3,
}

impl PyGemmQ4Variant {
    fn to_rust(self) -> GemmQ4Variant {
        match self {
            PyGemmQ4Variant::Gemv => GemmQ4Variant::Gemv,
            PyGemmQ4Variant::GemvBatch => GemmQ4Variant::GemvBatch,
            PyGemmQ4Variant::Skinny => GemmQ4Variant::Skinny,
            PyGemmQ4Variant::Large => GemmQ4Variant::Large,
        }
    }

    fn from_rust(v: GemmQ4Variant) -> Self {
        match v {
            GemmQ4Variant::Gemv => PyGemmQ4Variant::Gemv,
            GemmQ4Variant::GemvBatch => PyGemmQ4Variant::GemvBatch,
            GemmQ4Variant::Skinny => PyGemmQ4Variant::Skinny,
            GemmQ4Variant::Large => PyGemmQ4Variant::Large,
        }
    }
}

#[pyclass(name = "GemmQ4Config", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyGemmQ4Config {
    pub inner: GemmQ4Config,
}

#[pymethods]
impl PyGemmQ4Config {
    #[new]
    #[pyo3(signature = (
        group_size=32,
        transpose_rhs=true,
        epilogue=None,
        target=PyTargetArch::Sm61,
        transpose_lhs=false,
        bm=128,
        bn=128,
        bk=16,
        tm=8,
        tn=8,
        max_registers=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        group_size: u32,
        transpose_rhs: bool,
        epilogue: Option<PyEpilogueKind>,
        target: PyTargetArch,
        transpose_lhs: bool,
        bm: u32,
        bn: u32,
        bk: u32,
        tm: u32,
        tn: u32,
        max_registers: Option<u32>,
    ) -> PyResult<Self> {
        let ep = epilogue.map_or(xla_codegen::EpilogueKind::None, |e| e.inner);
        let cfg = GemmQ4Config {
            bm,
            bn,
            bk,
            tm,
            tn,
            group_size,
            transpose_lhs,
            transpose_rhs,
            epilogue: ep,
            target: target.to_rust(),
            max_registers,
        };
        cfg.validate().map_err(map_codegen_err)?;
        Ok(Self { inner: cfg })
    }

    #[staticmethod]
    #[pyo3(signature = (group_size=32, transpose_rhs=true, epilogue=None, target=PyTargetArch::Sm61))]
    pub fn baseline(
        group_size: u32,
        transpose_rhs: bool,
        epilogue: Option<PyEpilogueKind>,
        target: PyTargetArch,
    ) -> Self {
        let ep = epilogue.map_or(xla_codegen::EpilogueKind::None, |e| e.inner);
        Self {
            inner: GemmQ4Config::baseline(group_size, transpose_rhs, ep, target.to_rust()),
        }
    }

    #[getter]
    pub fn group_size(&self) -> u32 {
        self.inner.group_size
    }

    #[getter]
    pub fn transpose_rhs(&self) -> bool {
        self.inner.transpose_rhs
    }

    #[getter]
    pub fn kernel_name(&self) -> String {
        self.inner.kernel_name()
    }

    #[getter]
    pub fn num_threads(&self) -> u32 {
        self.inner.num_threads()
    }

    #[getter]
    pub fn smem_bytes(&self) -> u32 {
        self.inner.smem_bytes()
    }
}

#[pyclass(name = "GemmQ4Kernel")]
pub struct PyGemmQ4Kernel {
    inner: Arc<GemmQ4Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyGemmQ4Kernel {
    #[staticmethod]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        config: PyGemmQ4Config,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            GemmQ4Kernel::compile(&inner_ctx, config.inner).map_err(map_codegen_err)
        })?;
        Ok(Self {
            inner: Arc::new(k),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn config(&self) -> PyGemmQ4Config {
        PyGemmQ4Config {
            inner: self.inner.config(),
        }
    }

    #[getter]
    pub fn target(&self) -> PyTargetArch {
        PyTargetArch::from_rust(self.inner.config().target)
    }

    #[getter]
    pub fn jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.jit_stats())
    }

    #[getter]
    pub fn occupancy(&self) -> Option<PyOccupancyInfo> {
        self.inner.occupancy().map(PyOccupancyInfo::from)
    }

    pub fn variant_jit_stats(&self, variant: PyGemmQ4Variant) -> (PyJitStats, u32, u32) {
        let (s, th, smem) = self.inner.variant_jit_stats(variant.to_rust());
        (PyJitStats::from(s), th, smem)
    }

    pub fn variant_occupancy(&self, variant: PyGemmQ4Variant) -> Option<PyOccupancyInfo> {
        self.inner
            .variant_occupancy(variant.to_rust())
            .map(PyOccupancyInfo::from)
    }

    #[pyo3(signature = (m, n, k))]
    pub fn select_variant(&self, m: u32, n: u32, k: u32) -> PyGemmQ4Variant {
        PyGemmQ4Variant::from_rust(self.inner.select_variant(m, n, k))
    }

    #[pyo3(signature = (m, n, k, batch=1))]
    pub fn splitk_workspace_bytes(&self, m: u32, n: u32, k: u32, batch: u32) -> usize {
        self.inner.splitk_workspace_bytes(m, n, k, batch)
    }

    #[pyo3(signature = (
        a, b_q4, c, m, n, k,
        bias=None,
        batch=1,
        batch_stride_a_bytes=0,
        batch_stride_b_bytes=0,
        batch_stride_c_bytes=0,
        splitk_workspace=None,
        stream=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        a: &PyDeviceBuffer,
        b_q4: &PyDeviceBuffer,
        c: &PyDeviceBuffer,
        m: u32,
        n: u32,
        k: u32,
        bias: Option<&PyDeviceBuffer>,
        batch: u32,
        batch_stride_a_bytes: u64,
        batch_stride_b_bytes: u64,
        batch_stride_c_bytes: u64,
        splitk_workspace: Option<&PyDeviceBuffer>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = a.backing().clone();
        b_q4.ensure_same_arena(&backing, "GemmQ4Kernel.launch b_q4")?;
        c.ensure_same_arena(&backing, "GemmQ4Kernel.launch c")?;
        let bias_slice = match bias {
            Some(buf) => {
                buf.ensure_same_arena(&backing, "GemmQ4Kernel.launch bias")?;
                Some(buf.slice())
            }
            None => None,
        };
        let ws_slice = match splitk_workspace {
            Some(buf) => {
                buf.ensure_same_arena(&backing, "GemmQ4Kernel.launch splitk_workspace")?;
                Some(buf.slice())
            }
            None => None,
        };
        let args = GemmQ4LaunchArgs {
            a: a.slice(),
            b_q4: b_q4.slice(),
            c: c.slice(),
            bias: bias_slice,
            m,
            n,
            k,
            batch,
            batch_stride_a_bytes,
            batch_stride_b_bytes,
            batch_stride_c_bytes,
        };
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| {
                inner
                    .launch_with_workspace(arena, st, &args, ws_slice)
                    .map_err(map_codegen_err)
            })
        })
    }
}

// ============================================================================
// FlashAttention-2
// ============================================================================

#[pyclass(name = "FlashAttnLayout", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyFlashAttnLayout {
    Bhnd = 0,
    Bnhd = 1,
}

impl PyFlashAttnLayout {
    fn to_rust(self) -> FlashAttnLayout {
        match self {
            PyFlashAttnLayout::Bhnd => FlashAttnLayout::Bhnd,
            PyFlashAttnLayout::Bnhd => FlashAttnLayout::Bnhd,
        }
    }
}

#[pyclass(name = "FlashAttnConfig", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyFlashAttnConfig {
    pub inner: FlashAttnConfig,
}

#[pymethods]
impl PyFlashAttnConfig {
    #[new]
    #[pyo3(signature = (
        head_dim=64,
        causal=true,
        apply_rope=true,
        layout=PyFlashAttnLayout::Bnhd,
        arch=PyTargetArch::Sm61
    ))]
    pub fn new(
        head_dim: u32,
        causal: bool,
        apply_rope: bool,
        layout: PyFlashAttnLayout,
        arch: PyTargetArch,
    ) -> PyResult<Self> {
        let cfg = FlashAttnConfig {
            head_dim,
            causal,
            apply_rope,
            layout: layout.to_rust(),
            arch: arch.to_rust(),
        };
        cfg.validate().map_err(map_codegen_err)?;
        Ok(Self { inner: cfg })
    }

    #[getter]
    pub fn head_dim(&self) -> u32 {
        self.inner.head_dim
    }

    #[getter]
    pub fn causal(&self) -> bool {
        self.inner.causal
    }

    #[getter]
    pub fn apply_rope(&self) -> bool {
        self.inner.apply_rope
    }

    #[getter]
    pub fn fwd_smem_bytes(&self) -> u32 {
        self.inner.fwd_smem_bytes()
    }

    #[getter]
    pub fn bwd_smem_bytes(&self) -> u32 {
        self.inner.bwd_smem_bytes()
    }
}

#[pyclass(name = "FlashAttnQkvStrides", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyFlashAttnQkvStrides {
    pub inner: FlashAttnQkvStrides,
}

#[pymethods]
impl PyFlashAttnQkvStrides {
    #[new]
    pub fn new(q_row_stride_elems: u32, k_row_stride_elems: u32, v_row_stride_elems: u32) -> Self {
        Self {
            inner: FlashAttnQkvStrides {
                q_row_stride_elems,
                k_row_stride_elems,
                v_row_stride_elems,
            },
        }
    }

    #[staticmethod]
    pub fn packed_qkv(num_q_heads: u32, num_kv_heads: u32, head_dim: u32) -> Self {
        Self {
            inner: FlashAttnQkvStrides::packed_qkv(num_q_heads, num_kv_heads, head_dim),
        }
    }

    #[getter]
    pub fn q_row_stride_elems(&self) -> u32 {
        self.inner.q_row_stride_elems
    }

    #[getter]
    pub fn k_row_stride_elems(&self) -> u32 {
        self.inner.k_row_stride_elems
    }

    #[getter]
    pub fn v_row_stride_elems(&self) -> u32 {
        self.inner.v_row_stride_elems
    }
}

#[pyfunction(name = "flash_attn_lse_bytes")]
pub fn py_flash_attn_lse_bytes(batch: u32, num_q_heads: u32, seq_len: u32) -> usize {
    flash_attn_lse_bytes(batch, num_q_heads, seq_len)
}

#[pyfunction(name = "flash_attn_workspace_bytes")]
pub fn py_flash_attn_workspace_bytes(batch: u32, num_q_heads: u32, seq_len: u32) -> usize {
    flash_attn_workspace_bytes(batch, num_q_heads, seq_len)
}

#[pyfunction(name = "flash_attn_packed_qkv_views")]
pub fn py_flash_attn_packed_qkv_views(
    qkv: &PyDeviceBuffer,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
) -> PyResult<(PyDeviceBuffer, PyDeviceBuffer, PyDeviceBuffer, PyFlashAttnQkvStrides)> {
    let (qs, ks, vs, strides) =
        flash_attn_packed_qkv_views(qkv.slice(), num_q_heads, num_kv_heads, head_dim)
            .map_err(map_codegen_err)?;
    let b = qkv.backing();
    let c = qkv.ctx();
    Ok((
        PyDeviceBuffer::from_raw_slice(b.clone(), qs, Arc::clone(c))?,
        PyDeviceBuffer::from_raw_slice(b.clone(), ks, Arc::clone(c))?,
        PyDeviceBuffer::from_raw_slice(b.clone(), vs, Arc::clone(c))?,
        PyFlashAttnQkvStrides { inner: strides },
    ))
}

#[pyclass(name = "FlashAttnFwdKernel")]
pub struct PyFlashAttnFwdKernel {
    inner: Arc<FlashAttnFwdKernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyFlashAttnFwdKernel {
    #[staticmethod]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        config: PyFlashAttnConfig,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            FlashAttnFwdKernel::compile(&inner_ctx, config.inner).map_err(map_codegen_err)
        })?;
        Ok(Self {
            inner: Arc::new(k),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn config(&self) -> PyFlashAttnConfig {
        PyFlashAttnConfig {
            inner: self.inner.config(),
        }
    }

    #[getter]
    pub fn jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.jit_stats())
    }

    #[getter]
    pub fn smem_bytes(&self) -> u32 {
        self.inner.smem_bytes()
    }

    #[getter]
    pub fn occupancy(&self) -> Option<PyOccupancyInfo> {
        self.inner.occupancy().map(PyOccupancyInfo::from)
    }

    #[pyo3(signature = (
        q, k, v, o, lse,
        batch, num_q_heads, num_kv_heads, seq_len,
        scale=None,
        rope_theta=10000.0,
        pos_offset=0,
        strides=None,
        stream=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        q: &PyDeviceBuffer,
        k: &PyDeviceBuffer,
        v: &PyDeviceBuffer,
        o: &PyDeviceBuffer,
        lse: &PyDeviceBuffer,
        batch: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        seq_len: u32,
        scale: Option<f32>,
        rope_theta: f32,
        pos_offset: u32,
        strides: Option<PyFlashAttnQkvStrides>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = q.backing().clone();
        k.ensure_same_arena(&backing, "FlashAttnFwdKernel.launch k")?;
        v.ensure_same_arena(&backing, "FlashAttnFwdKernel.launch v")?;
        o.ensure_same_arena(&backing, "FlashAttnFwdKernel.launch o")?;
        lse.ensure_same_arena(&backing, "FlashAttnFwdKernel.launch lse")?;
        let head_dim = self.inner.config().head_dim;
        let args = FlashAttnFwdLaunchArgs {
            q: q.slice(),
            k: k.slice(),
            v: v.slice(),
            o: o.slice(),
            lse: lse.slice(),
            batch,
            num_q_heads,
            num_kv_heads,
            seq_len,
            scale: scale.unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt()),
            rope_theta,
            pos_offset,
        };
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let st_opt = strides.map(|s| s.inner);
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| {
                inner
                    .launch_with_strides(arena, st, &args, st_opt)
                    .map_err(map_codegen_err)
            })
        })
    }
}

#[pyclass(name = "FlashAttnBwdKernel")]
pub struct PyFlashAttnBwdKernel {
    inner: Arc<FlashAttnBwdKernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyFlashAttnBwdKernel {
    #[staticmethod]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        config: PyFlashAttnConfig,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            FlashAttnBwdKernel::compile(&inner_ctx, config.inner).map_err(map_codegen_err)
        })?;
        Ok(Self {
            inner: Arc::new(k),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn config(&self) -> PyFlashAttnConfig {
        PyFlashAttnConfig {
            inner: self.inner.config(),
        }
    }

    #[getter]
    pub fn jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.jit_stats())
    }

    #[getter]
    pub fn preprocess_jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.preprocess_jit_stats())
    }

    #[getter]
    pub fn zero_dq_jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.zero_dq_jit_stats())
    }

    #[getter]
    pub fn smem_bytes(&self) -> u32 {
        self.inner.smem_bytes()
    }

    #[getter]
    pub fn occupancy(&self) -> Option<PyOccupancyInfo> {
        self.inner.occupancy().map(PyOccupancyInfo::from)
    }

    #[pyo3(signature = (
        q, k, v, o, d_o, lse, d_vec, dq, dk, dv,
        batch, num_q_heads, num_kv_heads, seq_len,
        scale=None,
        rope_theta=10000.0,
        pos_offset=0,
        strides=None,
        stream=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        q: &PyDeviceBuffer,
        k: &PyDeviceBuffer,
        v: &PyDeviceBuffer,
        o: &PyDeviceBuffer,
        d_o: &PyDeviceBuffer,
        lse: &PyDeviceBuffer,
        d_vec: &PyDeviceBuffer,
        dq: &PyDeviceBuffer,
        dk: &PyDeviceBuffer,
        dv: &PyDeviceBuffer,
        batch: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        seq_len: u32,
        scale: Option<f32>,
        rope_theta: f32,
        pos_offset: u32,
        strides: Option<PyFlashAttnQkvStrides>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = q.backing().clone();
        for (lbl, buf) in [
            ("k", k),
            ("v", v),
            ("o", o),
            ("d_o", d_o),
            ("lse", lse),
            ("d_vec", d_vec),
            ("dq", dq),
            ("dk", dk),
            ("dv", dv),
        ] {
            buf.ensure_same_arena(&backing, lbl)?;
        }
        let head_dim = self.inner.config().head_dim;
        let args = FlashAttnBwdLaunchArgs {
            q: q.slice(),
            k: k.slice(),
            v: v.slice(),
            o: o.slice(),
            d_o: d_o.slice(),
            lse: lse.slice(),
            d_vec: d_vec.slice(),
            dq: dq.slice(),
            dk: dk.slice(),
            dv: dv.slice(),
            batch,
            num_q_heads,
            num_kv_heads,
            seq_len,
            scale: scale.unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt()),
            rope_theta,
            pos_offset,
        };
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let st_opt = strides.map(|s| s.inner);
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| {
                inner
                    .launch_with_strides(arena, st, &args, st_opt)
                    .map_err(map_codegen_err)
            })
        })
    }
}

fn vec_f32_to_numpy<'py>(
    py: Python<'py>,
    vals: Vec<f32>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = alloc_numpy_array(py, shape, "float32")?;
    let out = BorrowedMutBytes::from_obj(&arr)?;
    let nbytes = vals.len() * 4;
    if nbytes > 0 {
        let src = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, nbytes) };
        let dst = unsafe { std::slice::from_raw_parts_mut(out.send_mut_ptr().0, nbytes) };
        dst.copy_from_slice(src);
    }
    drop(out);
    Ok(arr)
}

#[pyfunction(name = "flash_attn_fwd_cpu_ref")]
#[pyo3(signature = (
    q, k, v,
    batch, num_q_heads, num_kv_heads, seq_len, head_dim,
    scale=None, causal=true, apply_rope=true, rope_theta=10000.0, pos_offset=0,
    layout=PyFlashAttnLayout::Bnhd
))]
#[allow(clippy::too_many_arguments)]
pub fn py_flash_attn_fwd_cpu_ref<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    k: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    batch: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_len: u32,
    head_dim: u32,
    scale: Option<f32>,
    causal: bool,
    apply_rope: bool,
    rope_theta: f32,
    pos_offset: u32,
    layout: PyFlashAttnLayout,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let qb = BorrowedSlice::<f32>::from_obj(q)?;
    let kb = BorrowedSlice::<f32>::from_obj(k)?;
    let vb = BorrowedSlice::<f32>::from_obj(v)?;
    let sc = scale.unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
    let (o, lse) = unsafe {
        flash_attn_fwd_cpu_ref(
            qb.as_slice(),
            kb.as_slice(),
            vb.as_slice(),
            batch,
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            sc,
            causal,
            apply_rope,
            rope_theta,
            pos_offset,
            layout.to_rust(),
        )
    };
    let o_shape = match layout {
        PyFlashAttnLayout::Bhnd => [
            batch as usize,
            num_q_heads as usize,
            seq_len as usize,
            head_dim as usize,
        ],
        PyFlashAttnLayout::Bnhd => [
            batch as usize,
            seq_len as usize,
            num_q_heads as usize,
            head_dim as usize,
        ],
    };
    let lse_shape = [batch as usize, num_q_heads as usize, seq_len as usize];
    Ok((vec_f32_to_numpy(py, o, &o_shape)?, vec_f32_to_numpy(py, lse, &lse_shape)?))
}

#[pyfunction(name = "flash_attn_bwd_cpu_ref")]
#[pyo3(signature = (
    q, k, v, o, d_o, lse,
    batch, num_q_heads, num_kv_heads, seq_len, head_dim,
    scale=None, causal=true, apply_rope=true, rope_theta=10000.0, pos_offset=0,
    layout=PyFlashAttnLayout::Bnhd
))]
#[allow(clippy::too_many_arguments)]
pub fn py_flash_attn_bwd_cpu_ref<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    k: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    o: &Bound<'py, PyAny>,
    d_o: &Bound<'py, PyAny>,
    lse: &Bound<'py, PyAny>,
    batch: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_len: u32,
    head_dim: u32,
    scale: Option<f32>,
    causal: bool,
    apply_rope: bool,
    rope_theta: f32,
    pos_offset: u32,
    layout: PyFlashAttnLayout,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let qb = BorrowedSlice::<f32>::from_obj(q)?;
    let kb = BorrowedSlice::<f32>::from_obj(k)?;
    let vb = BorrowedSlice::<f32>::from_obj(v)?;
    let ob = BorrowedSlice::<f32>::from_obj(o)?;
    let dob = BorrowedSlice::<f32>::from_obj(d_o)?;
    let lb = BorrowedSlice::<f32>::from_obj(lse)?;
    let sc = scale.unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
    let (dq, dk, dv) = unsafe {
        flash_attn_bwd_cpu_ref(
            qb.as_slice(),
            kb.as_slice(),
            vb.as_slice(),
            ob.as_slice(),
            dob.as_slice(),
            lb.as_slice(),
            batch,
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            sc,
            causal,
            apply_rope,
            rope_theta,
            pos_offset,
            layout.to_rust(),
        )
    };
    let (q_shape, kv_shape) = match layout {
        PyFlashAttnLayout::Bhnd => (
            [
                batch as usize,
                num_q_heads as usize,
                seq_len as usize,
                head_dim as usize,
            ],
            [
                batch as usize,
                num_kv_heads as usize,
                seq_len as usize,
                head_dim as usize,
            ],
        ),
        PyFlashAttnLayout::Bnhd => (
            [
                batch as usize,
                seq_len as usize,
                num_q_heads as usize,
                head_dim as usize,
            ],
            [
                batch as usize,
                seq_len as usize,
                num_kv_heads as usize,
                head_dim as usize,
            ],
        ),
    };
    Ok((
        vec_f32_to_numpy(py, dq, &q_shape)?,
        vec_f32_to_numpy(py, dk, &kv_shape)?,
        vec_f32_to_numpy(py, dv, &kv_shape)?,
    ))
}

// ============================================================================
// Optimizers: AdamWParams, AdamWF32Kernel, AdamWQ4Config, AdamWQ4StochasticKernel
// ============================================================================

#[pyclass(name = "AdamWParams", from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyAdamWParams {
    pub inner: AdamWParams,
}

#[pymethods]
impl PyAdamWParams {
    #[new]
    #[pyo3(signature = (
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        step=1,
        grad_scale=1.0,
        rng_seed=0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: u32,
        grad_scale: f32,
        rng_seed: u32,
    ) -> PyResult<Self> {
        let p = AdamWParams {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step,
            grad_scale,
            rng_seed,
        };
        p.validate().map_err(map_codegen_err)?;
        Ok(Self { inner: p })
    }

    #[getter]
    pub fn lr(&self) -> f32 {
        self.inner.lr
    }
    #[getter]
    pub fn beta1(&self) -> f32 {
        self.inner.beta1
    }
    #[getter]
    pub fn beta2(&self) -> f32 {
        self.inner.beta2
    }
    #[getter]
    pub fn eps(&self) -> f32 {
        self.inner.eps
    }
    #[getter]
    pub fn weight_decay(&self) -> f32 {
        self.inner.weight_decay
    }
    #[getter]
    pub fn step(&self) -> u32 {
        self.inner.step
    }
    #[getter]
    pub fn grad_scale(&self) -> f32 {
        self.inner.grad_scale
    }
    #[getter]
    pub fn rng_seed(&self) -> u32 {
        self.inner.rng_seed
    }

    pub fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(map_codegen_err)
    }

    pub fn __repr__(&self) -> String {
        format!(
            "AdamWParams(lr={}, beta1={}, beta2={}, eps={}, wd={}, step={}, seed={})",
            self.inner.lr,
            self.inner.beta1,
            self.inner.beta2,
            self.inner.eps,
            self.inner.weight_decay,
            self.inner.step,
            self.inner.rng_seed
        )
    }
}

#[pyclass(name = "AdamWF32Kernel")]
pub struct PyAdamWF32Kernel {
    inner: Arc<AdamWF32Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdamWF32Kernel {
    #[staticmethod]
    #[pyo3(signature = (ctx, target=None))]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let arch = extract_target_arch(target, &ctx.inner)?;
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py
            .detach(move || AdamWF32Kernel::compile(&inner_ctx, arch).map_err(map_codegen_err))?;
        Ok(Self {
            inner: Arc::new(k),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn target(&self) -> PyTargetArch {
        PyTargetArch::from_rust(self.inner.target())
    }

    #[getter]
    pub fn jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.jit_stats())
    }

    #[getter]
    pub fn occupancy(&self) -> Option<PyOccupancyInfo> {
        self.inner.occupancy().map(PyOccupancyInfo::from)
    }

    #[pyo3(signature = (
        w, grad, m, v, numel, params, stream=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w: &PyDeviceBuffer,
        grad: &PyDeviceBuffer,
        m: &PyDeviceBuffer,
        v: &PyDeviceBuffer,
        numel: u32,
        params: PyAdamWParams,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w.backing().clone();
        grad.ensure_same_arena(&backing, "AdamWF32Kernel.launch grad")?;
        m.ensure_same_arena(&backing, "AdamWF32Kernel.launch m")?;
        v.ensure_same_arena(&backing, "AdamWF32Kernel.launch v")?;
        let args = AdamWF32LaunchArgs {
            w: w.slice(),
            grad: grad.slice(),
            m: m.slice(),
            v: v.slice(),
            numel,
            params: params.inner,
        };
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| inner.launch(arena, st, &args).map_err(map_codegen_err))
        })
    }
}

#[pyclass(name = "AdamWQ4Config", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyAdamWQ4Config {
    pub inner: AdamWQ4Config,
}

#[pymethods]
impl PyAdamWQ4Config {
    #[new]
    #[pyo3(signature = (group_size=32, arch=PyTargetArch::Sm61))]
    pub fn new(group_size: usize, arch: PyTargetArch) -> PyResult<Self> {
        let cfg = AdamWQ4Config {
            group_size,
            arch: arch.to_rust(),
        };
        cfg.validate().map_err(map_codegen_err)?;
        Ok(Self { inner: cfg })
    }

    #[getter]
    pub fn group_size(&self) -> usize {
        self.inner.group_size
    }

    #[getter]
    pub fn kernel_name(&self) -> String {
        self.inner.kernel_name()
    }
}

#[pyclass(name = "AdamWQ4StochasticKernel")]
pub struct PyAdamWQ4StochasticKernel {
    inner: Arc<AdamWQ4StochasticKernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdamWQ4StochasticKernel {
    #[staticmethod]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        config: PyAdamWQ4Config,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            AdamWQ4StochasticKernel::compile(&inner_ctx, config.inner).map_err(map_codegen_err)
        })?;
        Ok(Self {
            inner: Arc::new(k),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn config(&self) -> PyAdamWQ4Config {
        PyAdamWQ4Config {
            inner: self.inner.config(),
        }
    }

    #[getter]
    pub fn group_size(&self) -> usize {
        self.inner.group_size()
    }

    #[getter]
    pub fn jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.jit_stats())
    }

    #[getter]
    pub fn occupancy(&self) -> Option<PyOccupancyInfo> {
        self.inner.occupancy().map(PyOccupancyInfo::from)
    }

    #[pyo3(signature = (w_q4, grad, m, v, numel, params, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w_q4: &PyDeviceBuffer,
        grad: &PyDeviceBuffer,
        m: &PyDeviceBuffer,
        v: &PyDeviceBuffer,
        numel: u32,
        params: PyAdamWParams,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w_q4.backing().clone();
        grad.ensure_same_arena(&backing, "AdamWQ4StochasticKernel.launch grad")?;
        m.ensure_same_arena(&backing, "AdamWQ4StochasticKernel.launch m")?;
        v.ensure_same_arena(&backing, "AdamWQ4StochasticKernel.launch v")?;
        let args = AdamWQ4LaunchArgs {
            w_q4: w_q4.slice(),
            grad: grad.slice(),
            m: m.slice(),
            v: v.slice(),
            numel,
            params: params.inner,
        };
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| inner.launch(arena, st, &args).map_err(map_codegen_err))
        })
    }
}

#[pyfunction(name = "adamw_f32_cpu_ref")]
pub fn py_adamw_f32_cpu_ref<'py>(
    py: Python<'py>,
    w: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    m: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    params: PyAdamWParams,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let wb = BorrowedSlice::<f32>::from_obj(w)?;
    let gb = BorrowedSlice::<f32>::from_obj(grad)?;
    let mb = BorrowedSlice::<f32>::from_obj(m)?;
    let vb = BorrowedSlice::<f32>::from_obj(v)?;
    let mut w_vec = unsafe { wb.as_slice() }.to_vec();
    let mut m_vec = unsafe { mb.as_slice() }.to_vec();
    let mut v_vec = unsafe { vb.as_slice() }.to_vec();
    let shape = wb.shape().to_vec();
    adamw_f32_cpu_ref(
        &mut w_vec,
        unsafe { gb.as_slice() },
        &mut m_vec,
        &mut v_vec,
        params.inner,
    )
    .map_err(map_codegen_err)?;
    Ok((
        vec_f32_to_numpy(py, w_vec, &shape)?,
        vec_f32_to_numpy(py, m_vec, &shape)?,
        vec_f32_to_numpy(py, v_vec, &shape)?,
    ))
}

#[pyfunction(name = "adamw_q4_expected_fp32_cpu_ref")]
#[allow(clippy::too_many_arguments)]
pub fn py_adamw_q4_expected_fp32_cpu_ref<'py>(
    py: Python<'py>,
    w_q4_bytes: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    m: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    numel: usize,
    group_size: usize,
    params: PyAdamWParams,
) -> PyResult<Bound<'py, PyTuple>> {
    let wb = BorrowedBytes::from_obj(w_q4_bytes)?;
    let gb = BorrowedSlice::<f32>::from_obj(grad)?;
    let mb = BorrowedSlice::<f32>::from_obj(m)?;
    let vb = BorrowedSlice::<f32>::from_obj(v)?;
    let mut m_vec = unsafe { mb.as_slice() }.to_vec();
    let mut v_vec = unsafe { vb.as_slice() }.to_vec();
    let exp: AdamWQ4Expected = adamw_q4_expected_fp32_cpu_ref(
        unsafe { wb.as_slice() },
        unsafe { gb.as_slice() },
        &mut m_vec,
        &mut v_vec,
        numel,
        group_size,
        params.inner,
    )
    .map_err(map_codegen_err)?;
    let w_arr = vec_f32_to_numpy(py, exp.w_fp32, &[numel])?;
    let s_len = exp.scales.len();
    let s_arr = vec_f32_to_numpy(py, exp.scales, &[s_len])?;
    let m_arr = vec_f32_to_numpy(py, m_vec, &[numel])?;
    let v_arr = vec_f32_to_numpy(py, v_vec, &[numel])?;
    PyTuple::new(py, [w_arr, s_arr, m_arr, v_arr])
}

#[allow(dead_code)]
fn _unused() {
    let _ = (TargetArch::Sm61, PyValueError::new_err(""));
}

pub fn register_kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGemmF32Variant>()?;
    m.add_class::<PyGemmF32Config>()?;
    m.add_class::<PyGemmF32Kernel>()?;
    m.add_class::<PyGemmQ4Variant>()?;
    m.add_class::<PyGemmQ4Config>()?;
    m.add_class::<PyGemmQ4Kernel>()?;
    m.add_class::<PyFlashAttnLayout>()?;
    m.add_class::<PyFlashAttnConfig>()?;
    m.add_class::<PyFlashAttnQkvStrides>()?;
    m.add_class::<PyFlashAttnFwdKernel>()?;
    m.add_class::<PyFlashAttnBwdKernel>()?;
    m.add_class::<PyAdamWParams>()?;
    m.add_class::<PyAdamWF32Kernel>()?;
    m.add_class::<PyAdamWQ4Config>()?;
    m.add_class::<PyAdamWQ4StochasticKernel>()?;
    m.add_function(wrap_pyfunction!(py_flash_attn_lse_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_workspace_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_packed_qkv_views, m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_fwd_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_bwd_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_f32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_q4_expected_fp32_cpu_ref, m)?)?;
    Ok(())
}
