use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};

use xla_codegen::{
    adafactor_1d_f32_cpu_ref, adafactor_1d_state_bytes, adafactor_2d_f32_cpu_ref,
    adafactor_2d_layout, adafactor_2d_q4_expected_fp32_cpu_ref, adafactor_scratch_bytes,
    adamw_4bit_f32_cpu_ref, adamw_4bit_q4_expected_fp32_cpu_ref, adamw_8bit_f32_cpu_ref,
    adamw_8bit_q4_expected_fp32_cpu_ref, adamw_f32_cpu_ref, adamw_q4_expected_fp32_cpu_ref,
    decode_q4_signed_host, decode_q4_unsigned_sqrt_host, decode_q8_signed_host,
    decode_q8_unsigned_sqrt_host, embedding_fwd_q4_cpu_ref, encode_q4_signed_host,
    encode_q4_unsigned_sqrt_host, encode_q8_signed_host, encode_q8_unsigned_sqrt_host,
    flash_attn_bwd_cpu_ref, flash_attn_fwd_cpu_ref, flash_attn_lse_bytes,
    flash_attn_packed_qkv_views, flash_attn_workspace_bytes, quant4_layout, quant8_layout,
    Adafactor1DLaunchArgs, Adafactor2DF32LaunchArgs, Adafactor2DLayout, Adafactor2DQ4LaunchArgs,
    AdafactorF32MatrixKernel, AdafactorF32VectorKernel, AdafactorFactors2DKernel,
    AdafactorFactors2DLaunchArgs, AdafactorQ4Kernel, AdamW4BitF32Kernel, AdamW4BitQ4Kernel,
    AdamW8BitF32Kernel, AdamW8BitQ4Kernel, AdamWF32Kernel, AdamWF32LaunchArgs, AdamWParams,
    AdamWQ4Config, AdamWQ4Expected, AdamWQ4LaunchArgs, AdamWQ4StochasticKernel,
    AdamWQuantF32LaunchArgs, AdamWQuantQ4LaunchArgs, EmbeddingFwdQ4F16Kernel,
    EmbeddingFwdQ4Kernel, FlashAttnBwdKernel, FlashAttnBwdLaunchArgs, FlashAttnConfig,
    FlashAttnFwdKernel, FlashAttnFwdLaunchArgs, FlashAttnLayout, FlashAttnQkvStrides,
    GemmF32Config, GemmF32Kernel, GemmF32LaunchArgs, GemmF32Variant, GemmQ4Config, GemmQ4Kernel,
    GemmQ4LaunchArgs, GemmQ4Variant, OptimizerKind, QuantStateLayout, TargetArch,
};
use xla_runtime::{DeviceContext, StreamKind};

use crate::buffers::{
    alloc_numpy_array, BorrowedBytes, BorrowedMutBytes, BorrowedSlice, BufferDType, PyDeviceBuffer,
};
use crate::codegen::{
    extract_target_arch, extract_target_arch_default, PyEpilogueKind, PyOccupancyInfo, PyTargetArch,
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
        target=None,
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
        target: Option<&Bound<'_, PyAny>>,
        bm: u32,
        bn: u32,
        bk: u32,
        tm: u32,
        tn: u32,
        max_registers: Option<u32>,
    ) -> PyResult<Self> {
        let ep = epilogue.map_or(xla_codegen::EpilogueKind::None, |e| e.inner);
        let target_arch = extract_target_arch_default(target, TargetArch::Sm61)?;
        let cfg = GemmF32Config {
            bm,
            bn,
            bk,
            tm,
            tn,
            transpose_lhs,
            transpose_rhs,
            epilogue: ep,
            target: target_arch,
            max_registers,
        };
        cfg.validate().map_err(map_codegen_err)?;
        Ok(Self { inner: cfg })
    }

    #[staticmethod]
    #[pyo3(signature = (transpose_lhs=false, transpose_rhs=false, epilogue=None, target=None))]
    pub fn baseline(
        transpose_lhs: bool,
        transpose_rhs: bool,
        epilogue: Option<PyEpilogueKind>,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ep = epilogue.map_or(xla_codegen::EpilogueKind::None, |e| e.inner);
        let target_arch = extract_target_arch_default(target, TargetArch::Sm61)?;
        Ok(Self {
            inner: GemmF32Config::baseline(transpose_lhs, transpose_rhs, ep, target_arch),
        })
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
        target=None,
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
        target: Option<&Bound<'_, PyAny>>,
        transpose_lhs: bool,
        bm: u32,
        bn: u32,
        bk: u32,
        tm: u32,
        tn: u32,
        max_registers: Option<u32>,
    ) -> PyResult<Self> {
        let ep = epilogue.map_or(xla_codegen::EpilogueKind::None, |e| e.inner);
        let target_arch = extract_target_arch_default(target, TargetArch::Sm61)?;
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
            target: target_arch,
            max_registers,
        };
        cfg.validate().map_err(map_codegen_err)?;
        Ok(Self { inner: cfg })
    }

    #[staticmethod]
    #[pyo3(signature = (group_size=32, transpose_rhs=true, epilogue=None, target=None))]
    pub fn baseline(
        group_size: u32,
        transpose_rhs: bool,
        epilogue: Option<PyEpilogueKind>,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ep = epilogue.map_or(xla_codegen::EpilogueKind::None, |e| e.inner);
        let target_arch = extract_target_arch_default(target, TargetArch::Sm61)?;
        Ok(Self {
            inner: GemmQ4Config::baseline(group_size, transpose_rhs, ep, target_arch),
        })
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
        arch=None
    ))]
    pub fn new(
        head_dim: u32,
        causal: bool,
        apply_rope: bool,
        layout: PyFlashAttnLayout,
        arch: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target_arch = extract_target_arch_default(arch, TargetArch::Sm61)?;
        let cfg = FlashAttnConfig {
            head_dim,
            causal,
            apply_rope,
            layout: layout.to_rust(),
            arch: target_arch,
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
    #[pyo3(signature = (group_size=32, arch=None))]
    pub fn new(group_size: usize, arch: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let target_arch = extract_target_arch_default(arch, TargetArch::Sm61)?;
        let cfg = AdamWQ4Config {
            group_size,
            arch: target_arch,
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

// ============================================================================
// OptimizerKind, QuantStateLayout, Quantized AdamW, Adafactor, Q4 Embeddings
// ============================================================================

#[pyclass(name = "OptimizerKind", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyOptimizerKind {
    AdamWFp32 = 0,
    AdamW8Bit = 1,
    AdamW4Bit = 2,
    Adafactor = 3,
    AdamW8BitCpuOffload = 4,
    AdamW4BitCpuOffload = 5,
}

impl PyOptimizerKind {
    #[inline]
    pub fn to_rust(self) -> OptimizerKind {
        match self {
            PyOptimizerKind::AdamWFp32 => OptimizerKind::AdamWFp32,
            PyOptimizerKind::AdamW8Bit => OptimizerKind::AdamW8Bit,
            PyOptimizerKind::AdamW4Bit => OptimizerKind::AdamW4Bit,
            PyOptimizerKind::Adafactor => OptimizerKind::Adafactor,
            PyOptimizerKind::AdamW8BitCpuOffload => OptimizerKind::AdamW8BitCpuOffload,
            PyOptimizerKind::AdamW4BitCpuOffload => OptimizerKind::AdamW4BitCpuOffload,
        }
    }

    #[inline]
    pub fn from_rust(k: OptimizerKind) -> Self {
        match k {
            OptimizerKind::AdamWFp32 => PyOptimizerKind::AdamWFp32,
            OptimizerKind::AdamW8Bit => PyOptimizerKind::AdamW8Bit,
            OptimizerKind::AdamW4Bit => PyOptimizerKind::AdamW4Bit,
            OptimizerKind::Adafactor => PyOptimizerKind::Adafactor,
            OptimizerKind::AdamW8BitCpuOffload => PyOptimizerKind::AdamW8BitCpuOffload,
            OptimizerKind::AdamW4BitCpuOffload => PyOptimizerKind::AdamW4BitCpuOffload,
        }
    }
}

impl From<OptimizerKind> for PyOptimizerKind {
    fn from(k: OptimizerKind) -> Self {
        Self::from_rust(k)
    }
}

#[pymethods]
impl PyOptimizerKind {
    #[getter]
    pub fn is_cpu_offloaded(&self) -> bool {
        self.to_rust().is_cpu_offloaded()
    }

    #[getter]
    pub fn is_8bit(&self) -> bool {
        self.to_rust().is_8bit()
    }

    #[getter]
    pub fn is_4bit(&self) -> bool {
        self.to_rust().is_4bit()
    }

    #[getter]
    pub fn is_adafactor(&self) -> bool {
        self.to_rust().is_adafactor()
    }

    #[getter]
    pub fn label(&self) -> &'static str {
        self.to_rust().label()
    }

    #[getter]
    pub fn name(&self) -> &'static str {
        match self {
            PyOptimizerKind::AdamWFp32 => "AdamWFp32",
            PyOptimizerKind::AdamW8Bit => "AdamW8Bit",
            PyOptimizerKind::AdamW4Bit => "AdamW4Bit",
            PyOptimizerKind::Adafactor => "Adafactor",
            PyOptimizerKind::AdamW8BitCpuOffload => "AdamW8BitCpuOffload",
            PyOptimizerKind::AdamW4BitCpuOffload => "AdamW4BitCpuOffload",
        }
    }

    pub fn __str__(&self) -> &'static str {
        self.to_rust().label()
    }
}

#[pyclass(name = "QuantStateLayout", eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyQuantStateLayout {
    #[pyo3(get)]
    pub numel: usize,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub data_bytes: usize,
    #[pyo3(get)]
    pub scales_offset: usize,
    #[pyo3(get)]
    pub num_blocks: usize,
    #[pyo3(get)]
    pub total_bytes: usize,
}

impl From<QuantStateLayout> for PyQuantStateLayout {
    fn from(l: QuantStateLayout) -> Self {
        Self {
            numel: l.numel,
            block_size: l.block_size,
            data_bytes: l.data_bytes,
            scales_offset: l.scales_offset,
            num_blocks: l.num_blocks,
            total_bytes: l.total_bytes,
        }
    }
}

#[pymethods]
impl PyQuantStateLayout {
    pub fn __repr__(&self) -> String {
        format!(
            "QuantStateLayout(numel={}, block_size={}, data_bytes={}, scales_offset={}, num_blocks={}, total_bytes={})",
            self.numel,
            self.block_size,
            self.data_bytes,
            self.scales_offset,
            self.num_blocks,
            self.total_bytes
        )
    }
}

#[pyfunction(name = "quant8_layout")]
pub fn py_quant8_layout(numel: usize) -> PyQuantStateLayout {
    PyQuantStateLayout::from(quant8_layout(numel))
}

#[pyfunction(name = "quant4_layout")]
pub fn py_quant4_layout(numel: usize) -> PyQuantStateLayout {
    PyQuantStateLayout::from(quant4_layout(numel))
}

// --- Quantized AdamW Kernels (8-bit & 4-bit, FP32 & Q4) ---

#[pyclass(name = "AdamW8BitF32Kernel")]
pub struct PyAdamW8BitF32Kernel {
    inner: Arc<AdamW8BitF32Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdamW8BitF32Kernel {
    #[staticmethod]
    #[pyo3(signature = (ctx, target=None))]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let arch = extract_target_arch(target, &ctx.inner)?;
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            AdamW8BitF32Kernel::compile(&inner_ctx, arch).map_err(map_codegen_err)
        })?;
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

    #[pyo3(signature = (w, grad, m_q, v_q, numel, params, elem_offset=0, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w: &PyDeviceBuffer,
        grad: &PyDeviceBuffer,
        m_q: &PyDeviceBuffer,
        v_q: &PyDeviceBuffer,
        numel: u32,
        params: PyAdamWParams,
        elem_offset: u32,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w.backing().clone();
        grad.ensure_same_arena(&backing, "AdamW8BitF32Kernel.launch grad")?;
        m_q.ensure_same_arena(&backing, "AdamW8BitF32Kernel.launch m_q")?;
        v_q.ensure_same_arena(&backing, "AdamW8BitF32Kernel.launch v_q")?;
        let args = AdamWQuantF32LaunchArgs {
            w: w.slice(),
            grad: grad.slice(),
            m_q: m_q.slice(),
            v_q: v_q.slice(),
            numel,
            elem_offset,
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

#[pyclass(name = "AdamW8BitQ4Kernel")]
pub struct PyAdamW8BitQ4Kernel {
    inner: Arc<AdamW8BitQ4Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdamW8BitQ4Kernel {
    #[staticmethod]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        config: PyAdamWQ4Config,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            AdamW8BitQ4Kernel::compile(&inner_ctx, config.inner).map_err(map_codegen_err)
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

    #[pyo3(signature = (w_q4, grad, m_q, v_q, numel, params, elem_offset=0, w_total_numel=None, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w_q4: &PyDeviceBuffer,
        grad: &PyDeviceBuffer,
        m_q: &PyDeviceBuffer,
        v_q: &PyDeviceBuffer,
        numel: u32,
        params: PyAdamWParams,
        elem_offset: u32,
        w_total_numel: Option<u32>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w_q4.backing().clone();
        grad.ensure_same_arena(&backing, "AdamW8BitQ4Kernel.launch grad")?;
        m_q.ensure_same_arena(&backing, "AdamW8BitQ4Kernel.launch m_q")?;
        v_q.ensure_same_arena(&backing, "AdamW8BitQ4Kernel.launch v_q")?;
        let args = AdamWQuantQ4LaunchArgs {
            w_q4: w_q4.slice(),
            grad: grad.slice(),
            m_q: m_q.slice(),
            v_q: v_q.slice(),
            numel,
            elem_offset,
            w_total_numel: w_total_numel.unwrap_or(numel),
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

#[pyclass(name = "AdamW4BitF32Kernel")]
pub struct PyAdamW4BitF32Kernel {
    inner: Arc<AdamW4BitF32Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdamW4BitF32Kernel {
    #[staticmethod]
    #[pyo3(signature = (ctx, target=None))]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let arch = extract_target_arch(target, &ctx.inner)?;
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            AdamW4BitF32Kernel::compile(&inner_ctx, arch).map_err(map_codegen_err)
        })?;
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

    #[pyo3(signature = (w, grad, m_q, v_q, numel, params, elem_offset=0, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w: &PyDeviceBuffer,
        grad: &PyDeviceBuffer,
        m_q: &PyDeviceBuffer,
        v_q: &PyDeviceBuffer,
        numel: u32,
        params: PyAdamWParams,
        elem_offset: u32,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w.backing().clone();
        grad.ensure_same_arena(&backing, "AdamW4BitF32Kernel.launch grad")?;
        m_q.ensure_same_arena(&backing, "AdamW4BitF32Kernel.launch m_q")?;
        v_q.ensure_same_arena(&backing, "AdamW4BitF32Kernel.launch v_q")?;
        let args = AdamWQuantF32LaunchArgs {
            w: w.slice(),
            grad: grad.slice(),
            m_q: m_q.slice(),
            v_q: v_q.slice(),
            numel,
            elem_offset,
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

#[pyclass(name = "AdamW4BitQ4Kernel")]
pub struct PyAdamW4BitQ4Kernel {
    inner: Arc<AdamW4BitQ4Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdamW4BitQ4Kernel {
    #[staticmethod]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        config: PyAdamWQ4Config,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            AdamW4BitQ4Kernel::compile(&inner_ctx, config.inner).map_err(map_codegen_err)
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

    #[pyo3(signature = (w_q4, grad, m_q, v_q, numel, params, elem_offset=0, w_total_numel=None, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w_q4: &PyDeviceBuffer,
        grad: &PyDeviceBuffer,
        m_q: &PyDeviceBuffer,
        v_q: &PyDeviceBuffer,
        numel: u32,
        params: PyAdamWParams,
        elem_offset: u32,
        w_total_numel: Option<u32>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w_q4.backing().clone();
        grad.ensure_same_arena(&backing, "AdamW4BitQ4Kernel.launch grad")?;
        m_q.ensure_same_arena(&backing, "AdamW4BitQ4Kernel.launch m_q")?;
        v_q.ensure_same_arena(&backing, "AdamW4BitQ4Kernel.launch v_q")?;
        let args = AdamWQuantQ4LaunchArgs {
            w_q4: w_q4.slice(),
            grad: grad.slice(),
            m_q: m_q.slice(),
            v_q: v_q.slice(),
            numel,
            elem_offset,
            w_total_numel: w_total_numel.unwrap_or(numel),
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

// --- Adafactor Layout, Helpers & Kernels ---

#[pyclass(name = "Adafactor2DLayout", eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyAdafactor2DLayout {
    #[pyo3(get)]
    pub rows: usize,
    #[pyo3(get)]
    pub cols: usize,
    #[pyo3(get)]
    pub vr_bytes: usize,
    #[pyo3(get)]
    pub vc_bytes: usize,
    #[pyo3(get)]
    pub total_state_bytes: usize,
}

impl From<Adafactor2DLayout> for PyAdafactor2DLayout {
    fn from(l: Adafactor2DLayout) -> Self {
        Self {
            rows: l.rows,
            cols: l.cols,
            vr_bytes: l.vr_bytes,
            vc_bytes: l.vc_bytes,
            total_state_bytes: l.total_state_bytes,
        }
    }
}

#[pymethods]
impl PyAdafactor2DLayout {
    pub fn __repr__(&self) -> String {
        format!(
            "Adafactor2DLayout(rows={}, cols={}, vr_bytes={}, vc_bytes={}, total_state_bytes={})",
            self.rows, self.cols, self.vr_bytes, self.vc_bytes, self.total_state_bytes
        )
    }
}

#[pyfunction(name = "adafactor_2d_layout")]
pub fn py_adafactor_2d_layout(rows: usize, cols: usize) -> PyAdafactor2DLayout {
    PyAdafactor2DLayout::from(adafactor_2d_layout(rows, cols))
}

#[pyfunction(name = "adafactor_1d_state_bytes")]
pub fn py_adafactor_1d_state_bytes(numel: usize) -> usize {
    adafactor_1d_state_bytes(numel)
}

#[pyfunction(name = "adafactor_scratch_bytes")]
pub fn py_adafactor_scratch_bytes(rows: usize, cols: usize) -> usize {
    adafactor_scratch_bytes(rows, cols)
}

#[pyclass(name = "AdafactorF32VectorKernel")]
pub struct PyAdafactorF32VectorKernel {
    inner: Arc<AdafactorF32VectorKernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdafactorF32VectorKernel {
    #[staticmethod]
    #[pyo3(signature = (ctx, target=None))]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let arch = extract_target_arch(target, &ctx.inner)?;
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            AdafactorF32VectorKernel::compile(&inner_ctx, arch).map_err(map_codegen_err)
        })?;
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

    #[pyo3(signature = (w, grad, v, numel, params, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w: &PyDeviceBuffer,
        grad: &PyDeviceBuffer,
        v: &PyDeviceBuffer,
        numel: u32,
        params: PyAdamWParams,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w.backing().clone();
        grad.ensure_same_arena(&backing, "AdafactorF32VectorKernel.launch grad")?;
        v.ensure_same_arena(&backing, "AdafactorF32VectorKernel.launch v")?;
        let args = Adafactor1DLaunchArgs {
            w: w.slice(),
            grad: grad.slice(),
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

#[pyclass(name = "AdafactorFactors2DKernel")]
pub struct PyAdafactorFactors2DKernel {
    inner: Arc<AdafactorFactors2DKernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdafactorFactors2DKernel {
    #[staticmethod]
    #[pyo3(signature = (ctx, target=None))]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let arch = extract_target_arch(target, &ctx.inner)?;
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            AdafactorFactors2DKernel::compile(&inner_ctx, arch).map_err(map_codegen_err)
        })?;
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
    pub fn reduce_jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.reduce_jit_stats())
    }

    #[getter]
    pub fn finalize_jit_stats(&self) -> PyJitStats {
        PyJitStats::from(self.inner.finalize_jit_stats())
    }

    #[getter]
    pub fn reduce_occupancy(&self) -> Option<PyOccupancyInfo> {
        self.inner.reduce_occupancy().map(PyOccupancyInfo::from)
    }

    #[getter]
    pub fn finalize_occupancy(&self) -> Option<PyOccupancyInfo> {
        self.inner.finalize_occupancy().map(PyOccupancyInfo::from)
    }

    #[staticmethod]
    pub fn mean_vr_slice(
        scratch: &PyDeviceBuffer,
        rows: usize,
        cols: usize,
    ) -> PyResult<PyDeviceBuffer> {
        let s = AdafactorFactors2DKernel::mean_vr_slice(scratch.slice(), rows, cols)
            .map_err(map_codegen_err)?;
        PyDeviceBuffer::new(
            scratch.backing().clone(),
            s,
            vec![1],
            BufferDType::F32,
            Arc::clone(scratch.ctx()),
        )
    }

    #[pyo3(signature = (grad, v_r, v_c, scratch, rows, cols, params, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        grad: &PyDeviceBuffer,
        v_r: &PyDeviceBuffer,
        v_c: &PyDeviceBuffer,
        scratch: &PyDeviceBuffer,
        rows: u32,
        cols: u32,
        params: PyAdamWParams,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = grad.backing().clone();
        v_r.ensure_same_arena(&backing, "AdafactorFactors2DKernel.launch v_r")?;
        v_c.ensure_same_arena(&backing, "AdafactorFactors2DKernel.launch v_c")?;
        scratch.ensure_same_arena(&backing, "AdafactorFactors2DKernel.launch scratch")?;
        let args = AdafactorFactors2DLaunchArgs {
            grad: grad.slice(),
            v_r: v_r.slice(),
            v_c: v_c.slice(),
            scratch: scratch.slice(),
            rows,
            cols,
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

#[pyclass(name = "AdafactorF32MatrixKernel")]
pub struct PyAdafactorF32MatrixKernel {
    inner: Arc<AdafactorF32MatrixKernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdafactorF32MatrixKernel {
    #[staticmethod]
    #[pyo3(signature = (ctx, target=None))]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let arch = extract_target_arch(target, &ctx.inner)?;
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            AdafactorF32MatrixKernel::compile(&inner_ctx, arch).map_err(map_codegen_err)
        })?;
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

    #[pyo3(signature = (w, grad, v_r, v_c, mean_vr, rows, cols, params, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w: &PyDeviceBuffer,
        grad: &PyDeviceBuffer,
        v_r: &PyDeviceBuffer,
        v_c: &PyDeviceBuffer,
        mean_vr: &PyDeviceBuffer,
        rows: u32,
        cols: u32,
        params: PyAdamWParams,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w.backing().clone();
        grad.ensure_same_arena(&backing, "AdafactorF32MatrixKernel.launch grad")?;
        v_r.ensure_same_arena(&backing, "AdafactorF32MatrixKernel.launch v_r")?;
        v_c.ensure_same_arena(&backing, "AdafactorF32MatrixKernel.launch v_c")?;
        mean_vr.ensure_same_arena(&backing, "AdafactorF32MatrixKernel.launch mean_vr")?;
        let args = Adafactor2DF32LaunchArgs {
            w: w.slice(),
            grad: grad.slice(),
            v_r: v_r.slice(),
            v_c: v_c.slice(),
            mean_vr: mean_vr.slice(),
            rows,
            cols,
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

#[pyclass(name = "AdafactorQ4Kernel")]
pub struct PyAdafactorQ4Kernel {
    inner: Arc<AdafactorQ4Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyAdafactorQ4Kernel {
    #[staticmethod]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        config: PyAdamWQ4Config,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            AdafactorQ4Kernel::compile(&inner_ctx, config.inner).map_err(map_codegen_err)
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

    #[pyo3(signature = (w_q4, grad, v_r, v_c, mean_vr, rows, cols, params, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w_q4: &PyDeviceBuffer,
        grad: &PyDeviceBuffer,
        v_r: &PyDeviceBuffer,
        v_c: &PyDeviceBuffer,
        mean_vr: &PyDeviceBuffer,
        rows: u32,
        cols: u32,
        params: PyAdamWParams,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w_q4.backing().clone();
        grad.ensure_same_arena(&backing, "AdafactorQ4Kernel.launch grad")?;
        v_r.ensure_same_arena(&backing, "AdafactorQ4Kernel.launch v_r")?;
        v_c.ensure_same_arena(&backing, "AdafactorQ4Kernel.launch v_c")?;
        mean_vr.ensure_same_arena(&backing, "AdafactorQ4Kernel.launch mean_vr")?;
        let args = Adafactor2DQ4LaunchArgs {
            w_q4: w_q4.slice(),
            grad: grad.slice(),
            v_r: v_r.slice(),
            v_c: v_c.slice(),
            mean_vr: mean_vr.slice(),
            rows,
            cols,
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

// --- Q4 Embedding Lookup Kernels ---

#[pyclass(name = "EmbeddingFwdQ4Kernel")]
pub struct PyEmbeddingFwdQ4Kernel {
    inner: Arc<EmbeddingFwdQ4Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyEmbeddingFwdQ4Kernel {
    #[staticmethod]
    #[pyo3(signature = (ctx, group_size=32, target=None))]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        group_size: usize,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let arch = extract_target_arch(target, &ctx.inner)?;
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            EmbeddingFwdQ4Kernel::compile(&inner_ctx, group_size, arch).map_err(map_codegen_err)
        })?;
        Ok(Self {
            inner: Arc::new(k),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn group_size(&self) -> usize {
        self.inner.group_size()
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

    #[pyo3(signature = (w_q4, tokens, out_f32, num_tokens, vocab_size, d_model, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w_q4: &PyDeviceBuffer,
        tokens: &PyDeviceBuffer,
        out_f32: &PyDeviceBuffer,
        num_tokens: u32,
        vocab_size: u32,
        d_model: u32,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w_q4.backing().clone();
        tokens.ensure_same_arena(&backing, "EmbeddingFwdQ4Kernel.launch tokens")?;
        out_f32.ensure_same_arena(&backing, "EmbeddingFwdQ4Kernel.launch out_f32")?;
        let w_s = w_q4.slice();
        let t_s = tokens.slice();
        let o_s = out_f32.slice();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| {
                inner
                    .launch(arena, st, w_s, t_s, o_s, num_tokens, vocab_size, d_model)
                    .map_err(map_codegen_err)
            })
        })
    }
}

#[pyclass(name = "EmbeddingFwdQ4F16Kernel")]
pub struct PyEmbeddingFwdQ4F16Kernel {
    inner: Arc<EmbeddingFwdQ4F16Kernel>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyEmbeddingFwdQ4F16Kernel {
    #[staticmethod]
    #[pyo3(signature = (ctx, group_size=32, target=None))]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        group_size: usize,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let arch = extract_target_arch(target, &ctx.inner)?;
        let inner_ctx = Arc::clone(&ctx.inner);
        let k = py.detach(move || {
            EmbeddingFwdQ4F16Kernel::compile(&inner_ctx, group_size, arch).map_err(map_codegen_err)
        })?;
        Ok(Self {
            inner: Arc::new(k),
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn group_size(&self) -> usize {
        self.inner.group_size()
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

    #[pyo3(signature = (w_q4, tokens, out_f16, num_tokens, vocab_size, d_model, stream=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        py: Python<'_>,
        w_q4: &PyDeviceBuffer,
        tokens: &PyDeviceBuffer,
        out_f16: &PyDeviceBuffer,
        num_tokens: u32,
        vocab_size: u32,
        d_model: u32,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let backing = w_q4.backing().clone();
        tokens.ensure_same_arena(&backing, "EmbeddingFwdQ4F16Kernel.launch tokens")?;
        out_f16.ensure_same_arena(&backing, "EmbeddingFwdQ4F16Kernel.launch out_f16")?;
        let w_s = w_q4.slice();
        let t_s = tokens.slice();
        let o_s = out_f16.slice();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let st = ctx.stream(target_stream);
            backing.with_arena(|arena| {
                inner
                    .launch(arena, st, w_s, t_s, o_s, num_tokens, vocab_size, d_model)
                    .map_err(map_codegen_err)
            })
        })
    }
}

#[pyfunction(name = "embedding_fwd_q4_cpu_ref")]
pub fn py_embedding_fwd_q4_cpu_ref<'py>(
    py: Python<'py>,
    w_q4_bytes: &Bound<'py, PyAny>,
    tokens: &Bound<'py, PyAny>,
    vocab_size: usize,
    d_model: usize,
    group_size: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let wb = BorrowedBytes::from_obj(w_q4_bytes)?;
    let (tok_count, vals) = if let Ok(ts) = BorrowedSlice::<u32>::from_obj(tokens) {
        let out = unsafe {
            embedding_fwd_q4_cpu_ref(wb.as_slice(), ts.as_slice(), vocab_size, d_model, group_size)
        }
        .map_err(map_codegen_err)?;
        (ts.len(), out)
    } else {
        let tv: Vec<u32> = tokens.extract()?;
        let out = unsafe {
            embedding_fwd_q4_cpu_ref(wb.as_slice(), &tv, vocab_size, d_model, group_size)
        }
        .map_err(map_codegen_err)?;
        (tv.len(), out)
    };
    vec_f32_to_numpy(py, vals, &[tok_count, d_model])
}

// --- Quantized AdamW & Adafactor CPU Reference & Host Encode/Decode Helpers ---

#[pyfunction(name = "adamw_8bit_f32_cpu_ref")]
pub fn py_adamw_8bit_f32_cpu_ref<'py>(
    py: Python<'py>,
    w: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    m_q8: &Bound<'py, PyAny>,
    v_q8: &Bound<'py, PyAny>,
    params: PyAdamWParams,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let wb = BorrowedSlice::<f32>::from_obj(w)?;
    let gb = BorrowedSlice::<f32>::from_obj(grad)?;
    let mb = BorrowedBytes::from_obj(m_q8)?;
    let vb = BorrowedBytes::from_obj(v_q8)?;
    let mut w_vec = unsafe { wb.as_slice() }.to_vec();
    let mut m_vec = unsafe { mb.as_slice() }.to_vec();
    let mut v_vec = unsafe { vb.as_slice() }.to_vec();
    let shape = wb.shape().to_vec();
    adamw_8bit_f32_cpu_ref(
        &mut w_vec,
        unsafe { gb.as_slice() },
        &mut m_vec,
        &mut v_vec,
        params.inner,
    )
    .map_err(map_codegen_err)?;
    Ok((
        vec_f32_to_numpy(py, w_vec, &shape)?,
        PyBytes::new(py, &m_vec),
        PyBytes::new(py, &v_vec),
    ))
}

#[pyfunction(name = "adamw_8bit_q4_expected_fp32_cpu_ref")]
#[allow(clippy::too_many_arguments)]
pub fn py_adamw_8bit_q4_expected_fp32_cpu_ref<'py>(
    py: Python<'py>,
    w_q4_bytes: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    m_q8: &Bound<'py, PyAny>,
    v_q8: &Bound<'py, PyAny>,
    numel: usize,
    group_size: usize,
    params: PyAdamWParams,
) -> PyResult<Bound<'py, PyTuple>> {
    let wb = BorrowedBytes::from_obj(w_q4_bytes)?;
    let gb = BorrowedSlice::<f32>::from_obj(grad)?;
    let mb = BorrowedBytes::from_obj(m_q8)?;
    let vb = BorrowedBytes::from_obj(v_q8)?;
    let mut m_vec = unsafe { mb.as_slice() }.to_vec();
    let mut v_vec = unsafe { vb.as_slice() }.to_vec();
    let exp: AdamWQ4Expected = adamw_8bit_q4_expected_fp32_cpu_ref(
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
    let m_out = PyBytes::new(py, &m_vec).into_any();
    let v_out = PyBytes::new(py, &v_vec).into_any();
    PyTuple::new(py, [w_arr, s_arr, m_out, v_out])
}

#[pyfunction(name = "adamw_4bit_f32_cpu_ref")]
pub fn py_adamw_4bit_f32_cpu_ref<'py>(
    py: Python<'py>,
    w: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    m_q4: &Bound<'py, PyAny>,
    v_q4: &Bound<'py, PyAny>,
    params: PyAdamWParams,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let wb = BorrowedSlice::<f32>::from_obj(w)?;
    let gb = BorrowedSlice::<f32>::from_obj(grad)?;
    let mb = BorrowedBytes::from_obj(m_q4)?;
    let vb = BorrowedBytes::from_obj(v_q4)?;
    let mut w_vec = unsafe { wb.as_slice() }.to_vec();
    let mut m_vec = unsafe { mb.as_slice() }.to_vec();
    let mut v_vec = unsafe { vb.as_slice() }.to_vec();
    let shape = wb.shape().to_vec();
    adamw_4bit_f32_cpu_ref(
        &mut w_vec,
        unsafe { gb.as_slice() },
        &mut m_vec,
        &mut v_vec,
        params.inner,
    )
    .map_err(map_codegen_err)?;
    Ok((
        vec_f32_to_numpy(py, w_vec, &shape)?,
        PyBytes::new(py, &m_vec),
        PyBytes::new(py, &v_vec),
    ))
}

#[pyfunction(name = "adamw_4bit_q4_expected_fp32_cpu_ref")]
#[allow(clippy::too_many_arguments)]
pub fn py_adamw_4bit_q4_expected_fp32_cpu_ref<'py>(
    py: Python<'py>,
    w_q4_bytes: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    m_q4: &Bound<'py, PyAny>,
    v_q4: &Bound<'py, PyAny>,
    numel: usize,
    group_size: usize,
    params: PyAdamWParams,
) -> PyResult<Bound<'py, PyTuple>> {
    let wb = BorrowedBytes::from_obj(w_q4_bytes)?;
    let gb = BorrowedSlice::<f32>::from_obj(grad)?;
    let mb = BorrowedBytes::from_obj(m_q4)?;
    let vb = BorrowedBytes::from_obj(v_q4)?;
    let mut m_vec = unsafe { mb.as_slice() }.to_vec();
    let mut v_vec = unsafe { vb.as_slice() }.to_vec();
    let exp: AdamWQ4Expected = adamw_4bit_q4_expected_fp32_cpu_ref(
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
    let m_out = PyBytes::new(py, &m_vec).into_any();
    let v_out = PyBytes::new(py, &v_vec).into_any();
    PyTuple::new(py, [w_arr, s_arr, m_out, v_out])
}

#[pyfunction(name = "adafactor_1d_f32_cpu_ref")]
pub fn py_adafactor_1d_f32_cpu_ref<'py>(
    py: Python<'py>,
    w: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    params: PyAdamWParams,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let wb = BorrowedSlice::<f32>::from_obj(w)?;
    let gb = BorrowedSlice::<f32>::from_obj(grad)?;
    let vb = BorrowedSlice::<f32>::from_obj(v)?;
    let mut w_vec = unsafe { wb.as_slice() }.to_vec();
    let mut v_vec = unsafe { vb.as_slice() }.to_vec();
    let shape = wb.shape().to_vec();
    adafactor_1d_f32_cpu_ref(&mut w_vec, unsafe { gb.as_slice() }, &mut v_vec, params.inner)
        .map_err(map_codegen_err)?;
    Ok((
        vec_f32_to_numpy(py, w_vec, &shape)?,
        vec_f32_to_numpy(py, v_vec, &shape)?,
    ))
}

#[pyfunction(name = "adafactor_2d_f32_cpu_ref")]
#[allow(clippy::too_many_arguments)]
pub fn py_adafactor_2d_f32_cpu_ref<'py>(
    py: Python<'py>,
    w: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    v_r: &Bound<'py, PyAny>,
    v_c: &Bound<'py, PyAny>,
    rows: usize,
    cols: usize,
    params: PyAdamWParams,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let wb = BorrowedSlice::<f32>::from_obj(w)?;
    let gb = BorrowedSlice::<f32>::from_obj(grad)?;
    let vrb = BorrowedSlice::<f32>::from_obj(v_r)?;
    let vcb = BorrowedSlice::<f32>::from_obj(v_c)?;
    let mut w_vec = unsafe { wb.as_slice() }.to_vec();
    let mut vr_vec = unsafe { vrb.as_slice() }.to_vec();
    let mut vc_vec = unsafe { vcb.as_slice() }.to_vec();
    let w_shape = wb.shape().to_vec();
    adafactor_2d_f32_cpu_ref(
        &mut w_vec,
        unsafe { gb.as_slice() },
        &mut vr_vec,
        &mut vc_vec,
        rows,
        cols,
        params.inner,
    )
    .map_err(map_codegen_err)?;
    Ok((
        vec_f32_to_numpy(py, w_vec, &w_shape)?,
        vec_f32_to_numpy(py, vr_vec, &[rows])?,
        vec_f32_to_numpy(py, vc_vec, &[cols])?,
    ))
}

#[pyfunction(name = "adafactor_2d_q4_expected_fp32_cpu_ref")]
#[allow(clippy::too_many_arguments)]
pub fn py_adafactor_2d_q4_expected_fp32_cpu_ref<'py>(
    py: Python<'py>,
    w_q4_bytes: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    v_r: &Bound<'py, PyAny>,
    v_c: &Bound<'py, PyAny>,
    rows: usize,
    cols: usize,
    group_size: usize,
    params: PyAdamWParams,
) -> PyResult<Bound<'py, PyTuple>> {
    let wb = BorrowedBytes::from_obj(w_q4_bytes)?;
    let gb = BorrowedSlice::<f32>::from_obj(grad)?;
    let vrb = BorrowedSlice::<f32>::from_obj(v_r)?;
    let vcb = BorrowedSlice::<f32>::from_obj(v_c)?;
    let mut vr_vec = unsafe { vrb.as_slice() }.to_vec();
    let mut vc_vec = unsafe { vcb.as_slice() }.to_vec();
    let exp: AdamWQ4Expected = adafactor_2d_q4_expected_fp32_cpu_ref(
        unsafe { wb.as_slice() },
        unsafe { gb.as_slice() },
        &mut vr_vec,
        &mut vc_vec,
        rows,
        cols,
        group_size,
        params.inner,
    )
    .map_err(map_codegen_err)?;
    let w_arr = vec_f32_to_numpy(py, exp.w_fp32, &[rows, cols])?;
    let s_len = exp.scales.len();
    let s_arr = vec_f32_to_numpy(py, exp.scales, &[s_len])?;
    let vr_arr = vec_f32_to_numpy(py, vr_vec, &[rows])?;
    let vc_arr = vec_f32_to_numpy(py, vc_vec, &[cols])?;
    PyTuple::new(py, [w_arr, s_arr, vr_arr, vc_arr])
}

#[pyfunction(name = "encode_q8_signed_host")]
pub fn py_encode_q8_signed_host<'py>(
    py: Python<'py>,
    vals: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let s = BorrowedSlice::<f32>::from_obj(vals)?;
    let bytes = encode_q8_signed_host(unsafe { s.as_slice() });
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction(name = "encode_q8_unsigned_sqrt_host")]
pub fn py_encode_q8_unsigned_sqrt_host<'py>(
    py: Python<'py>,
    vals: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let s = BorrowedSlice::<f32>::from_obj(vals)?;
    let bytes = encode_q8_unsigned_sqrt_host(unsafe { s.as_slice() });
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction(name = "encode_q4_signed_host")]
pub fn py_encode_q4_signed_host<'py>(
    py: Python<'py>,
    vals: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let s = BorrowedSlice::<f32>::from_obj(vals)?;
    let bytes = encode_q4_signed_host(unsafe { s.as_slice() });
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction(name = "encode_q4_unsigned_sqrt_host")]
pub fn py_encode_q4_unsigned_sqrt_host<'py>(
    py: Python<'py>,
    vals: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let s = BorrowedSlice::<f32>::from_obj(vals)?;
    let bytes = encode_q4_unsigned_sqrt_host(unsafe { s.as_slice() });
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction(name = "decode_q8_signed_host")]
pub fn py_decode_q8_signed_host<'py>(
    py: Python<'py>,
    buf: &Bound<'py, PyAny>,
    numel: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let b = BorrowedBytes::from_obj(buf)?;
    let vals = decode_q8_signed_host(unsafe { b.as_slice() }, numel).map_err(map_codegen_err)?;
    vec_f32_to_numpy(py, vals, &[numel])
}

#[pyfunction(name = "decode_q8_unsigned_sqrt_host")]
pub fn py_decode_q8_unsigned_sqrt_host<'py>(
    py: Python<'py>,
    buf: &Bound<'py, PyAny>,
    numel: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let b = BorrowedBytes::from_obj(buf)?;
    let vals =
        decode_q8_unsigned_sqrt_host(unsafe { b.as_slice() }, numel).map_err(map_codegen_err)?;
    vec_f32_to_numpy(py, vals, &[numel])
}

#[pyfunction(name = "decode_q4_signed_host")]
pub fn py_decode_q4_signed_host<'py>(
    py: Python<'py>,
    buf: &Bound<'py, PyAny>,
    numel: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let b = BorrowedBytes::from_obj(buf)?;
    let vals = decode_q4_signed_host(unsafe { b.as_slice() }, numel).map_err(map_codegen_err)?;
    vec_f32_to_numpy(py, vals, &[numel])
}

#[pyfunction(name = "decode_q4_unsigned_sqrt_host")]
pub fn py_decode_q4_unsigned_sqrt_host<'py>(
    py: Python<'py>,
    buf: &Bound<'py, PyAny>,
    numel: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let b = BorrowedBytes::from_obj(buf)?;
    let vals =
        decode_q4_unsigned_sqrt_host(unsafe { b.as_slice() }, numel).map_err(map_codegen_err)?;
    vec_f32_to_numpy(py, vals, &[numel])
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
    m.add_class::<PyOptimizerKind>()?;
    m.add_class::<PyQuantStateLayout>()?;
    m.add_class::<PyAdamW8BitF32Kernel>()?;
    m.add_class::<PyAdamW8BitQ4Kernel>()?;
    m.add_class::<PyAdamW4BitF32Kernel>()?;
    m.add_class::<PyAdamW4BitQ4Kernel>()?;
    m.add_class::<PyAdafactor2DLayout>()?;
    m.add_class::<PyAdafactorF32VectorKernel>()?;
    m.add_class::<PyAdafactorFactors2DKernel>()?;
    m.add_class::<PyAdafactorF32MatrixKernel>()?;
    m.add_class::<PyAdafactorQ4Kernel>()?;
    m.add_class::<PyEmbeddingFwdQ4Kernel>()?;
    m.add_class::<PyEmbeddingFwdQ4F16Kernel>()?;
    m.add_function(wrap_pyfunction!(py_flash_attn_lse_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_workspace_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_packed_qkv_views, m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_fwd_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_bwd_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_f32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_q4_expected_fp32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_quant8_layout, m)?)?;
    m.add_function(wrap_pyfunction!(py_quant4_layout, m)?)?;
    m.add_function(wrap_pyfunction!(py_adafactor_2d_layout, m)?)?;
    m.add_function(wrap_pyfunction!(py_adafactor_1d_state_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_adafactor_scratch_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_embedding_fwd_q4_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_8bit_f32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_8bit_q4_expected_fp32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_4bit_f32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_4bit_q4_expected_fp32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adafactor_1d_f32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adafactor_2d_f32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_adafactor_2d_q4_expected_fp32_cpu_ref, m)?)?;
    m.add_function(wrap_pyfunction!(py_encode_q8_signed_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_encode_q8_unsigned_sqrt_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_encode_q4_signed_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_encode_q4_unsigned_sqrt_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_q8_signed_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_q8_unsigned_sqrt_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_q4_signed_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_q4_unsigned_sqrt_host, m)?)?;
    Ok(())
}
