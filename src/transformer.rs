use std::sync::{Arc, Mutex};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use xla_codegen::{
    dequantize_q4_host, plan_transformer_memory, quantize_q4_host, validate_q4_bytes,
    OptimizerKind, RematPolicy, StepProfile, TargetArch, Transformer4BitConfig,
    Transformer4BitEngine, TransformerKernelStat, TransformerMemoryStats, TransformerVramStats,
};
use xla_ir::DType;
use xla_runtime::{DeviceContext, StreamKind};

use crate::buffers::{alloc_numpy_array, BorrowedBytes, BorrowedMutBytes, BorrowedSlice};
use crate::codegen::{
    extract_target_arch, extract_target_arch_default, PyOccupancyInfo, PyTargetArch,
};
use crate::error::{map_codegen_err, map_lock_err};
use crate::interop::{
    extract_pathbuf, PyCheckpointHeader, PyCheckpointMode, PyGgufExportOptions, PyGgufFileInfo,
    PyLoadCheckpointOptions, PyLoadedCheckpoint, PySafetensorsExportOptions, PySafetensorsHeader,
    PyTrainingCheckpointMeta, PyTransformerTensorDesc,
};
use crate::kernels::{PyAdamWParams, PyOptimizerKind};
use crate::runtime::{PyDeviceContext, PyGpuStream, PyJitStats};

// ============================================================================
// RematPolicy & Transformer4BitConfig
// ============================================================================

#[pyclass(name = "RematPolicy", eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyRematPolicy {
    pub inner: RematPolicy,
}

#[pymethods]
impl PyRematPolicy {
    #[staticmethod]
    pub fn none() -> Self {
        Self {
            inner: RematPolicy::None,
        }
    }

    #[staticmethod]
    pub fn cheap_remat() -> Self {
        Self {
            inner: RematPolicy::CheapRemat,
        }
    }

    #[staticmethod]
    pub fn every_k(k: usize) -> Self {
        Self {
            inner: RematPolicy::EveryK(k),
        }
    }

    #[staticmethod]
    pub fn full() -> Self {
        Self {
            inner: RematPolicy::Full,
        }
    }

    #[staticmethod]
    pub fn auto_budget(budget_bytes: usize) -> Self {
        Self {
            inner: RematPolicy::AutoBudget { budget_bytes },
        }
    }

    pub fn label(&self) -> String {
        self.inner.label()
    }

    pub fn saves_layer_work(&self, layer_idx: usize) -> bool {
        self.inner.saves_layer_work(layer_idx)
    }

    pub fn saves_cheap_acts(&self) -> bool {
        self.inner.saves_cheap_acts()
    }

    pub fn __repr__(&self) -> String {
        format!("RematPolicy({})", self.inner.label())
    }
}

#[pyclass(name = "Transformer4BitConfig", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyTransformer4BitConfig {
    pub inner: Transformer4BitConfig,
}

#[pymethods]
impl PyTransformer4BitConfig {
    #[new]
    #[pyo3(signature = (
        vocab_size,
        n_layers,
        d_model,
        n_heads,
        n_kv_heads,
        head_dim,
        d_ffn,
        q4_group_size=32,
        batch_size=1,
        seq_len=128,
        rope_theta=10000.0,
        rms_eps=1e-5,
        checkpoint_layers=false,
        remat_policy=None,
        streaming_optimizer=false,
        f16_gate_up=true,
        f16_residual=true,
        lm_head_chunk_tokens=2048,
        num_slots=1,
        arch=None,
        optimizer_kind=PyOptimizerKind::AdamWFp32,
        q4_embeddings=false,
        tie_embeddings=false,
        max_host_ram_bytes=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab_size: usize,
        n_layers: usize,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        d_ffn: usize,
        q4_group_size: usize,
        batch_size: usize,
        seq_len: usize,
        rope_theta: f32,
        rms_eps: f32,
        checkpoint_layers: bool,
        remat_policy: Option<PyRematPolicy>,
        streaming_optimizer: bool,
        f16_gate_up: bool,
        f16_residual: bool,
        lm_head_chunk_tokens: usize,
        num_slots: usize,
        arch: Option<&Bound<'_, PyAny>>,
        optimizer_kind: PyOptimizerKind,
        q4_embeddings: bool,
        tie_embeddings: bool,
        max_host_ram_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let target_arch = extract_target_arch_default(arch, xla_codegen::TargetArch::Sm61)?;
        let cfg = Transformer4BitConfig {
            vocab_size,
            n_layers,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            d_ffn,
            q4_group_size,
            batch_size,
            seq_len,
            rope_theta,
            rms_eps,
            checkpoint_layers,
            remat_policy: remat_policy.map(|p| p.inner),
            streaming_optimizer,
            f16_gate_up,
            f16_residual,
            optimizer_kind: optimizer_kind.to_rust(),
            q4_embeddings,
            tie_embeddings,
            max_host_ram_bytes,
            lm_head_chunk_tokens,
            num_slots,
            arch: target_arch,
        };
        cfg.validate().map_err(map_codegen_err)?;
        Ok(Self { inner: cfg })
    }

    #[staticmethod]
    #[pyo3(signature = (batch_size, seq_len, checkpoint_layers=false, arch=None))]
    pub fn preset_100m(
        batch_size: usize,
        seq_len: usize,
        checkpoint_layers: bool,
        arch: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target_arch = extract_target_arch_default(arch, xla_codegen::TargetArch::Sm61)?;
        Ok(Self {
            inner: Transformer4BitConfig::preset_100m(
                batch_size,
                seq_len,
                checkpoint_layers,
                target_arch,
            ),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (batch_size, seq_len, policy, arch=None))]
    pub fn preset_100m_with_policy(
        batch_size: usize,
        seq_len: usize,
        policy: PyRematPolicy,
        arch: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target_arch = extract_target_arch_default(arch, xla_codegen::TargetArch::Sm61)?;
        Ok(Self {
            inner: Transformer4BitConfig::preset_100m_with_policy(
                batch_size,
                seq_len,
                policy.inner,
                target_arch,
            ),
        })
    }

    pub fn with_streaming_optimizer(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_streaming_optimizer(enabled),
        }
    }

    pub fn with_f16_gate_up(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_f16_gate_up(enabled),
        }
    }

    pub fn with_f16_residual(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_f16_residual(enabled),
        }
    }

    pub fn with_remat_policy(&self, policy: PyRematPolicy) -> Self {
        let mut inner = self.inner;
        inner.remat_policy = Some(policy.inner);
        Self { inner }
    }

    pub fn with_lm_head_chunk_tokens(&self, chunk_tokens: usize) -> Self {
        let mut inner = self.inner;
        inner.lm_head_chunk_tokens = chunk_tokens;
        Self { inner }
    }

    pub fn with_arch(&self, arch: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut inner = self.inner;
        inner.arch = extract_target_arch_default(Some(arch), xla_codegen::TargetArch::Sm61)?;
        Ok(Self { inner })
    }

    pub fn with_optimizer_kind(&self, kind: PyOptimizerKind) -> Self {
        Self {
            inner: self.inner.with_optimizer_kind(kind.to_rust()),
        }
    }

    pub fn with_q4_embeddings(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_q4_embeddings(enabled),
        }
    }

    pub fn with_tie_embeddings(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_tie_embeddings(enabled),
        }
    }

    pub fn with_max_host_ram_bytes(&self, max_bytes: Option<usize>) -> Self {
        Self {
            inner: self.inner.with_max_host_ram_bytes(max_bytes),
        }
    }

    pub fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(map_codegen_err)
    }

    pub fn d_kv(&self) -> usize {
        self.inner.d_kv()
    }
    pub fn d_qkv(&self) -> usize {
        self.inner.d_qkv()
    }
    pub fn num_tokens(&self) -> usize {
        self.inner.num_tokens()
    }
    pub fn param_count(&self) -> (usize, usize, usize) {
        self.inner.param_count()
    }
    pub fn estimated_flops_per_step(&self) -> f64 {
        self.inner.estimated_flops_per_step()
    }

    #[getter]
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }
    #[getter]
    pub fn n_layers(&self) -> usize {
        self.inner.n_layers
    }
    #[getter]
    pub fn d_model(&self) -> usize {
        self.inner.d_model
    }
    #[getter]
    pub fn n_heads(&self) -> usize {
        self.inner.n_heads
    }
    #[getter]
    pub fn n_kv_heads(&self) -> usize {
        self.inner.n_kv_heads
    }
    #[getter]
    pub fn head_dim(&self) -> usize {
        self.inner.head_dim
    }
    #[getter]
    pub fn d_ffn(&self) -> usize {
        self.inner.d_ffn
    }
    #[getter]
    pub fn q4_group_size(&self) -> usize {
        self.inner.q4_group_size
    }
    #[getter]
    pub fn batch_size(&self) -> usize {
        self.inner.batch_size
    }
    #[getter]
    pub fn seq_len(&self) -> usize {
        self.inner.seq_len
    }
    #[getter]
    pub fn streaming_optimizer(&self) -> bool {
        self.inner.streaming_optimizer
    }
    #[getter]
    pub fn f16_gate_up(&self) -> bool {
        self.inner.f16_gate_up
    }
    #[getter]
    pub fn f16_residual(&self) -> bool {
        self.inner.f16_residual
    }
    #[getter]
    pub fn arch(&self) -> PyTargetArch {
        PyTargetArch::from_rust(self.inner.arch)
    }
    #[getter]
    pub fn optimizer_kind(&self) -> PyOptimizerKind {
        PyOptimizerKind::from_rust(self.inner.optimizer_kind)
    }
    #[getter]
    pub fn q4_embeddings(&self) -> bool {
        self.inner.q4_embeddings
    }
    #[getter]
    pub fn tie_embeddings(&self) -> bool {
        self.inner.tie_embeddings
    }
    #[getter]
    pub fn max_host_ram_bytes(&self) -> Option<usize> {
        self.inner.max_host_ram_bytes
    }
}

#[pyclass(name = "TransformerVramStats", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyTransformerVramStats {
    #[pyo3(get)]
    pub region1_weights_bytes: usize,
    #[pyo3(get)]
    pub region1_grad_bytes: usize,
    #[pyo3(get)]
    pub region1_opt_bytes: usize,
    #[pyo3(get)]
    pub region2_saved_bytes: usize,
    #[pyo3(get)]
    pub region3_transient_bytes: usize,
    #[pyo3(get)]
    pub total_vram_bytes: usize,
}

impl From<TransformerVramStats> for PyTransformerVramStats {
    fn from(s: TransformerVramStats) -> Self {
        Self {
            region1_weights_bytes: s.region1_weights_bytes,
            region1_grad_bytes: s.region1_grad_bytes,
            region1_opt_bytes: s.region1_opt_bytes,
            region2_saved_bytes: s.region2_saved_bytes,
            region3_transient_bytes: s.region3_transient_bytes,
            total_vram_bytes: s.total_vram_bytes,
        }
    }
}

#[pymethods]
impl PyTransformerVramStats {
    #[getter]
    pub fn total_vram_mib(&self) -> f64 {
        self.total_vram_bytes as f64 / (1024.0 * 1024.0)
    }

    pub fn summary(&self) -> String {
        let mib = 1024.0 * 1024.0;
        format!(
            "VRAM={:.2} MiB (weights={:.1}, grad={:.1}, opt={:.1}, saved={:.1}, tmp={:.1} MiB)",
            self.total_vram_bytes as f64 / mib,
            self.region1_weights_bytes as f64 / mib,
            self.region1_grad_bytes as f64 / mib,
            self.region1_opt_bytes as f64 / mib,
            self.region2_saved_bytes as f64 / mib,
            self.region3_transient_bytes as f64 / mib,
        )
    }

    pub fn __str__(&self) -> String {
        self.summary()
    }

    pub fn __repr__(&self) -> String {
        format!(
            "TransformerVramStats(total={:.2} MiB, r1_w={}, r1_g={}, r1_opt={}, r2_saved={}, r3_tmp={})",
            self.total_vram_bytes as f64 / (1024.0 * 1024.0),
            self.region1_weights_bytes,
            self.region1_grad_bytes,
            self.region1_opt_bytes,
            self.region2_saved_bytes,
            self.region3_transient_bytes
        )
    }
}

#[pyclass(name = "TransformerMemoryStats", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyTransformerMemoryStats {
    #[pyo3(get)]
    pub vram: PyTransformerVramStats,
    #[pyo3(get)]
    pub host_opt_bytes: usize,
    #[pyo3(get)]
    pub host_staging_bytes: usize,
    #[pyo3(get)]
    pub total_host_bytes: usize,
}

impl From<TransformerMemoryStats> for PyTransformerMemoryStats {
    fn from(s: TransformerMemoryStats) -> Self {
        Self {
            vram: PyTransformerVramStats::from(s.vram),
            host_opt_bytes: s.host_opt_bytes,
            host_staging_bytes: s.host_staging_bytes,
            total_host_bytes: s.total_host_bytes,
        }
    }
}

#[pymethods]
impl PyTransformerMemoryStats {
    #[getter]
    pub fn total_vram_mib(&self) -> f64 {
        self.vram.total_vram_bytes as f64 / (1024.0 * 1024.0)
    }

    #[getter]
    pub fn host_opt_mib(&self) -> f64 {
        self.host_opt_bytes as f64 / (1024.0 * 1024.0)
    }

    #[getter]
    pub fn host_staging_mib(&self) -> f64 {
        self.host_staging_bytes as f64 / (1024.0 * 1024.0)
    }

    #[getter]
    pub fn total_host_mib(&self) -> f64 {
        self.total_host_bytes as f64 / (1024.0 * 1024.0)
    }

    pub fn summary(&self) -> String {
        if self.total_host_bytes == 0 {
            self.vram.summary()
        } else {
            format!(
                "{} | Host={:.2} MiB (opt={:.1}, stage={:.1} MiB)",
                self.vram.summary(),
                self.total_host_mib(),
                self.host_opt_mib(),
                self.host_staging_mib(),
            )
        }
    }

    pub fn __str__(&self) -> String {
        self.summary()
    }

    pub fn __repr__(&self) -> String {
        format!(
            "TransformerMemoryStats(vram={:.2} MiB, host_opt={:.2} MiB, host_staging={:.2} MiB, total_host={:.2} MiB)",
            self.vram.total_vram_bytes as f64 / (1024.0 * 1024.0),
            self.host_opt_bytes as f64 / (1024.0 * 1024.0),
            self.host_staging_bytes as f64 / (1024.0 * 1024.0),
            self.total_host_bytes as f64 / (1024.0 * 1024.0),
        )
    }
}

#[pyfunction(name = "plan_transformer_memory")]
pub fn py_plan_transformer_memory(
    cfg: PyTransformer4BitConfig,
) -> PyResult<PyTransformerMemoryStats> {
    plan_transformer_memory(&cfg.inner)
        .map(PyTransformerMemoryStats::from)
        .map_err(map_codegen_err)
}

#[pyclass(name = "StepProfile", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyStepProfile {
    #[pyo3(get)]
    pub loss: f32,
    #[pyo3(get)]
    pub total_ms: f32,
    #[pyo3(get)]
    pub fwd_gemm_ms: f32,
    #[pyo3(get)]
    pub fwd_attn_ms: f32,
    #[pyo3(get)]
    pub lm_head_ce_ms: f32,
    #[pyo3(get)]
    pub bwd_attn_ms: f32,
    #[pyo3(get)]
    pub bwd_dx_ms: f32,
    #[pyo3(get)]
    pub bwd_dw_ms: f32,
    #[pyo3(get)]
    pub norms_swiglu_ms: f32,
    #[pyo3(get)]
    pub optimizer_ms: f32,
}

impl From<StepProfile> for PyStepProfile {
    fn from(p: StepProfile) -> Self {
        Self {
            loss: p.loss,
            total_ms: p.total_ms,
            fwd_gemm_ms: p.fwd_gemm_ms,
            fwd_attn_ms: p.fwd_attn_ms,
            lm_head_ce_ms: p.lm_head_ce_ms,
            bwd_attn_ms: p.bwd_attn_ms,
            bwd_dx_ms: p.bwd_dx_ms,
            bwd_dw_ms: p.bwd_dw_ms,
            norms_swiglu_ms: p.norms_swiglu_ms,
            optimizer_ms: p.optimizer_ms,
        }
    }
}

#[pymethods]
impl PyStepProfile {
    pub fn summary(&self) -> String {
        format!(
            "loss={:.4}, total={:.2} ms (fwd_gemm={:.1}, fwd_attn={:.1}, lm_ce={:.1}, bwd_attn={:.1}, bwd_dx={:.1}, bwd_dw={:.1}, norms_swi={:.1}, opt={:.1})",
            self.loss,
            self.total_ms,
            self.fwd_gemm_ms,
            self.fwd_attn_ms,
            self.lm_head_ce_ms,
            self.bwd_attn_ms,
            self.bwd_dx_ms,
            self.bwd_dw_ms,
            self.norms_swiglu_ms,
            self.optimizer_ms,
        )
    }

    pub fn __str__(&self) -> String {
        self.summary()
    }

    pub fn __repr__(&self) -> String {
        format!("StepProfile({})", self.summary())
    }
}

#[pyclass(name = "TransformerKernelStat", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyTransformerKernelStat {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub jit_stats: PyJitStats,
    #[pyo3(get)]
    pub occupancy: Option<PyOccupancyInfo>,
    #[pyo3(get)]
    pub threads_per_block: u32,
    #[pyo3(get)]
    pub smem_bytes: u32,
}

impl From<&TransformerKernelStat> for PyTransformerKernelStat {
    fn from(s: &TransformerKernelStat) -> Self {
        Self {
            name: s.name.to_string(),
            jit_stats: PyJitStats::from(&s.jit_stats),
            occupancy: s.occupancy.map(PyOccupancyInfo::from),
            threads_per_block: s.threads_per_block,
            smem_bytes: s.smem_bytes,
        }
    }
}

// ============================================================================
// Transformer4BitEngine
// ============================================================================

fn validate_token_array(obj: &Bound<'_, PyAny>, cfg: &Transformer4BitConfig) -> PyResult<BorrowedSlice<u32>> {
    let s = BorrowedSlice::<u32>::from_obj(obj)?;
    let sh = s.shape();
    let expected_t = cfg.num_tokens();
    let shape_ok = match sh {
        [t] => *t == expected_t,
        [b, n] => *b == cfg.batch_size && *n == cfg.seq_len,
        _ => false,
    };
    if !shape_ok {
        return Err(PyValueError::new_err(format!(
            "token/target array shape {sh:?} incompatible with (B={}, N={}) (expected ({expected_t},) or ({}, {}))",
            cfg.batch_size, cfg.seq_len, cfg.batch_size, cfg.seq_len
        )));
    }
    Ok(s)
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

fn bytes_to_f32_numpy<'py>(
    py: Python<'py>,
    bytes: &[u8],
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let arr = alloc_numpy_array(py, shape, "float32")?;
    let out = BorrowedMutBytes::from_obj(&arr)?;
    let nbytes = out.len();
    if bytes.len() != nbytes {
        return Err(PyValueError::new_err(format!(
            "byte length mismatch: expected {nbytes}, got {}",
            bytes.len()
        )));
    }
    if nbytes > 0 {
        let dst = unsafe { std::slice::from_raw_parts_mut(out.send_mut_ptr().0, nbytes) };
        dst.copy_from_slice(bytes);
    }
    drop(out);
    Ok(arr)
}

fn bytes_to_u8_numpy<'py>(py: Python<'py>, bytes: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    let arr = alloc_numpy_array(py, &[bytes.len()], "uint8")?;
    let out = BorrowedMutBytes::from_obj(&arr)?;
    if !bytes.is_empty() {
        let dst = unsafe { std::slice::from_raw_parts_mut(out.send_mut_ptr().0, bytes.len()) };
        dst.copy_from_slice(bytes);
    }
    drop(out);
    Ok(arr)
}

#[pyclass(name = "Transformer4BitEngine")]
pub struct PyTransformer4BitEngine {
    inner: Arc<Mutex<Transformer4BitEngine>>,
    cfg: Transformer4BitConfig,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyTransformer4BitEngine {
    #[new]
    pub fn new(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        cfg: PyTransformer4BitConfig,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let c = cfg.inner;
        let engine = py.detach(move || {
            Transformer4BitEngine::new(&inner_ctx, c).map_err(map_codegen_err)
        })?;
        Ok(Self {
            inner: Arc::new(Mutex::new(engine)),
            cfg: c,
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn config(&self) -> PyTransformer4BitConfig {
        PyTransformer4BitConfig { inner: self.cfg }
    }

    pub fn effective_remat_policy(&self) -> PyResult<PyRematPolicy> {
        Ok(PyRematPolicy {
            inner: self.inner.lock().map_err(map_lock_err)?.effective_remat_policy(),
        })
    }

    pub fn effective_lm_head_chunk_tokens(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .lock()
            .map_err(map_lock_err)?
            .effective_lm_head_chunk_tokens())
    }

    pub fn vram_stats(&self) -> PyResult<PyTransformerVramStats> {
        Ok(PyTransformerVramStats::from(
            self.inner.lock().map_err(map_lock_err)?.vram_stats(),
        ))
    }

    #[getter]
    pub fn memory_stats(&self) -> PyResult<PyTransformerMemoryStats> {
        Ok(PyTransformerMemoryStats::from(
            self.inner.lock().map_err(map_lock_err)?.memory_stats(),
        ))
    }

    pub fn jit_kernel_stats(&self) -> PyResult<Vec<PyTransformerKernelStat>> {
        let g = self.inner.lock().map_err(map_lock_err)?;
        Ok(g.jit_kernel_stats()
            .iter()
            .map(PyTransformerKernelStat::from)
            .collect())
    }

    pub fn has_persistent_grads(&self) -> PyResult<bool> {
        Ok(self.inner.lock().map_err(map_lock_err)?.has_persistent_grads())
    }

    pub fn weight_descriptors(&self) -> PyResult<Vec<PyTransformerTensorDesc>> {
        let g = self.inner.lock().map_err(map_lock_err)?;
        Ok(g.weight_descriptors()
            .iter()
            .map(PyTransformerTensorDesc::from)
            .collect())
    }

    pub fn weight_descriptor(&self, name: &str) -> PyResult<Option<PyTransformerTensorDesc>> {
        let g = self.inner.lock().map_err(map_lock_err)?;
        Ok(g.weight_descriptor(name).as_ref().map(PyTransformerTensorDesc::from))
    }

    /// Zero-copy GIL-released training step accepting 1D `(B*N,)` or 2D `(B, N)` contiguous `uint32` NumPy arrays.
    pub fn train_step(
        &self,
        py: Python<'_>,
        tokens: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        opt: PyAdamWParams,
    ) -> PyResult<f32> {
        let tok = validate_token_array(tokens, &self.cfg)?;
        let tgt = validate_token_array(targets, &self.cfg)?;
        let tok_ptr = tok.send_ptr();
        let tgt_ptr = tgt.send_ptr();
        let tok_len = tok.len();
        let tgt_len = tgt.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let p = opt.inner;
        py.detach(move || {
            let tok_ptr = tok_ptr;
            let tgt_ptr = tgt_ptr;
            let tok_slice = unsafe { std::slice::from_raw_parts(tok_ptr.0, tok_len) };
            let tgt_slice = unsafe { std::slice::from_raw_parts(tgt_ptr.0, tgt_len) };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.train_step(&ctx, tok_slice, tgt_slice, p)
                .map_err(map_codegen_err)
        })
    }

    pub fn train_step_profiled(
        &self,
        py: Python<'_>,
        tokens: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        opt: PyAdamWParams,
    ) -> PyResult<PyStepProfile> {
        let tok = validate_token_array(tokens, &self.cfg)?;
        let tgt = validate_token_array(targets, &self.cfg)?;
        let tok_ptr = tok.send_ptr();
        let tgt_ptr = tgt.send_ptr();
        let tok_len = tok.len();
        let tgt_len = tgt.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let p = opt.inner;
        let prof = py.detach(move || {
            let tok_ptr = tok_ptr;
            let tgt_ptr = tgt_ptr;
            let tok_slice = unsafe { std::slice::from_raw_parts(tok_ptr.0, tok_len) };
            let tgt_slice = unsafe { std::slice::from_raw_parts(tgt_ptr.0, tgt_len) };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.train_step_profiled(&ctx, tok_slice, tgt_slice, p)
                .map_err(map_codegen_err)
        })?;
        Ok(PyStepProfile::from(prof))
    }

    pub fn eval_loss(
        &self,
        py: Python<'_>,
        tokens: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
    ) -> PyResult<f32> {
        let tok = validate_token_array(tokens, &self.cfg)?;
        let tgt = validate_token_array(targets, &self.cfg)?;
        let tok_ptr = tok.send_ptr();
        let tgt_ptr = tgt.send_ptr();
        let tok_len = tok.len();
        let tgt_len = tgt.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        py.detach(move || {
            let tok_ptr = tok_ptr;
            let tgt_ptr = tgt_ptr;
            let tok_slice = unsafe { std::slice::from_raw_parts(tok_ptr.0, tok_len) };
            let tgt_slice = unsafe { std::slice::from_raw_parts(tgt_ptr.0, tgt_len) };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.eval_loss(&ctx, tok_slice, tgt_slice)
                .map_err(map_codegen_err)
        })
    }

    pub fn forward_backward(
        &self,
        py: Python<'_>,
        tokens: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
    ) -> PyResult<f32> {
        let tok = validate_token_array(tokens, &self.cfg)?;
        let tgt = validate_token_array(targets, &self.cfg)?;
        let tok_ptr = tok.send_ptr();
        let tgt_ptr = tgt.send_ptr();
        let tok_len = tok.len();
        let tgt_len = tgt.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        py.detach(move || {
            let tok_ptr = tok_ptr;
            let tgt_ptr = tgt_ptr;
            let tok_slice = unsafe { std::slice::from_raw_parts(tok_ptr.0, tok_len) };
            let tgt_slice = unsafe { std::slice::from_raw_parts(tgt_ptr.0, tgt_len) };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.forward_backward(&ctx, tok_slice, tgt_slice)
                .map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (name, stream=None))]
    pub fn download_weight_bytes<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_s = name.to_string();
        let bytes = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.download_weight_bytes(&name_s, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (name, stream=None))]
    pub fn download_weight_numpy<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let desc = self
            .weight_descriptor(name)?
            .ok_or_else(|| PyValueError::new_err(format!("unknown weight tensor {name:?}")))?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_s = name.to_string();
        let bytes = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.download_weight_bytes(&name_s, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        match desc.dtype.inner {
            DType::F32 => bytes_to_f32_numpy(py, &bytes, &desc.shape),
            DType::Q4Block { group_size } => {
                let vals = dequantize_q4_host(&bytes, desc.numel, group_size)
                    .map_err(map_codegen_err)?;
                vec_f32_to_numpy(py, vals, &desc.shape)
            }
            _ => Ok(PyBytes::new(py, &bytes).into_any()),
        }
    }

    #[pyo3(signature = (name, stream=None))]
    pub fn download_weight_dequantized<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.download_weight_numpy(py, name, stream)
    }

    #[pyo3(signature = (name, data, stream=None))]
    pub fn upload_weight_bytes(
        &self,
        py: Python<'_>,
        name: &str,
        data: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let b = BorrowedBytes::from_obj(data)?;
        let ptr = b.send_ptr();
        let len = b.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_s = name.to_string();
        py.detach(move || {
            let ptr = ptr;
            let bytes = if len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.0, len) }
            };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.upload_weight_bytes(&name_s, bytes, ctx.stream(sk))
                .map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (name, stream=None))]
    pub fn download_optimizer_state<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_s = name.to_string();
        let (m, v) = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.download_optimizer_state(&name_s, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok((PyBytes::new(py, &m), PyBytes::new(py, &v)))
    }

    #[pyo3(signature = (name, stream=None))]
    pub fn download_optimizer_state_numpy<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let desc = self
            .weight_descriptor(name)?
            .ok_or_else(|| PyValueError::new_err(format!("unknown weight tensor {name:?}")))?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_s = name.to_string();
        let (m, v) = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.download_optimizer_state(&name_s, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        match self.cfg.optimizer_kind {
            OptimizerKind::AdamWFp32 => Ok((
                bytes_to_f32_numpy(py, &m, &desc.shape)?,
                bytes_to_f32_numpy(py, &v, &desc.shape)?,
            )),
            OptimizerKind::Adafactor => {
                if !m.len().is_multiple_of(4) || !v.len().is_multiple_of(4) {
                    return Err(PyValueError::new_err(format!(
                        "Adafactor optimizer state byte lengths must be multiples of 4, got ({}, {})",
                        m.len(),
                        v.len()
                    )));
                }
                Ok((
                    bytes_to_f32_numpy(py, &m, &[m.len() / 4])?,
                    bytes_to_f32_numpy(py, &v, &[v.len() / 4])?,
                ))
            }
            OptimizerKind::AdamW8Bit
            | OptimizerKind::AdamW8BitCpuOffload
            | OptimizerKind::AdamW4Bit
            | OptimizerKind::AdamW4BitCpuOffload => {
                Ok((bytes_to_u8_numpy(py, &m)?, bytes_to_u8_numpy(py, &v)?))
            }
        }
    }

    #[pyo3(signature = (name, m_data, v_data, stream=None))]
    pub fn upload_optimizer_state(
        &self,
        py: Python<'_>,
        name: &str,
        m_data: &Bound<'_, PyAny>,
        v_data: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let mb = BorrowedBytes::from_obj(m_data)?;
        let vb = BorrowedBytes::from_obj(v_data)?;
        let mp = mb.send_ptr();
        let ml = mb.len();
        let vp = vb.send_ptr();
        let vl = vb.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_s = name.to_string();
        py.detach(move || {
            let mp = mp;
            let vp = vp;
            let m_bytes = if ml == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(mp.0, ml) }
            };
            let v_bytes = if vl == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(vp.0, vl) }
            };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.upload_optimizer_state(&name_s, m_bytes, v_bytes, ctx.stream(sk))
                .map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (stream=None))]
    pub fn zero_optimizer_states(
        &self,
        py: Python<'_>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.zero_optimizer_states(ctx.stream(sk))
                .map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (name, stream=None))]
    pub fn download_grad_bytes<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_s = name.to_string();
        let opt = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.download_grad_bytes(&name_s, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok(opt.map(|b| PyBytes::new(py, &b)))
    }

    #[pyo3(signature = (name, stream=None))]
    pub fn download_grad_numpy<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let desc = self
            .weight_descriptor(name)?
            .ok_or_else(|| PyValueError::new_err(format!("unknown weight tensor {name:?}")))?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_s = name.to_string();
        let opt = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.download_grad_bytes(&name_s, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        match opt {
            Some(bytes) => Ok(Some(bytes_to_f32_numpy(py, &bytes, &desc.shape)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (name, data, stream=None))]
    pub fn upload_grad_bytes(
        &self,
        py: Python<'_>,
        name: &str,
        data: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let b = BorrowedBytes::from_obj(data)?;
        let ptr = b.send_ptr();
        let len = b.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_s = name.to_string();
        py.detach(move || {
            let ptr = ptr;
            let bytes = if len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.0, len) }
            };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.upload_grad_bytes(&name_s, bytes, ctx.stream(sk))
                .map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (stream=None))]
    pub fn zero_grads(&self, py: Python<'_>, stream: Option<&PyGpuStream>) -> PyResult<()> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.zero_grads(ctx.stream(sk)).map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (path, meta, stream=None))]
    pub fn save_checkpoint(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        meta: PyTrainingCheckpointMeta,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyCheckpointHeader> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let hdr = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.save_checkpoint(&p, &meta.inner, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok(PyCheckpointHeader::from(&hdr))
    }

    #[pyo3(signature = (path, mode, meta, stream=None))]
    pub fn save_checkpoint_with_mode(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        mode: PyCheckpointMode,
        meta: PyTrainingCheckpointMeta,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyCheckpointHeader> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let hdr = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.save_checkpoint_with_mode(&p, mode.to_rust(), &meta.inner, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok(PyCheckpointHeader::from(&hdr))
    }

    #[pyo3(signature = (path, stream=None))]
    pub fn save_weights(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyCheckpointHeader> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let hdr = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.save_weights(&p, ctx.stream(sk)).map_err(map_codegen_err)
        })?;
        Ok(PyCheckpointHeader::from(&hdr))
    }

    #[pyo3(signature = (path, stream=None))]
    pub fn load_checkpoint(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyLoadedCheckpoint> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let loaded = py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.load_checkpoint(&p, ctx.stream(sk)).map_err(map_codegen_err)
        })?;
        Ok(PyLoadedCheckpoint::from(&loaded))
    }

    #[pyo3(signature = (path, options, stream=None))]
    pub fn load_checkpoint_with_options(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        options: PyLoadCheckpointOptions,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyLoadedCheckpoint> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let loaded = py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.load_checkpoint_with_options(&p, options.inner, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok(PyLoadedCheckpoint::from(&loaded))
    }

    #[pyo3(signature = (path, stream=None))]
    pub fn load_weights(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyLoadedCheckpoint> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let loaded = py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.load_weights(&p, ctx.stream(sk)).map_err(map_codegen_err)
        })?;
        Ok(PyLoadedCheckpoint::from(&loaded))
    }

    #[pyo3(signature = (path, opts, stream=None))]
    pub fn export_gguf(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        opts: PyGgufExportOptions,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyGgufFileInfo> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let info = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.export_gguf(&p, &opts.inner, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok(PyGgufFileInfo::from(info))
    }

    #[pyo3(signature = (path, stream=None))]
    pub fn import_gguf(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyGgufFileInfo> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let info = py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.import_gguf(&p, ctx.stream(sk)).map_err(map_codegen_err)
        })?;
        Ok(PyGgufFileInfo::from(info))
    }

    pub fn hf_config_json(&self) -> PyResult<String> {
        Ok(self.inner.lock().map_err(map_lock_err)?.hf_config_json())
    }

    #[pyo3(signature = (path, opts, stream=None))]
    pub fn export_safetensors(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        opts: PySafetensorsExportOptions,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PySafetensorsHeader> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let hdr = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.export_safetensors(&p, &opts.inner, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok(PySafetensorsHeader::from(&hdr))
    }

    #[pyo3(signature = (path, permute_rope_from_hf=true, stream=None))]
    pub fn import_safetensors(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        permute_rope_from_hf: bool,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PySafetensorsHeader> {
        let p = extract_pathbuf(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let hdr = py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.import_safetensors(&p, permute_rope_from_hf, ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok(PySafetensorsHeader::from(&hdr))
    }
}

#[pyfunction(name = "quantize_q4_host")]
pub fn py_quantize_q4_host<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    group_size: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let s = BorrowedSlice::<f32>::from_obj(values)?;
    let bytes = unsafe { quantize_q4_host(s.as_slice(), group_size) }.map_err(map_codegen_err)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction(name = "dequantize_q4_host")]
pub fn py_dequantize_q4_host<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    numel: usize,
    group_size: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let b = BorrowedBytes::from_obj(data)?;
    let vals = unsafe { dequantize_q4_host(b.as_slice(), numel, group_size) }
        .map_err(map_codegen_err)?;
    vec_f32_to_numpy(py, vals, &[numel])
}

#[pyfunction(name = "validate_q4_bytes")]
pub fn py_validate_q4_bytes(
    data: &Bound<'_, PyAny>,
    numel: usize,
    group_size: usize,
) -> PyResult<()> {
    let b = BorrowedBytes::from_obj(data)?;
    unsafe { validate_q4_bytes(b.as_slice(), numel, group_size) }.map_err(map_codegen_err)
}

#[allow(dead_code)]
fn _unused() {
    let _ = (TargetArch::Sm61, extract_target_arch);
}

pub fn register_transformer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRematPolicy>()?;
    m.add_class::<PyTransformer4BitConfig>()?;
    m.add_class::<PyTransformerVramStats>()?;
    m.add_class::<PyTransformerMemoryStats>()?;
    m.add_class::<PyStepProfile>()?;
    m.add_class::<PyTransformerKernelStat>()?;
    m.add_class::<PyTransformer4BitEngine>()?;
    m.add_function(wrap_pyfunction!(py_plan_transformer_memory, m)?)?;
    m.add_function(wrap_pyfunction!(py_quantize_q4_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequantize_q4_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_q4_bytes, m)?)?;
    Ok(())
}
