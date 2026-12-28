use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyType};

use xla_codegen::{
    dequantize_q4_host, kv_cache_bytes, plan_transformer_memory, quantize_q4_host,
    validate_q4_bytes, ApplyGradsResult, DecodeSession, DecodeStepOutput, EvalLogprobsResult,
    GenerateBatchResult, GenerateConfig, OptimizerKind, PrefillStats, RematPolicy, SampleConfig,
    StepProfile, TargetArch, Transformer4BitConfig, Transformer4BitEngine, TransformerKernelStat,
    TransformerMemoryStats, TransformerVramStats, WeightedStepResult, IGNORE_TARGET_ID,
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
        max_host_ram_bytes=None,
        no_rope_layer_interval=None,
        lm_head_vocab_tile=0,
        inference_only=false,
        skip_weight_init=false,
        qk_norm=false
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
        no_rope_layer_interval: Option<usize>,
        lm_head_vocab_tile: usize,
        inference_only: bool,
        skip_weight_init: bool,
        qk_norm: bool,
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
            no_rope_layer_interval,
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
            lm_head_vocab_tile,
            num_slots,
            arch: target_arch,
            inference_only,
            skip_weight_init,
            qk_norm,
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

    #[staticmethod]
    #[pyo3(signature = (batch_size, seq_len, arch=None))]
    pub fn preset_smollm3_3b(
        batch_size: usize,
        seq_len: usize,
        arch: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target_arch = extract_target_arch_default(arch, xla_codegen::TargetArch::Sm61)?;
        Ok(Self {
            inner: Transformer4BitConfig::preset_smollm3_3b(batch_size, seq_len, target_arch),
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

    pub fn with_no_rope_layer_interval(&self, interval: Option<usize>) -> Self {
        Self {
            inner: self.inner.with_no_rope_layer_interval(interval),
        }
    }

    pub fn with_lm_head_vocab_tile(&self, tile_rows: usize) -> Self {
        Self {
            inner: self.inner.with_lm_head_vocab_tile(tile_rows),
        }
    }

    pub fn with_inference_only(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_inference_only(enabled),
        }
    }

    pub fn with_skip_weight_init(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_skip_weight_init(enabled),
        }
    }

    pub fn with_qk_norm(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_qk_norm(enabled),
        }
    }

    pub fn is_nope_layer(&self, layer_idx: usize) -> bool {
        self.inner.is_nope_layer(layer_idx)
    }

    pub fn effective_lm_head_vocab_tile(&self) -> Option<usize> {
        self.inner.effective_lm_head_vocab_tile()
    }

    pub fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(map_codegen_err)
    }

    pub fn d_q(&self) -> usize {
        self.inner.d_q()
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
    #[getter]
    pub fn no_rope_layer_interval(&self) -> Option<usize> {
        self.inner.no_rope_layer_interval
    }
    #[getter]
    pub fn lm_head_vocab_tile(&self) -> usize {
        self.inner.lm_head_vocab_tile
    }
    #[getter]
    pub fn rope_theta(&self) -> f32 {
        self.inner.rope_theta
    }
    #[getter]
    pub fn rms_eps(&self) -> f32 {
        self.inner.rms_eps
    }
    #[getter]
    pub fn inference_only(&self) -> bool {
        self.inner.inference_only
    }
    #[getter]
    pub fn skip_weight_init(&self) -> bool {
        self.inner.skip_weight_init
    }
    #[getter]
    pub fn qk_norm(&self) -> bool {
        self.inner.qk_norm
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

#[pyclass(name = "WeightedStepResult", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyWeightedStepResult {
    #[pyo3(get)]
    pub loss: f32,
    logprobs_vec: Vec<f32>,
    entropies_vec: Vec<f32>,
    #[pyo3(get)]
    pub valid_tokens: usize,
}

impl From<WeightedStepResult> for PyWeightedStepResult {
    fn from(r: WeightedStepResult) -> Self {
        Self {
            loss: r.loss,
            logprobs_vec: r.logprobs,
            entropies_vec: r.entropies,
            valid_tokens: r.valid_tokens,
        }
    }
}

#[pymethods]
impl PyWeightedStepResult {
    #[getter]
    pub fn logprobs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        vec_f32_to_numpy(py, self.logprobs_vec.clone(), &[self.logprobs_vec.len()])
    }

    #[getter]
    pub fn entropies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        vec_f32_to_numpy(py, self.entropies_vec.clone(), &[self.entropies_vec.len()])
    }

    pub fn __repr__(&self) -> String {
        format!(
            "WeightedStepResult(loss={:.6}, valid_tokens={})",
            self.loss, self.valid_tokens
        )
    }
}

#[pyclass(name = "EvalLogprobsResult", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyEvalLogprobsResult {
    #[pyo3(get)]
    pub mean_loss: f32,
    logprobs_vec: Vec<f32>,
    entropies_vec: Vec<f32>,
    #[pyo3(get)]
    pub valid_tokens: usize,
}

impl From<EvalLogprobsResult> for PyEvalLogprobsResult {
    fn from(r: EvalLogprobsResult) -> Self {
        Self {
            mean_loss: r.mean_loss,
            logprobs_vec: r.logprobs,
            entropies_vec: r.entropies,
            valid_tokens: r.valid_tokens,
        }
    }
}

#[pymethods]
impl PyEvalLogprobsResult {
    #[getter]
    pub fn logprobs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        vec_f32_to_numpy(py, self.logprobs_vec.clone(), &[self.logprobs_vec.len()])
    }

    #[getter]
    pub fn entropies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        vec_f32_to_numpy(py, self.entropies_vec.clone(), &[self.entropies_vec.len()])
    }

    pub fn __repr__(&self) -> String {
        format!(
            "EvalLogprobsResult(mean_loss={:.6}, valid_tokens={})",
            self.mean_loss, self.valid_tokens
        )
    }
}

#[pyclass(name = "ApplyGradsResult", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyApplyGradsResult {
    #[pyo3(get)]
    pub raw_grad_norm: f64,
    #[pyo3(get)]
    pub scaled_grad_norm: f64,
    #[pyo3(get)]
    pub effective_scale: f32,
    #[pyo3(get)]
    pub clipped: bool,
    #[pyo3(get)]
    pub microbatches: usize,
}

impl From<ApplyGradsResult> for PyApplyGradsResult {
    fn from(r: ApplyGradsResult) -> Self {
        Self {
            raw_grad_norm: r.raw_grad_norm,
            scaled_grad_norm: r.scaled_grad_norm,
            effective_scale: r.effective_scale,
            clipped: r.clipped,
            microbatches: r.microbatches,
        }
    }
}

#[pymethods]
impl PyApplyGradsResult {
    pub fn __repr__(&self) -> String {
        format!(
            "ApplyGradsResult(raw_norm={:.4}, scaled_norm={:.4}, scale={:.4}, clipped={}, microbatches={})",
            self.raw_grad_norm,
            self.scaled_grad_norm,
            self.effective_scale,
            self.clipped,
            self.microbatches
        )
    }
}

#[pyclass(name = "GenerateConfig", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyGenerateConfig {
    pub inner: GenerateConfig,
}

#[pymethods]
impl PyGenerateConfig {
    #[new]
    #[pyo3(signature = (
        max_new_tokens=256,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.0,
        stop_token_ids=None,
        seed=42,
        max_kv_len=0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        stop_token_ids: Option<Vec<u32>>,
        seed: u64,
        max_kv_len: usize,
    ) -> Self {
        Self {
            inner: GenerateConfig {
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                stop_token_ids: stop_token_ids.unwrap_or_default(),
                seed,
                max_kv_len,
            },
        }
    }

    #[getter]
    pub fn max_new_tokens(&self) -> usize {
        self.inner.max_new_tokens
    }
    #[getter]
    pub fn temperature(&self) -> f32 {
        self.inner.temperature
    }
    #[getter]
    pub fn top_k(&self) -> usize {
        self.inner.top_k
    }
    #[getter]
    pub fn top_p(&self) -> f32 {
        self.inner.top_p
    }
    #[getter]
    pub fn repetition_penalty(&self) -> f32 {
        self.inner.repetition_penalty
    }
    #[getter]
    pub fn stop_token_ids(&self) -> Vec<u32> {
        self.inner.stop_token_ids.clone()
    }
    #[getter]
    pub fn seed(&self) -> u64 {
        self.inner.seed
    }
    #[getter]
    pub fn max_kv_len(&self) -> usize {
        self.inner.max_kv_len
    }
}

#[pyclass(name = "GenerateBatchResult", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyGenerateBatchResult {
    #[pyo3(get)]
    pub sequences: Vec<Vec<u32>>,
    #[pyo3(get)]
    pub token_logprobs: Vec<Vec<f32>>,
    #[pyo3(get)]
    pub stopped_by_eos: Vec<bool>,
    #[pyo3(get)]
    pub kv_cache_bytes: usize,
}

impl From<GenerateBatchResult> for PyGenerateBatchResult {
    fn from(r: GenerateBatchResult) -> Self {
        Self {
            sequences: r.sequences,
            token_logprobs: r.token_logprobs,
            stopped_by_eos: r.stopped_by_eos,
            kv_cache_bytes: r.kv_cache_bytes,
        }
    }
}

#[pymethods]
impl PyGenerateBatchResult {
    pub fn __len__(&self) -> usize {
        self.sequences.len()
    }

    pub fn __getitem__(&self, idx: isize) -> PyResult<Vec<u32>> {
        let len = self.sequences.len() as isize;
        let i = if idx < 0 { len + idx } else { idx };
        if i < 0 || i >= len {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "GenerateBatchResult index {idx} out of range (len={len})"
            )));
        }
        Ok(self.sequences[i as usize].clone())
    }

    pub fn __repr__(&self) -> String {
        format!(
            "GenerateBatchResult(batch={}, kv_cache_mib={:.2})",
            self.sequences.len(),
            self.kv_cache_bytes as f64 / (1024.0 * 1024.0)
        )
    }
}

fn validate_weight_array(
    obj: &Bound<'_, PyAny>,
    cfg: &Transformer4BitConfig,
) -> PyResult<BorrowedSlice<f32>> {
    let s = BorrowedSlice::<f32>::from_obj(obj)?;
    let sh = s.shape();
    let expected_t = cfg.num_tokens();
    let shape_ok = match sh {
        [t] => *t == expected_t,
        [b, n] => *b == cfg.batch_size && *n == cfg.seq_len,
        _ => false,
    };
    if !shape_ok {
        return Err(PyValueError::new_err(format!(
            "token_weights array shape {sh:?} incompatible with (B={}, N={}) (expected ({expected_t},) or ({}, {}))",
            cfg.batch_size, cfg.seq_len, cfg.batch_size, cfg.seq_len
        )));
    }
    Ok(s)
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

    #[getter]
    pub fn is_inference_only(&self) -> bool {
        self.cfg.inference_only
    }

    pub fn region1_weights_bytes(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .lock()
            .map_err(map_lock_err)?
            .region1_weights_bytes())
    }

    #[pyo3(signature = (stream=None))]
    pub fn export_raw_weights<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let bytes = py.detach(move || {
            let g = inner.lock().map_err(map_lock_err)?;
            g.export_raw_weights(ctx.stream(sk))
                .map_err(map_codegen_err)
        })?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (data, stream=None))]
    pub fn import_raw_weights(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let b = BorrowedBytes::from_obj(data)?;
        let ptr = b.send_ptr();
        let len = b.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let ptr = ptr;
            let bytes = if len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.0, len) }
            };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.import_raw_weights(bytes, ctx.stream(sk))
                .map_err(map_codegen_err)
        })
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

    #[pyo3(signature = (dir, permute_rope_from_hf=true, stream=None))]
    pub fn import_safetensors_dir(
        &self,
        py: Python<'_>,
        dir: &Bound<'_, PyAny>,
        permute_rope_from_hf: bool,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<usize> {
        let p = extract_pathbuf(dir)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let sk = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.import_safetensors_dir(&p, permute_rope_from_hf, ctx.stream(sk))
                .map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (max_host_bytes=None))]
    pub fn init_host_grad_accum(
        &self,
        py: Python<'_>,
        max_host_bytes: Option<usize>,
    ) -> PyResult<usize> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.init_host_grad_accum(&ctx, max_host_bytes)
                .map_err(map_codegen_err)
        })
    }

    pub fn drop_host_grad_accum(&self) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(map_lock_err)?
            .drop_host_grad_accum();
        Ok(())
    }

    pub fn has_host_grad_accum(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .lock()
            .map_err(map_lock_err)?
            .has_host_grad_accum())
    }

    pub fn host_grad_accum_bytes(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .lock()
            .map_err(map_lock_err)?
            .host_grad_accum_bytes())
    }

    pub fn accumulated_microbatches(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .lock()
            .map_err(map_lock_err)?
            .accumulated_microbatches())
    }

    pub fn zero_accumulated_grads(&self) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(map_lock_err)?
            .zero_accumulated_grads()
            .map_err(map_codegen_err)
    }

    pub fn eval_token_logprobs(
        &self,
        py: Python<'_>,
        tokens: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
    ) -> PyResult<PyEvalLogprobsResult> {
        let tok = validate_token_array(tokens, &self.cfg)?;
        let tgt = validate_token_array(targets, &self.cfg)?;
        let tok_ptr = tok.send_ptr();
        let tgt_ptr = tgt.send_ptr();
        let tok_len = tok.len();
        let tgt_len = tgt.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let res = py.detach(move || {
            let tok_ptr = tok_ptr;
            let tgt_ptr = tgt_ptr;
            let tok_slice = unsafe { std::slice::from_raw_parts(tok_ptr.0, tok_len) };
            let tgt_slice = unsafe { std::slice::from_raw_parts(tgt_ptr.0, tgt_len) };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.eval_token_logprobs(&ctx, tok_slice, tgt_slice)
                .map_err(map_codegen_err)
        })?;
        Ok(PyEvalLogprobsResult::from(res))
    }

    pub fn eval_loss_masked(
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
            g.eval_loss_masked(&ctx, tok_slice, tgt_slice)
                .map_err(map_codegen_err)
        })
    }

    pub fn train_step_weighted(
        &self,
        py: Python<'_>,
        tokens: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        token_weights: &Bound<'_, PyAny>,
        opt: PyAdamWParams,
    ) -> PyResult<PyWeightedStepResult> {
        let tok = validate_token_array(tokens, &self.cfg)?;
        let tgt = validate_token_array(targets, &self.cfg)?;
        let w = validate_weight_array(token_weights, &self.cfg)?;
        let tok_ptr = tok.send_ptr();
        let tgt_ptr = tgt.send_ptr();
        let w_ptr = w.send_ptr();
        let tok_len = tok.len();
        let tgt_len = tgt.len();
        let w_len = w.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let p = opt.inner;
        let res = py.detach(move || {
            let tok_ptr = tok_ptr;
            let tgt_ptr = tgt_ptr;
            let w_ptr = w_ptr;
            let tok_slice = unsafe { std::slice::from_raw_parts(tok_ptr.0, tok_len) };
            let tgt_slice = unsafe { std::slice::from_raw_parts(tgt_ptr.0, tgt_len) };
            let w_slice = unsafe { std::slice::from_raw_parts(w_ptr.0, w_len) };
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.train_step_weighted(&ctx, tok_slice, tgt_slice, w_slice, p)
                .map_err(map_codegen_err)
        })?;
        Ok(PyWeightedStepResult::from(res))
    }

    #[pyo3(signature = (tokens, targets, token_weights=None))]
    pub fn accumulate_microbatch(
        &self,
        py: Python<'_>,
        tokens: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        token_weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyWeightedStepResult> {
        let tok = validate_token_array(tokens, &self.cfg)?;
        let tgt = validate_token_array(targets, &self.cfg)?;
        let w_opt = match token_weights {
            Some(obj) => Some(validate_weight_array(obj, &self.cfg)?),
            None => None,
        };
        let tok_ptr = tok.send_ptr();
        let tgt_ptr = tgt.send_ptr();
        let tok_len = tok.len();
        let tgt_len = tgt.len();
        let w_send = w_opt.as_ref().map(|b| (b.send_ptr(), b.len()));
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let res = py.detach(move || {
            let tok_ptr = tok_ptr;
            let tgt_ptr = tgt_ptr;
            let tok_slice = unsafe { std::slice::from_raw_parts(tok_ptr.0, tok_len) };
            let tgt_slice = unsafe { std::slice::from_raw_parts(tgt_ptr.0, tgt_len) };
            let w_slice = w_send
                .map(|(wp, wl)| unsafe { std::slice::from_raw_parts(wp.0, wl) });
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.accumulate_microbatch(&ctx, tok_slice, tgt_slice, w_slice)
                .map_err(map_codegen_err)
        })?;
        Ok(PyWeightedStepResult::from(res))
    }

    #[pyo3(signature = (opt, grad_scale=1.0, max_grad_norm=None))]
    pub fn apply_accumulated_grads(
        &self,
        py: Python<'_>,
        opt: PyAdamWParams,
        grad_scale: f32,
        max_grad_norm: Option<f32>,
    ) -> PyResult<PyApplyGradsResult> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let p = opt.inner;
        let res = py.detach(move || {
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.apply_accumulated_grads(&ctx, p, grad_scale, max_grad_norm)
                .map_err(map_codegen_err)
        })?;
        Ok(PyApplyGradsResult::from(res))
    }

    #[pyo3(signature = (
        prompts,
        config=None,
        *,
        max_new_tokens=256,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.0,
        stop_token_ids=None,
        eos_token_ids=None,
        seed=42,
        max_kv_len=0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn generate_batch(
        &self,
        py: Python<'_>,
        prompts: Vec<Vec<u32>>,
        config: Option<PyGenerateConfig>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        stop_token_ids: Option<Vec<u32>>,
        eos_token_ids: Option<Vec<u32>>,
        seed: u64,
        max_kv_len: usize,
    ) -> PyResult<PyGenerateBatchResult> {
        let gen_cfg = match config {
            Some(c) => c.inner,
            None => GenerateConfig {
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                stop_token_ids: stop_token_ids.or(eos_token_ids).unwrap_or_default(),
                seed,
                max_kv_len,
            },
        };
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let res = py.detach(move || {
            let refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
            let mut g = inner.lock().map_err(map_lock_err)?;
            g.generate_batch(&ctx, &refs, &gen_cfg)
                .map_err(map_codegen_err)
        })?;
        Ok(PyGenerateBatchResult::from(res))
    }
}

// ============================================================================
// SampleConfig, PrefillStats, DecodeStepOutput, DecodeSession
// ============================================================================

fn default_py_sample_config() -> SampleConfig {
    SampleConfig {
        temperature: 0.8,
        top_k: 50,
        top_p: 0.95,
        min_p: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: Vec::new(),
        seed: 42,
    }
}

#[pyclass(name = "SampleConfig", from_py_object)]
#[derive(Debug, Clone)]
pub struct PySampleConfig {
    pub inner: SampleConfig,
}

#[pymethods]
impl PySampleConfig {
    #[new]
    #[pyo3(signature = (
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        min_p=0.0,
        repetition_penalty=1.0,
        stop_token_ids=None,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        temperature: f32,
        top_k: usize,
        top_p: f32,
        min_p: f32,
        repetition_penalty: f32,
        stop_token_ids: Option<Vec<u32>>,
        seed: u64,
    ) -> Self {
        Self {
            inner: SampleConfig {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                stop_token_ids: stop_token_ids.unwrap_or_default(),
                seed,
            },
        }
    }

    #[classmethod]
    pub fn greedy(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: SampleConfig::greedy(),
        }
    }

    pub fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(map_codegen_err)
    }

    #[getter]
    pub fn temperature(&self) -> f32 {
        self.inner.temperature
    }
    #[getter]
    pub fn top_k(&self) -> usize {
        self.inner.top_k
    }
    #[getter]
    pub fn top_p(&self) -> f32 {
        self.inner.top_p
    }
    #[getter]
    pub fn min_p(&self) -> f32 {
        self.inner.min_p
    }
    #[getter]
    pub fn repetition_penalty(&self) -> f32 {
        self.inner.repetition_penalty
    }
    #[getter]
    pub fn stop_token_ids(&self) -> Vec<u32> {
        self.inner.stop_token_ids.clone()
    }
    #[getter]
    pub fn seed(&self) -> u64 {
        self.inner.seed
    }

    pub fn __repr__(&self) -> String {
        format!(
            "SampleConfig(temperature={}, top_k={}, top_p={}, min_p={}, repetition_penalty={}, stop_token_ids={:?}, seed={})",
            self.inner.temperature,
            self.inner.top_k,
            self.inner.top_p,
            self.inner.min_p,
            self.inner.repetition_penalty,
            self.inner.stop_token_ids,
            self.inner.seed,
        )
    }
}

#[pyclass(name = "PrefillStats", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyPrefillStats {
    #[pyo3(get)]
    pub prompt_tokens: usize,
    #[pyo3(get)]
    pub reused_tokens: usize,
    #[pyo3(get)]
    pub prefilled_tokens: usize,
    #[pyo3(get)]
    pub kv_len: usize,
    #[pyo3(get)]
    pub prefill_ms: f64,
}

impl From<PrefillStats> for PyPrefillStats {
    fn from(s: PrefillStats) -> Self {
        Self {
            prompt_tokens: s.prompt_tokens,
            reused_tokens: s.reused_tokens,
            prefilled_tokens: s.prefilled_tokens,
            kv_len: s.kv_len,
            prefill_ms: s.prefill_ms,
        }
    }
}

#[pymethods]
impl PyPrefillStats {
    pub fn __repr__(&self) -> String {
        format!(
            "PrefillStats(prompt_tokens={}, reused_tokens={}, prefilled_tokens={}, kv_len={}, prefill_ms={:.3})",
            self.prompt_tokens,
            self.reused_tokens,
            self.prefilled_tokens,
            self.kv_len,
            self.prefill_ms,
        )
    }
}

#[pyclass(name = "DecodeStepOutput", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyDecodeStepOutput {
    #[pyo3(get)]
    pub token_id: u32,
    #[pyo3(get)]
    pub logprob: f32,
    #[pyo3(get)]
    pub entropy: f32,
    #[pyo3(get)]
    pub is_stop: bool,
    #[pyo3(get)]
    pub kv_len: usize,
}

impl From<DecodeStepOutput> for PyDecodeStepOutput {
    fn from(o: DecodeStepOutput) -> Self {
        Self {
            token_id: o.token_id,
            logprob: o.logprob,
            entropy: o.entropy,
            is_stop: o.is_stop,
            kv_len: o.kv_len,
        }
    }
}

#[pymethods]
impl PyDecodeStepOutput {
    pub fn __repr__(&self) -> String {
        format!(
            "DecodeStepOutput(token_id={}, logprob={:.4}, entropy={:.4}, is_stop={}, kv_len={})",
            self.token_id, self.logprob, self.entropy, self.is_stop, self.kv_len,
        )
    }
}

#[pyclass(name = "DecodeSession")]
pub struct PyDecodeSession {
    inner: Arc<Mutex<DecodeSession>>,
    // MUST remain last for CUDA drop order safety.
    _ctx: Arc<DeviceContext>,
}

#[pymethods]
impl PyDecodeSession {
    #[new]
    pub fn new(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        engine: &PyTransformer4BitEngine,
        max_kv_len: usize,
    ) -> PyResult<Self> {
        let inner_ctx = Arc::clone(&ctx.inner);
        let eng_inner = Arc::clone(&engine.inner);
        let session = py.detach(move || {
            let eng = eng_inner.lock().map_err(map_lock_err)?;
            DecodeSession::new(&inner_ctx, &eng, max_kv_len).map_err(map_codegen_err)
        })?;
        Ok(Self {
            inner: Arc::new(Mutex::new(session)),
            _ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn max_kv_len(&self) -> PyResult<usize> {
        Ok(self.inner.lock().map_err(map_lock_err)?.max_kv_len())
    }

    #[getter]
    pub fn kv_len(&self) -> PyResult<usize> {
        Ok(self.inner.lock().map_err(map_lock_err)?.kv_len())
    }

    #[getter]
    pub fn kv_cache_bytes(&self) -> PyResult<usize> {
        Ok(self.inner.lock().map_err(map_lock_err)?.kv_cache_bytes())
    }

    #[getter]
    pub fn pinned_prefix_len(&self) -> PyResult<usize> {
        Ok(self.inner.lock().map_err(map_lock_err)?.pinned_prefix_len())
    }

    #[getter]
    pub fn cached_tokens(&self) -> PyResult<Vec<u32>> {
        Ok(self
            .inner
            .lock()
            .map_err(map_lock_err)?
            .cached_tokens()
            .to_vec())
    }

    #[getter]
    pub fn has_last_logits(&self) -> PyResult<bool> {
        Ok(self.inner.lock().map_err(map_lock_err)?.has_last_logits())
    }

    pub fn set_pinned_prefix_len(&self, length: usize) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(map_lock_err)?
            .set_pinned_prefix_len(length);
        Ok(())
    }

    pub fn reset(&self) -> PyResult<()> {
        self.inner.lock().map_err(map_lock_err)?.reset();
        Ok(())
    }

    pub fn reset_seed(&self, seed: u64) -> PyResult<()> {
        self.inner.lock().map_err(map_lock_err)?.reset_seed(seed);
        Ok(())
    }

    pub fn truncate(&self, new_len: usize) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(map_lock_err)?
            .truncate(new_len)
            .map_err(map_codegen_err)
    }

    #[pyo3(signature = (engine, ctx, prompt_tokens, chunk_size=None))]
    pub fn prefill(
        &self,
        py: Python<'_>,
        engine: &PyTransformer4BitEngine,
        ctx: &PyDeviceContext,
        prompt_tokens: Vec<u32>,
        chunk_size: Option<usize>,
    ) -> PyResult<PyPrefillStats> {
        let sess = Arc::clone(&self.inner);
        let eng = Arc::clone(&engine.inner);
        let inner_ctx = Arc::clone(&ctx.inner);
        let stats = py.detach(move || {
            let mut s = sess.lock().map_err(map_lock_err)?;
            let mut e = eng.lock().map_err(map_lock_err)?;
            s.prefill(&mut e, &inner_ctx, &prompt_tokens, chunk_size)
                .map_err(map_codegen_err)
        })?;
        Ok(PyPrefillStats::from(stats))
    }

    #[pyo3(signature = (engine, ctx, new_tokens, chunk_size=None))]
    pub fn compact_suffix(
        &self,
        py: Python<'_>,
        engine: &PyTransformer4BitEngine,
        ctx: &PyDeviceContext,
        new_tokens: Vec<u32>,
        chunk_size: Option<usize>,
    ) -> PyResult<PyPrefillStats> {
        let sess = Arc::clone(&self.inner);
        let eng = Arc::clone(&engine.inner);
        let inner_ctx = Arc::clone(&ctx.inner);
        let stats = py.detach(move || {
            let mut s = sess.lock().map_err(map_lock_err)?;
            let mut e = eng.lock().map_err(map_lock_err)?;
            s.compact_suffix(&mut e, &inner_ctx, &new_tokens, chunk_size)
                .map_err(map_codegen_err)
        })?;
        Ok(PyPrefillStats::from(stats))
    }

    #[pyo3(signature = (engine, ctx, sample_cfg=None))]
    pub fn step(
        &self,
        py: Python<'_>,
        engine: &PyTransformer4BitEngine,
        ctx: &PyDeviceContext,
        sample_cfg: Option<PySampleConfig>,
    ) -> PyResult<PyDecodeStepOutput> {
        let cfg = sample_cfg
            .map(|c| c.inner)
            .unwrap_or_else(default_py_sample_config);
        let sess = Arc::clone(&self.inner);
        let eng = Arc::clone(&engine.inner);
        let inner_ctx = Arc::clone(&ctx.inner);
        let out = py.detach(move || {
            let mut s = sess.lock().map_err(map_lock_err)?;
            let mut e = eng.lock().map_err(map_lock_err)?;
            s.step(&mut e, &inner_ctx, &cfg).map_err(map_codegen_err)
        })?;
        Ok(PyDecodeStepOutput::from(out))
    }

    #[pyo3(signature = (
        engine,
        ctx,
        prompt_tokens,
        sample_cfg=None,
        max_new_tokens=256,
        chunk_size=None,
        on_token=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream(
        &self,
        py: Python<'_>,
        engine: &PyTransformer4BitEngine,
        ctx: &PyDeviceContext,
        prompt_tokens: Vec<u32>,
        sample_cfg: Option<PySampleConfig>,
        max_new_tokens: usize,
        chunk_size: Option<usize>,
        on_token: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyPrefillStats, Vec<PyDecodeStepOutput>)> {
        if let Some(cb) = on_token {
            if !cb.is_callable() {
                return Err(PyTypeError::new_err("on_token must be callable"));
            }
        }
        let cfg = sample_cfg
            .map(|c| c.inner)
            .unwrap_or_else(default_py_sample_config);
        cfg.validate().map_err(map_codegen_err)?;

        let sess = Arc::clone(&self.inner);
        let eng = Arc::clone(&engine.inner);
        let inner_ctx = Arc::clone(&ctx.inner);

        let pf = py.detach(|| {
            let mut s = sess.lock().map_err(map_lock_err)?;
            let mut e = eng.lock().map_err(map_lock_err)?;
            s.prefill(&mut e, &inner_ctx, &prompt_tokens, chunk_size)
                .map_err(map_codegen_err)
        })?;

        let mut outputs = Vec::with_capacity(max_new_tokens.min(1024));
        for _ in 0..max_new_tokens {
            let out = py.detach(|| {
                let mut s = sess.lock().map_err(map_lock_err)?;
                let mut e = eng.lock().map_err(map_lock_err)?;
                s.step(&mut e, &inner_ctx, &cfg).map_err(map_codegen_err)
            })?;
            let py_out = PyDecodeStepOutput::from(out);
            outputs.push(py_out);

            if let Some(cb) = on_token {
                let ret = cb.call1((py_out,))?;
                if ret.is_instance_of::<PyBool>() && !ret.extract::<bool>()? {
                    break;
                }
            }
            if py_out.is_stop {
                break;
            }
        }

        Ok((PyPrefillStats::from(pf), outputs))
    }

    pub fn __repr__(&self) -> PyResult<String> {
        let g = self.inner.lock().map_err(map_lock_err)?;
        Ok(format!(
            "DecodeSession(kv_len={}/{}, pinned={}, kv_cache_mib={:.2})",
            g.kv_len(),
            g.max_kv_len(),
            g.pinned_prefix_len(),
            g.kv_cache_bytes() as f64 / (1024.0 * 1024.0),
        ))
    }
}

#[pyfunction(name = "kv_cache_bytes")]
pub fn py_kv_cache_bytes(
    n_layers: usize,
    batch: usize,
    max_seq: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> usize {
    kv_cache_bytes(n_layers, batch, max_seq, n_kv_heads, head_dim)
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
    m.add("IGNORE_TARGET_ID", IGNORE_TARGET_ID)?;
    m.add_class::<PyRematPolicy>()?;
    m.add_class::<PyTransformer4BitConfig>()?;
    m.add_class::<PyTransformerVramStats>()?;
    m.add_class::<PyTransformerMemoryStats>()?;
    m.add_class::<PyStepProfile>()?;
    m.add_class::<PyTransformerKernelStat>()?;
    m.add_class::<PyWeightedStepResult>()?;
    m.add_class::<PyEvalLogprobsResult>()?;
    m.add_class::<PyApplyGradsResult>()?;
    m.add_class::<PyGenerateConfig>()?;
    m.add_class::<PyGenerateBatchResult>()?;
    m.add_class::<PyTransformer4BitEngine>()?;
    m.add_class::<PySampleConfig>()?;
    m.add_class::<PyPrefillStats>()?;
    m.add_class::<PyDecodeStepOutput>()?;
    m.add_class::<PyDecodeSession>()?;
    m.add_function(wrap_pyfunction!(py_plan_transformer_memory, m)?)?;
    m.add_function(wrap_pyfunction!(py_kv_cache_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_quantize_q4_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequantize_q4_host, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_q4_bytes, m)?)?;
    Ok(())
}
