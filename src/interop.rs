use std::collections::BTreeMap;
use std::path::PathBuf;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use xla_codegen::{
    dequantize_gguf_q4_0_to_f32, permute_rope_hf_to_interleaved, permute_rope_interleaved_to_hf,
    q4_expected_bytes, quantize_f32_to_gguf_q4_0, read_checkpoint_header, read_gguf_info,
    read_safetensors_header, repack_gguf_q4_0_to_q4, repack_q4_to_gguf_q4_0,
    verify_checkpoint_file, CheckpointArchConfig, CheckpointHeader, CheckpointMode,
    CheckpointTensorEntry, GgufExportDType, GgufExportOptions, GgufFileInfo, GgufMetadataValue,
    GgufTensorInfo, GgufTokenizerMeta, LoadCheckpointOptions, LoadedCheckpoint, SafetensorsDType,
    SafetensorsExportOptions, SafetensorsHeader, SafetensorsTensorInfo, TrainingCheckpointMeta,
    TransformerTensorDesc, TransformerTensorRole,
};

use crate::buffers::{alloc_numpy_array, BorrowedBytes, BorrowedMutBytes, BorrowedSlice};
use crate::error::map_codegen_err;
use crate::ir::PyDType;
use crate::kernels::{PyAdamWParams, PyOptimizerKind};

pub fn extract_pathbuf(obj: &Bound<'_, PyAny>) -> PyResult<PathBuf> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok(PathBuf::from(s));
    }
    let os = obj.py().import("os")?;
    let s: String = os.call_method1("fspath", (obj,))?.extract()?;
    Ok(PathBuf::from(s))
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

// ============================================================================
// Native Checkpoints
// ============================================================================

#[pyclass(name = "TransformerTensorRole", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyTransformerTensorRole {
    Weight = 0,
    Grad = 1,
    AdamM = 2,
    AdamV = 3,
    Quant8M = 4,
    Quant8V = 5,
    Quant4M = 6,
    Quant4V = 7,
    AdafactorVr = 8,
    AdafactorVc = 9,
    AdafactorV = 10,
}

impl From<TransformerTensorRole> for PyTransformerTensorRole {
    fn from(r: TransformerTensorRole) -> Self {
        match r {
            TransformerTensorRole::Weight => PyTransformerTensorRole::Weight,
            TransformerTensorRole::Grad => PyTransformerTensorRole::Grad,
            TransformerTensorRole::AdamM => PyTransformerTensorRole::AdamM,
            TransformerTensorRole::AdamV => PyTransformerTensorRole::AdamV,
            TransformerTensorRole::Quant8M => PyTransformerTensorRole::Quant8M,
            TransformerTensorRole::Quant8V => PyTransformerTensorRole::Quant8V,
            TransformerTensorRole::Quant4M => PyTransformerTensorRole::Quant4M,
            TransformerTensorRole::Quant4V => PyTransformerTensorRole::Quant4V,
            TransformerTensorRole::AdafactorVr => PyTransformerTensorRole::AdafactorVr,
            TransformerTensorRole::AdafactorVc => PyTransformerTensorRole::AdafactorVc,
            TransformerTensorRole::AdafactorV => PyTransformerTensorRole::AdafactorV,
        }
    }
}

#[pymethods]
impl PyTransformerTensorRole {
    #[getter]
    pub fn name(&self) -> &'static str {
        match self {
            PyTransformerTensorRole::Weight => "Weight",
            PyTransformerTensorRole::Grad => "Grad",
            PyTransformerTensorRole::AdamM => "AdamM",
            PyTransformerTensorRole::AdamV => "AdamV",
            PyTransformerTensorRole::Quant8M => "Quant8M",
            PyTransformerTensorRole::Quant8V => "Quant8V",
            PyTransformerTensorRole::Quant4M => "Quant4M",
            PyTransformerTensorRole::Quant4V => "Quant4V",
            PyTransformerTensorRole::AdafactorVr => "AdafactorVr",
            PyTransformerTensorRole::AdafactorVc => "AdafactorVc",
            PyTransformerTensorRole::AdafactorV => "AdafactorV",
        }
    }
}

#[pyclass(name = "TransformerTensorDesc", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyTransformerTensorDesc {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub role: PyTransformerTensorRole,
    #[pyo3(get)]
    pub shape: Vec<usize>,
    #[pyo3(get)]
    pub dtype: PyDType,
    #[pyo3(get)]
    pub numel: usize,
    #[pyo3(get)]
    pub byte_size: usize,
}

impl From<&TransformerTensorDesc> for PyTransformerTensorDesc {
    fn from(d: &TransformerTensorDesc) -> Self {
        Self {
            name: d.name.clone(),
            role: PyTransformerTensorRole::from(d.role),
            shape: d.shape.clone(),
            dtype: PyDType::from_rust(d.dtype),
            numel: d.numel,
            byte_size: d.byte_size,
        }
    }
}

#[pyclass(name = "CheckpointMode", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyCheckpointMode {
    FullTraining = 0,
    WeightsOnly = 1,
}

impl PyCheckpointMode {
    pub fn to_rust(self) -> CheckpointMode {
        match self {
            PyCheckpointMode::FullTraining => CheckpointMode::FullTraining,
            PyCheckpointMode::WeightsOnly => CheckpointMode::WeightsOnly,
        }
    }

    pub fn from_rust(m: CheckpointMode) -> Self {
        match m {
            CheckpointMode::FullTraining => PyCheckpointMode::FullTraining,
            CheckpointMode::WeightsOnly => PyCheckpointMode::WeightsOnly,
        }
    }
}

#[pymethods]
impl PyCheckpointMode {
    #[getter]
    pub fn name(&self) -> &'static str {
        match self {
            PyCheckpointMode::FullTraining => "FullTraining",
            PyCheckpointMode::WeightsOnly => "WeightsOnly",
        }
    }
}

#[pyclass(name = "CheckpointArchConfig", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyCheckpointArchConfig {
    #[pyo3(get)]
    pub vocab_size: usize,
    #[pyo3(get)]
    pub n_layers: usize,
    #[pyo3(get)]
    pub d_model: usize,
    #[pyo3(get)]
    pub n_heads: usize,
    #[pyo3(get)]
    pub n_kv_heads: usize,
    #[pyo3(get)]
    pub head_dim: usize,
    #[pyo3(get)]
    pub d_ffn: usize,
    #[pyo3(get)]
    pub q4_group_size: usize,
    #[pyo3(get)]
    pub rope_theta: f32,
    #[pyo3(get)]
    pub rms_eps: f32,
    #[pyo3(get)]
    pub q4_embeddings: bool,
    #[pyo3(get)]
    pub tie_embeddings: bool,
    #[pyo3(get)]
    pub optimizer_kind: PyOptimizerKind,
    #[pyo3(get)]
    pub no_rope_layer_interval: Option<usize>,
}

impl From<&CheckpointArchConfig> for PyCheckpointArchConfig {
    fn from(a: &CheckpointArchConfig) -> Self {
        Self {
            vocab_size: a.vocab_size,
            n_layers: a.n_layers,
            d_model: a.d_model,
            n_heads: a.n_heads,
            n_kv_heads: a.n_kv_heads,
            head_dim: a.head_dim,
            d_ffn: a.d_ffn,
            q4_group_size: a.q4_group_size,
            rope_theta: a.rope_theta,
            rms_eps: a.rms_eps,
            q4_embeddings: a.q4_embeddings,
            tie_embeddings: a.tie_embeddings,
            optimizer_kind: PyOptimizerKind::from_rust(a.optimizer_kind),
            no_rope_layer_interval: a.no_rope_layer_interval,
        }
    }
}

#[pyclass(name = "TrainingCheckpointMeta", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyTrainingCheckpointMeta {
    pub inner: TrainingCheckpointMeta,
}

#[pymethods]
impl PyTrainingCheckpointMeta {
    #[new]
    #[pyo3(signature = (
        step=0,
        rng_seed=0,
        last_loss=None,
        adamw=None,
        include_optimizer_state=true,
        include_grads=false
    ))]
    pub fn new(
        step: u32,
        rng_seed: u32,
        last_loss: Option<f32>,
        adamw: Option<PyAdamWParams>,
        include_optimizer_state: bool,
        include_grads: bool,
    ) -> Self {
        Self {
            inner: TrainingCheckpointMeta {
                step,
                rng_seed,
                last_loss,
                adamw: adamw.map(|a| a.inner),
                include_optimizer_state,
                include_grads,
            },
        }
    }

    #[staticmethod]
    pub fn weights_only() -> Self {
        Self {
            inner: TrainingCheckpointMeta::weights_only(),
        }
    }

    pub fn with_last_loss(&self, loss: f32) -> Self {
        Self {
            inner: self.inner.with_last_loss(loss),
        }
    }

    pub fn with_adamw(&self, params: PyAdamWParams) -> Self {
        Self {
            inner: self.inner.with_adamw(params.inner),
        }
    }

    pub fn with_include_grads(&self, include: bool) -> Self {
        Self {
            inner: self.inner.with_include_grads(include),
        }
    }

    #[getter]
    pub fn step(&self) -> u32 {
        self.inner.step
    }
    #[getter]
    pub fn rng_seed(&self) -> u32 {
        self.inner.rng_seed
    }
    #[getter]
    pub fn last_loss(&self) -> Option<f32> {
        self.inner.last_loss
    }
    #[getter]
    pub fn adamw(&self) -> Option<PyAdamWParams> {
        self.inner.adamw.map(|inner| PyAdamWParams { inner })
    }
    #[getter]
    pub fn include_optimizer_state(&self) -> bool {
        self.inner.include_optimizer_state
    }
    #[getter]
    pub fn include_grads(&self) -> bool {
        self.inner.include_grads
    }
}

#[pyclass(name = "CheckpointTensorEntry", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyCheckpointTensorEntry {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub role: PyTransformerTensorRole,
    #[pyo3(get)]
    pub dtype: PyDType,
    #[pyo3(get)]
    pub shape: Vec<usize>,
    #[pyo3(get)]
    pub byte_offset: u64,
    #[pyo3(get)]
    pub byte_len: u64,
    #[pyo3(get)]
    pub crc32: u32,
}

impl From<&CheckpointTensorEntry> for PyCheckpointTensorEntry {
    fn from(e: &CheckpointTensorEntry) -> Self {
        Self {
            name: e.name.clone(),
            role: PyTransformerTensorRole::from(e.role),
            dtype: PyDType::from_rust(e.dtype),
            shape: e.shape.clone(),
            byte_offset: e.byte_offset,
            byte_len: e.byte_len,
            crc32: e.crc32,
        }
    }
}

#[pyclass(name = "CheckpointHeader", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyCheckpointHeader {
    #[pyo3(get)]
    pub version: u32,
    #[pyo3(get)]
    pub flags: u32,
    #[pyo3(get)]
    pub arch: PyCheckpointArchConfig,
    #[pyo3(get)]
    pub meta: PyTrainingCheckpointMeta,
    #[pyo3(get)]
    pub tensors: Vec<PyCheckpointTensorEntry>,
    #[pyo3(get)]
    pub mode: PyCheckpointMode,
}

impl From<&CheckpointHeader> for PyCheckpointHeader {
    fn from(h: &CheckpointHeader) -> Self {
        Self {
            version: h.version,
            flags: h.flags,
            arch: PyCheckpointArchConfig::from(&h.arch),
            meta: PyTrainingCheckpointMeta { inner: h.meta },
            tensors: h.tensors.iter().map(PyCheckpointTensorEntry::from).collect(),
            mode: PyCheckpointMode::from_rust(h.mode()),
        }
    }
}

#[pyclass(name = "LoadCheckpointOptions", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyLoadCheckpointOptions {
    pub inner: LoadCheckpointOptions,
}

#[pymethods]
impl PyLoadCheckpointOptions {
    #[new]
    #[pyo3(signature = (
        load_optimizer_state=true,
        load_grads=true,
        zero_optimizer_if_missing=true,
        zero_grads_if_missing=true
    ))]
    pub fn new(
        load_optimizer_state: bool,
        load_grads: bool,
        zero_optimizer_if_missing: bool,
        zero_grads_if_missing: bool,
    ) -> Self {
        Self {
            inner: LoadCheckpointOptions {
                load_optimizer_state,
                load_grads,
                zero_optimizer_if_missing,
                zero_grads_if_missing,
            },
        }
    }

    #[staticmethod]
    pub fn weights_only() -> Self {
        Self {
            inner: LoadCheckpointOptions::weights_only(),
        }
    }
}

#[pyclass(name = "LoadedCheckpoint", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyLoadedCheckpoint {
    #[pyo3(get)]
    pub header: PyCheckpointHeader,
    #[pyo3(get)]
    pub mode: PyCheckpointMode,
    #[pyo3(get)]
    pub loaded_optimizer_state: bool,
    #[pyo3(get)]
    pub loaded_grads: bool,
}

impl From<&LoadedCheckpoint> for PyLoadedCheckpoint {
    fn from(l: &LoadedCheckpoint) -> Self {
        Self {
            header: PyCheckpointHeader::from(&l.header),
            mode: PyCheckpointMode::from_rust(l.mode),
            loaded_optimizer_state: l.loaded_optimizer_state,
            loaded_grads: l.loaded_grads,
        }
    }
}

#[pyfunction(name = "read_checkpoint_header")]
pub fn py_read_checkpoint_header(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<PyCheckpointHeader> {
    let p = extract_pathbuf(path)?;
    let hdr = py.detach(move || read_checkpoint_header(&p).map_err(map_codegen_err))?;
    Ok(PyCheckpointHeader::from(&hdr))
}

#[pyfunction(name = "verify_checkpoint_file")]
pub fn py_verify_checkpoint_file(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<PyCheckpointHeader> {
    let p = extract_pathbuf(path)?;
    let hdr = py.detach(move || verify_checkpoint_file(&p).map_err(map_codegen_err))?;
    Ok(PyCheckpointHeader::from(&hdr))
}

#[pyfunction(name = "q4_expected_bytes")]
pub fn py_q4_expected_bytes(numel: usize, group_size: usize) -> PyResult<usize> {
    q4_expected_bytes(numel, group_size).map_err(map_codegen_err)
}

// ============================================================================
// GGUF v3 (Ollama / llama.cpp)
// ============================================================================

#[pyclass(name = "GgufExportDType", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyGgufExportDType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
}

impl PyGgufExportDType {
    pub fn to_rust(self) -> GgufExportDType {
        match self {
            PyGgufExportDType::F32 => GgufExportDType::F32,
            PyGgufExportDType::F16 => GgufExportDType::F16,
            PyGgufExportDType::Q4_0 => GgufExportDType::Q4_0,
        }
    }
}

#[pymethods]
impl PyGgufExportDType {
    #[getter]
    pub fn name(&self) -> &'static str {
        match self {
            PyGgufExportDType::F32 => "F32",
            PyGgufExportDType::F16 => "F16",
            PyGgufExportDType::Q4_0 => "Q4_0",
        }
    }
}

fn gguf_meta_to_py<'py>(py: Python<'py>, v: &GgufMetadataValue) -> PyResult<Bound<'py, PyAny>> {
    match v {
        GgufMetadataValue::UInt8(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::Int8(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::UInt16(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::Int16(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::UInt32(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::Int32(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::UInt64(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::Int64(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::Float32(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::Float64(x) => Ok(x.into_pyobject(py)?.into_any()),
        GgufMetadataValue::Bool(x) => Ok((*x).into_pyobject(py)?.to_owned().into_any()),
        GgufMetadataValue::String(s) => Ok(s.into_pyobject(py)?.into_any()),
        GgufMetadataValue::Array { values, .. } => {
            let list = PyList::empty(py);
            for item in values {
                list.append(gguf_meta_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
    }
}

#[pyclass(name = "GgufTokenizerMeta", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyGgufTokenizerMeta {
    pub inner: GgufTokenizerMeta,
}

#[pymethods]
impl PyGgufTokenizerMeta {
    #[new]
    #[pyo3(signature = (
        model,
        tokens,
        scores=None,
        token_types=None,
        merges=None,
        bos_token_id=None,
        eos_token_id=None,
        unk_token_id=None,
        pad_token_id=None,
        chat_template=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: String,
        tokens: Vec<String>,
        scores: Option<Vec<f32>>,
        token_types: Option<Vec<i32>>,
        merges: Option<Vec<String>>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        unk_token_id: Option<u32>,
        pad_token_id: Option<u32>,
        chat_template: Option<String>,
    ) -> Self {
        Self {
            inner: GgufTokenizerMeta {
                model,
                tokens,
                scores,
                token_types,
                merges,
                bos_token_id,
                eos_token_id,
                unk_token_id,
                pad_token_id,
                chat_template,
                extra_kv: Vec::new(),
            },
        }
    }

    #[staticmethod]
    pub fn synthetic_for_vocab(vocab_size: usize) -> Self {
        Self {
            inner: GgufTokenizerMeta::synthetic_for_vocab(vocab_size),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (
        tokens,
        merges,
        token_types=None,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        pre=None,
        chat_template=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn from_bpe(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Option<Vec<i32>>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        pad_token_id: Option<u32>,
        pre: Option<String>,
        chat_template: Option<String>,
    ) -> Self {
        Self {
            inner: GgufTokenizerMeta::from_bpe(
                tokens,
                merges,
                token_types,
                bos_token_id,
                eos_token_id,
                pad_token_id,
                pre,
                chat_template,
            ),
        }
    }

    #[staticmethod]
    pub fn from_gguf(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<Self> {
        let p = extract_pathbuf(path)?;
        let inner = py.detach(move || GgufTokenizerMeta::from_gguf(&p).map_err(map_codegen_err))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    pub fn from_file_info(info: &PyGgufFileInfo) -> PyResult<Self> {
        GgufTokenizerMeta::from_file_info(&info.inner)
            .map(|inner| Self { inner })
            .map_err(map_codegen_err)
    }

    #[getter]
    pub fn model(&self) -> &str {
        &self.inner.model
    }
    #[getter]
    pub fn tokens(&self) -> Vec<String> {
        self.inner.tokens.clone()
    }
    #[getter]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id
    }
    #[getter]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id
    }
    #[getter]
    pub fn chat_template(&self) -> Option<String> {
        self.inner.chat_template.clone()
    }
}

#[pyclass(name = "GgufExportOptions", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyGgufExportOptions {
    pub inner: GgufExportOptions,
}

#[pymethods]
impl PyGgufExportOptions {
    #[new]
    #[pyo3(signature = (
        weight_dtype=PyGgufExportDType::Q4_0,
        embd_dtype=None,
        output_dtype=None,
        model_name=None,
        context_length=None,
        tokenizer=None,
        alignment=32
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        weight_dtype: PyGgufExportDType,
        embd_dtype: Option<PyGgufExportDType>,
        output_dtype: Option<PyGgufExportDType>,
        model_name: Option<String>,
        context_length: Option<u32>,
        tokenizer: Option<PyGgufTokenizerMeta>,
        alignment: u32,
    ) -> Self {
        let mut opts = GgufExportOptions::new(weight_dtype.to_rust()).with_alignment(alignment);
        if let Some(dt) = embd_dtype {
            opts = opts.with_embd_dtype(dt.to_rust());
        }
        if let Some(dt) = output_dtype {
            opts = opts.with_output_dtype(dt.to_rust());
        }
        if let Some(name) = model_name {
            opts = opts.with_model_name(name);
        }
        if let Some(ctx_len) = context_length {
            opts = opts.with_context_length(ctx_len);
        }
        if let Some(tok) = tokenizer {
            opts = opts.with_tokenizer(tok.inner);
        }
        Self { inner: opts }
    }

    pub fn with_model_name(&self, name: &str) -> Self {
        Self {
            inner: self.inner.clone().with_model_name(name),
        }
    }

    pub fn with_context_length(&self, ctx_len: u32) -> Self {
        Self {
            inner: self.inner.clone().with_context_length(ctx_len),
        }
    }

    pub fn with_tokenizer(&self, tokenizer: PyGgufTokenizerMeta) -> Self {
        Self {
            inner: self.inner.clone().with_tokenizer(tokenizer.inner),
        }
    }
}

#[pyclass(name = "GgufTensorInfo", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyGgufTensorInfo {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub dimensions: Vec<u64>,
    #[pyo3(get)]
    pub ggml_type: u32,
    #[pyo3(get)]
    pub offset: u64,
    #[pyo3(get)]
    pub byte_size: Option<u64>,
}

impl From<&GgufTensorInfo> for PyGgufTensorInfo {
    fn from(t: &GgufTensorInfo) -> Self {
        Self {
            name: t.name.clone(),
            dimensions: t.dimensions.clone(),
            ggml_type: t.ggml_type,
            offset: t.offset,
            byte_size: t.byte_size,
        }
    }
}

#[pyclass(name = "GgufFileInfo", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyGgufFileInfo {
    pub inner: GgufFileInfo,
}

impl From<GgufFileInfo> for PyGgufFileInfo {
    fn from(inner: GgufFileInfo) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyGgufFileInfo {
    #[getter]
    pub fn version(&self) -> u32 {
        self.inner.version
    }
    #[getter]
    pub fn alignment(&self) -> u32 {
        self.inner.alignment
    }
    #[getter]
    pub fn tensor_data_offset(&self) -> u64 {
        self.inner.tensor_data_offset
    }
    #[getter]
    pub fn file_size(&self) -> u64 {
        self.inner.file_size
    }
    #[getter]
    pub fn tensors(&self) -> Vec<PyGgufTensorInfo> {
        self.inner.tensors.iter().map(PyGgufTensorInfo::from).collect()
    }

    pub fn metadata_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (k, v) in &self.inner.metadata {
            dict.set_item(k, gguf_meta_to_py(py, v)?)?;
        }
        Ok(dict)
    }

    pub fn get_tensor(&self, name: &str) -> Option<PyGgufTensorInfo> {
        self.inner.get_tensor(name).map(PyGgufTensorInfo::from)
    }
}

#[pyfunction(name = "read_gguf_info")]
pub fn py_read_gguf_info(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<PyGgufFileInfo> {
    let p = extract_pathbuf(path)?;
    let info = py.detach(move || read_gguf_info(&p).map_err(map_codegen_err))?;
    Ok(PyGgufFileInfo::from(info))
}

#[pyfunction(name = "repack_q4_to_gguf_q4_0")]
pub fn py_repack_q4_to_gguf_q4_0<'py>(
    py: Python<'py>,
    q4_bytes: &Bound<'py, PyAny>,
    numel: usize,
    group_size: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let b = BorrowedBytes::from_obj(q4_bytes)?;
    let out = unsafe { repack_q4_to_gguf_q4_0(b.as_slice(), numel, group_size) }
        .map_err(map_codegen_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction(name = "repack_gguf_q4_0_to_q4")]
pub fn py_repack_gguf_q4_0_to_q4<'py>(
    py: Python<'py>,
    q4_0_bytes: &Bound<'py, PyAny>,
    numel: usize,
    group_size: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let b = BorrowedBytes::from_obj(q4_0_bytes)?;
    let out = unsafe { repack_gguf_q4_0_to_q4(b.as_slice(), numel, group_size) }
        .map_err(map_codegen_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction(name = "quantize_f32_to_gguf_q4_0")]
pub fn py_quantize_f32_to_gguf_q4_0<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let s = BorrowedSlice::<f32>::from_obj(values)?;
    let out = unsafe { quantize_f32_to_gguf_q4_0(s.as_slice()) }.map_err(map_codegen_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction(name = "dequantize_gguf_q4_0_to_f32")]
pub fn py_dequantize_gguf_q4_0_to_f32<'py>(
    py: Python<'py>,
    bytes: &Bound<'py, PyAny>,
    numel: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let b = BorrowedBytes::from_obj(bytes)?;
    let out = unsafe { dequantize_gguf_q4_0_to_f32(b.as_slice(), numel) }.map_err(map_codegen_err)?;
    vec_f32_to_numpy(py, out, &[numel])
}

// ============================================================================
// Safetensors (HuggingFace)
// ============================================================================

#[pyclass(name = "SafetensorsDType", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PySafetensorsDType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
}

impl PySafetensorsDType {
    pub fn to_rust(self) -> SafetensorsDType {
        match self {
            PySafetensorsDType::F32 => SafetensorsDType::F32,
            PySafetensorsDType::F16 => SafetensorsDType::F16,
            PySafetensorsDType::BF16 => SafetensorsDType::BF16,
        }
    }
}

#[pymethods]
impl PySafetensorsDType {
    #[getter]
    pub fn name(&self) -> &'static str {
        match self {
            PySafetensorsDType::F32 => "F32",
            PySafetensorsDType::F16 => "F16",
            PySafetensorsDType::BF16 => "BF16",
        }
    }
}

#[pyclass(name = "SafetensorsExportOptions", from_py_object)]
#[derive(Debug, Clone)]
pub struct PySafetensorsExportOptions {
    pub inner: SafetensorsExportOptions,
}

#[pymethods]
impl PySafetensorsExportOptions {
    #[new]
    #[pyo3(signature = (
        dtype=PySafetensorsDType::F32,
        keep_norms_f32=true,
        permute_rope_for_hf=true,
        extra_metadata=None
    ))]
    pub fn new(
        dtype: PySafetensorsDType,
        keep_norms_f32: bool,
        permute_rope_for_hf: bool,
        extra_metadata: Option<BTreeMap<String, String>>,
    ) -> Self {
        let mut opts = SafetensorsExportOptions::new(dtype.to_rust())
            .with_keep_norms_f32(keep_norms_f32)
            .with_permute_rope_for_hf(permute_rope_for_hf);
        if let Some(m) = extra_metadata {
            opts.extra_metadata = m;
        }
        Self { inner: opts }
    }

    pub fn with_metadata(&self, key: &str, value: &str) -> Self {
        Self {
            inner: self.inner.clone().with_metadata(key, value),
        }
    }
}

#[pyclass(name = "SafetensorsTensorInfo", from_py_object)]
#[derive(Debug, Clone)]
pub struct PySafetensorsTensorInfo {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub dtype: String,
    #[pyo3(get)]
    pub shape: Vec<usize>,
    #[pyo3(get)]
    pub data_offsets: (u64, u64),
}

impl From<&SafetensorsTensorInfo> for PySafetensorsTensorInfo {
    fn from(t: &SafetensorsTensorInfo) -> Self {
        Self {
            name: t.name.clone(),
            dtype: t.dtype.clone(),
            shape: t.shape.clone(),
            data_offsets: t.data_offsets,
        }
    }
}

#[pyclass(name = "SafetensorsHeader", from_py_object)]
#[derive(Debug, Clone)]
pub struct PySafetensorsHeader {
    #[pyo3(get)]
    pub header_len: u64,
    #[pyo3(get)]
    pub data_start: u64,
    #[pyo3(get)]
    pub file_size: u64,
    #[pyo3(get)]
    pub metadata: BTreeMap<String, String>,
    #[pyo3(get)]
    pub tensors: BTreeMap<String, PySafetensorsTensorInfo>,
}

impl From<&SafetensorsHeader> for PySafetensorsHeader {
    fn from(h: &SafetensorsHeader) -> Self {
        Self {
            header_len: h.header_len,
            data_start: h.data_start,
            file_size: h.file_size,
            metadata: h.metadata.clone(),
            tensors: h
                .tensors
                .iter()
                .map(|(k, v)| (k.clone(), PySafetensorsTensorInfo::from(v)))
                .collect(),
        }
    }
}

#[pyfunction(name = "read_safetensors_header")]
pub fn py_read_safetensors_header(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
) -> PyResult<PySafetensorsHeader> {
    let p = extract_pathbuf(path)?;
    let hdr = py.detach(move || read_safetensors_header(&p).map_err(map_codegen_err))?;
    Ok(PySafetensorsHeader::from(&hdr))
}

#[pyfunction(name = "permute_rope_interleaved_to_hf")]
pub fn py_permute_rope_interleaved_to_hf<'py>(
    py: Python<'py>,
    weights: &Bound<'py, PyAny>,
    n_heads: usize,
    head_dim: usize,
    d_model: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let s = BorrowedSlice::<f32>::from_obj(weights)?;
    let shape = s.shape().to_vec();
    let out = unsafe { permute_rope_interleaved_to_hf(s.as_slice(), n_heads, head_dim, d_model) }
        .map_err(map_codegen_err)?;
    vec_f32_to_numpy(py, out, &shape)
}

#[pyfunction(name = "permute_rope_hf_to_interleaved")]
pub fn py_permute_rope_hf_to_interleaved<'py>(
    py: Python<'py>,
    weights: &Bound<'py, PyAny>,
    n_heads: usize,
    head_dim: usize,
    d_model: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let s = BorrowedSlice::<f32>::from_obj(weights)?;
    let shape = s.shape().to_vec();
    let out = unsafe { permute_rope_hf_to_interleaved(s.as_slice(), n_heads, head_dim, d_model) }
        .map_err(map_codegen_err)?;
    vec_f32_to_numpy(py, out, &shape)
}

#[allow(dead_code)]
fn _unused() {
    let _ = (PyTypeError::new_err(""), PyValueError::new_err(""));
}

pub fn register_interop(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTransformerTensorRole>()?;
    m.add_class::<PyTransformerTensorDesc>()?;
    m.add_class::<PyCheckpointMode>()?;
    m.add_class::<PyCheckpointArchConfig>()?;
    m.add_class::<PyTrainingCheckpointMeta>()?;
    m.add_class::<PyCheckpointTensorEntry>()?;
    m.add_class::<PyCheckpointHeader>()?;
    m.add_class::<PyLoadCheckpointOptions>()?;
    m.add_class::<PyLoadedCheckpoint>()?;
    m.add_function(wrap_pyfunction!(py_read_checkpoint_header, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_checkpoint_file, m)?)?;
    m.add_function(wrap_pyfunction!(py_q4_expected_bytes, m)?)?;
    m.add_class::<PyGgufExportDType>()?;
    m.add_class::<PyGgufTokenizerMeta>()?;
    m.add_class::<PyGgufExportOptions>()?;
    m.add_class::<PyGgufTensorInfo>()?;
    m.add_class::<PyGgufFileInfo>()?;
    m.add_function(wrap_pyfunction!(py_read_gguf_info, m)?)?;
    m.add_function(wrap_pyfunction!(py_repack_q4_to_gguf_q4_0, m)?)?;
    m.add_function(wrap_pyfunction!(py_repack_gguf_q4_0_to_q4, m)?)?;
    m.add_function(wrap_pyfunction!(py_quantize_f32_to_gguf_q4_0, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequantize_gguf_q4_0_to_f32, m)?)?;
    m.add_class::<PySafetensorsDType>()?;
    m.add_class::<PySafetensorsExportOptions>()?;
    m.add_class::<PySafetensorsTensorInfo>()?;
    m.add_class::<PySafetensorsHeader>()?;
    m.add_function(wrap_pyfunction!(py_read_safetensors_header, m)?)?;
    m.add_function(wrap_pyfunction!(py_permute_rope_interleaved_to_hf, m)?)?;
    m.add_function(wrap_pyfunction!(py_permute_rope_hf_to_interleaved, m)?)?;
    m.add("CHECKPOINT_VERSION", xla_codegen::CHECKPOINT_VERSION)?;
    m.add(
        "CHECKPOINT_VERSION_V1",
        xla_codegen::checkpoint::CHECKPOINT_VERSION_V1,
    )?;
    Ok(())
}
