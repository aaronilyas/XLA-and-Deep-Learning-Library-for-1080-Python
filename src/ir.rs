use std::collections::HashSet;
use std::sync::Mutex;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use xla_ir::{
    differentiate, eliminate_dead_code, estimate_op_flops, estimate_training_vram, q4_layout,
    rematerialize_to_budget, AutogradConfig, AutogradGraphs, AutogradMode, BridgeGradSpec, DType,
    DecoupleStrategy, GemmEpilogue, GradOutputSpec, Graph, GraphBuilder, NodeId, Q4Layout,
    RematConfig, RematDecision, RematResult, SavedTensorSpec, SeedGrad, TensorMeta, VramBreakdown,
};

use crate::error::{map_ir_err, map_lock_err};

// ============================================================================
// DType & Q4Layout
// ============================================================================

#[pyclass(name = "DType", frozen, eq, hash, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyDType {
    pub inner: DType,
}

impl PyDType {
    pub fn from_rust(dt: DType) -> Self {
        Self { inner: dt }
    }
}

#[pymethods]
impl PyDType {
    #[classattr]
    #[allow(non_snake_case)]
    pub fn F32() -> Self {
        Self { inner: DType::F32 }
    }

    #[classattr]
    #[allow(non_snake_case)]
    pub fn F16() -> Self {
        Self { inner: DType::F16 }
    }

    #[classattr]
    #[allow(non_snake_case)]
    pub fn I8() -> Self {
        Self { inner: DType::I8 }
    }

    #[staticmethod]
    pub fn q4(group_size: usize) -> PyResult<Self> {
        let dt = DType::q4(group_size).map_err(map_ir_err)?;
        Ok(Self { inner: dt })
    }

    #[getter]
    pub fn _is_xla_dtype(&self) -> bool {
        true
    }

    #[getter]
    pub fn name(&self) -> String {
        self.inner.to_string()
    }

    #[getter]
    pub fn is_q4(&self) -> bool {
        self.inner.is_q4()
    }

    #[getter]
    pub fn is_float(&self) -> bool {
        self.inner.is_float()
    }

    #[getter]
    pub fn group_size(&self) -> Option<usize> {
        match self.inner {
            DType::Q4Block { group_size } => Some(group_size),
            _ => None,
        }
    }

    #[getter]
    pub fn element_bytes(&self) -> Option<usize> {
        self.inner.element_bytes()
    }

    pub fn storage_bytes(&self, num_elements: usize) -> PyResult<usize> {
        self.inner.storage_bytes(num_elements).map_err(map_ir_err)
    }

    pub fn __str__(&self) -> String {
        self.inner.to_string()
    }

    pub fn __repr__(&self) -> String {
        match self.inner {
            DType::F32 => "DType.F32".into(),
            DType::F16 => "DType.F16".into(),
            DType::I8 => "DType.I8".into(),
            DType::Q4Block { group_size } => format!("DType.q4({group_size})"),
        }
    }
}

pub fn extract_ir_dtype(obj: &Bound<'_, PyAny>) -> PyResult<DType> {
    if let Ok(dt) = obj.extract::<PyDType>() {
        return Ok(dt.inner);
    }
    if let Ok(s) = obj.extract::<String>() {
        let lower = s.trim().to_ascii_lowercase();
        return match lower.as_str() {
            "f32" | "float32" => Ok(DType::F32),
            "f16" | "float16" => Ok(DType::F16),
            "i8" | "int8" => Ok(DType::I8),
            _ if lower.starts_with("q4_g") => {
                let gs: usize = lower[4..].parse().map_err(|_| {
                    PyValueError::new_err(format!("invalid Q4 dtype string: {s:?}"))
                })?;
                DType::q4(gs).map_err(map_ir_err)
            }
            _ => Err(PyTypeError::new_err(format!(
                "unsupported IR DType string: {s:?}"
            ))),
        };
    }
    Err(PyTypeError::new_err("expected DType or dtype string"))
}

#[pyclass(name = "Q4Layout", eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyQ4Layout {
    #[pyo3(get)]
    pub num_elements: usize,
    #[pyo3(get)]
    pub group_size: usize,
    #[pyo3(get)]
    pub nibble_bytes: usize,
    #[pyo3(get)]
    pub scales_offset: usize,
    #[pyo3(get)]
    pub num_blocks: usize,
    #[pyo3(get)]
    pub scales_bytes: usize,
    #[pyo3(get)]
    pub total_bytes: usize,
}

impl From<Q4Layout> for PyQ4Layout {
    fn from(l: Q4Layout) -> Self {
        Self {
            num_elements: l.num_elements,
            group_size: l.group_size,
            nibble_bytes: l.nibble_bytes,
            scales_offset: l.scales_offset,
            num_blocks: l.num_blocks,
            scales_bytes: l.scales_bytes,
            total_bytes: l.total_bytes,
        }
    }
}

#[pymethods]
impl PyQ4Layout {
    pub fn __repr__(&self) -> String {
        format!(
            "Q4Layout(num_elements={}, group_size={}, nibble_bytes={}, scales_offset={}, num_blocks={}, total_bytes={})",
            self.num_elements,
            self.group_size,
            self.nibble_bytes,
            self.scales_offset,
            self.num_blocks,
            self.total_bytes
        )
    }
}

#[pyfunction(name = "q4_layout")]
pub fn py_q4_layout(num_elements: usize, group_size: usize) -> PyResult<PyQ4Layout> {
    q4_layout(num_elements, group_size)
        .map(PyQ4Layout::from)
        .map_err(map_ir_err)
}

// ============================================================================
// TensorMeta & NodeId
// ============================================================================

#[pyclass(name = "TensorMeta", eq, from_py_object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyTensorMeta {
    pub inner: TensorMeta,
}

impl From<TensorMeta> for PyTensorMeta {
    fn from(inner: TensorMeta) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyTensorMeta {
    #[new]
    pub fn new(
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
        dtype: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let dt = extract_ir_dtype(dtype)?;
        TensorMeta::new(shape, strides, offset, dt)
            .map(PyTensorMeta::from)
            .map_err(map_ir_err)
    }

    #[staticmethod]
    pub fn contiguous(shape: Vec<usize>, dtype: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dt = extract_ir_dtype(dtype)?;
        dt.validate().map_err(map_ir_err)?;
        Ok(Self {
            inner: TensorMeta::contiguous(shape, dt),
        })
    }

    #[staticmethod]
    pub fn scalar(dtype: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dt = extract_ir_dtype(dtype)?;
        dt.validate().map_err(map_ir_err)?;
        Ok(Self {
            inner: TensorMeta::scalar(dt),
        })
    }

    #[getter]
    pub fn shape(&self) -> Vec<usize> {
        self.inner.shape.clone()
    }

    #[getter]
    pub fn strides(&self) -> Vec<usize> {
        self.inner.strides.clone()
    }

    #[getter]
    pub fn offset(&self) -> usize {
        self.inner.offset
    }

    #[getter]
    pub fn dtype(&self) -> PyDType {
        PyDType::from_rust(self.inner.dtype)
    }

    #[getter]
    pub fn numel(&self) -> usize {
        self.inner.numel()
    }

    #[getter]
    pub fn rank(&self) -> usize {
        self.inner.rank()
    }

    #[getter]
    pub fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    #[getter]
    pub fn storage_numel(&self) -> usize {
        self.inner.storage_numel()
    }

    pub fn byte_size(&self) -> PyResult<usize> {
        self.inner.checked_byte_size().map_err(map_ir_err)
    }

    pub fn storage_byte_size(&self) -> PyResult<usize> {
        self.inner.storage_byte_size().map_err(map_ir_err)
    }

    pub fn linear_index(&self, coords: Vec<usize>) -> PyResult<usize> {
        if coords.len() != self.inner.rank() {
            return Err(PyValueError::new_err(format!(
                "expected {} coordinates for rank {}, got {}",
                self.inner.rank(),
                self.inner.rank(),
                coords.len()
            )));
        }
        Ok(self.inner.linear_index(&coords))
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> PyResult<Self> {
        self.inner
            .reshape(new_shape)
            .map(PyTensorMeta::from)
            .map_err(map_ir_err)
    }

    pub fn permute(&self, dims: Vec<usize>) -> PyResult<Self> {
        self.inner
            .permute(&dims)
            .map(PyTensorMeta::from)
            .map_err(map_ir_err)
    }

    pub fn slice(&self, ranges: Vec<(usize, usize)>) -> PyResult<Self> {
        self.inner
            .slice(&ranges)
            .map(PyTensorMeta::from)
            .map_err(map_ir_err)
    }

    pub fn broadcast_to(&self, target_shape: Vec<usize>) -> PyResult<Self> {
        self.inner
            .broadcast_to(target_shape)
            .map(PyTensorMeta::from)
            .map_err(map_ir_err)
    }

    pub fn __str__(&self) -> String {
        self.inner.to_string()
    }

    pub fn __repr__(&self) -> String {
        format!("TensorMeta({})", self.inner)
    }
}

#[pyclass(name = "NodeId", frozen, eq, ord, hash, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PyNodeId {
    pub inner: NodeId,
}

impl From<NodeId> for PyNodeId {
    fn from(inner: NodeId) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyNodeId {
    #[new]
    pub fn new(index: usize) -> Self {
        Self {
            inner: NodeId(index),
        }
    }

    #[getter]
    pub fn index(&self) -> usize {
        self.inner.0
    }

    pub fn __int__(&self) -> usize {
        self.inner.0
    }

    pub fn __str__(&self) -> String {
        self.inner.to_string()
    }

    pub fn __repr__(&self) -> String {
        format!("NodeId({})", self.inner.0)
    }
}

// ============================================================================
// GemmEpilogue
// ============================================================================

#[pyclass(name = "GemmEpilogue", from_py_object)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyGemmEpilogue {
    pub inner: GemmEpilogue,
}

#[pymethods]
impl PyGemmEpilogue {
    #[staticmethod]
    pub fn none() -> Self {
        Self {
            inner: GemmEpilogue::None,
        }
    }

    #[staticmethod]
    pub fn bias(bias: PyNodeId) -> Self {
        Self {
            inner: GemmEpilogue::Bias { bias: bias.inner },
        }
    }

    #[staticmethod]
    pub fn silu() -> Self {
        Self {
            inner: GemmEpilogue::SiLU,
        }
    }

    #[staticmethod]
    pub fn bias_silu(bias: PyNodeId) -> Self {
        Self {
            inner: GemmEpilogue::BiasSiLU { bias: bias.inner },
        }
    }

    #[staticmethod]
    pub fn cast(to: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dt = extract_ir_dtype(to)?;
        Ok(Self {
            inner: GemmEpilogue::Cast { to: dt },
        })
    }

    #[staticmethod]
    pub fn bias_cast(bias: PyNodeId, to: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dt = extract_ir_dtype(to)?;
        Ok(Self {
            inner: GemmEpilogue::BiasCast {
                bias: bias.inner,
                to: dt,
            },
        })
    }

    #[staticmethod]
    pub fn boundary_export(compress_to: &Bound<'_, PyAny>, scale: f32) -> PyResult<Self> {
        let dt = extract_ir_dtype(compress_to)?;
        Ok(Self {
            inner: GemmEpilogue::BoundaryExport {
                compress_to: dt,
                scale,
            },
        })
    }

    pub fn bias_node(&self) -> Option<PyNodeId> {
        self.inner.bias_node().map(PyNodeId::from)
    }

    pub fn output_dtype(&self) -> PyDType {
        PyDType::from_rust(self.inner.output_dtype())
    }

    pub fn __str__(&self) -> String {
        self.inner.to_string()
    }

    pub fn __repr__(&self) -> String {
        format!("GemmEpilogue({})", self.inner)
    }
}

// ============================================================================
// GraphBuilder, Graph, DceResult
// ============================================================================

#[pyclass(name = "GraphBuilder")]
pub struct PyGraphBuilder {
    inner: Mutex<Option<GraphBuilder>>,
}

impl PyGraphBuilder {
    fn with_builder<R>(&self, f: impl FnOnce(&mut GraphBuilder) -> PyResult<R>) -> PyResult<R> {
        let mut guard = self.inner.lock().map_err(map_lock_err)?;
        let b = guard.as_mut().ok_or_else(|| {
            PyValueError::new_err("GraphBuilder has already been consumed by build()")
        })?;
        f(b)
    }
}

#[pymethods]
impl PyGraphBuilder {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Some(GraphBuilder::new())),
        }
    }

    pub fn __len__(&self) -> PyResult<usize> {
        let guard = self.inner.lock().map_err(map_lock_err)?;
        Ok(guard.as_ref().map_or(0, |b| b.len()))
    }

    pub fn is_empty(&self) -> PyResult<bool> {
        let guard = self.inner.lock().map_err(map_lock_err)?;
        Ok(guard.as_ref().is_none_or(|b| b.is_empty()))
    }

    pub fn meta(&self, id: PyNodeId) -> PyResult<PyTensorMeta> {
        let guard = self.inner.lock().map_err(map_lock_err)?;
        let b = guard
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("GraphBuilder already consumed"))?;
        b.meta(id.inner)
            .cloned()
            .map(PyTensorMeta::from)
            .map_err(map_ir_err)
    }

    #[pyo3(signature = (name, shape, dtype=None))]
    pub fn input(
        &self,
        name: &str,
        shape: Vec<usize>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyNodeId> {
        let dt = match dtype {
            Some(obj) => extract_ir_dtype(obj)?,
            None => DType::F32,
        };
        self.with_builder(|b| b.input(name, shape, dt).map(PyNodeId::from).map_err(map_ir_err))
    }

    #[pyo3(signature = (name, shape, dtype=None, trainable=true))]
    pub fn parameter(
        &self,
        name: &str,
        shape: Vec<usize>,
        dtype: Option<&Bound<'_, PyAny>>,
        trainable: bool,
    ) -> PyResult<PyNodeId> {
        let dt = match dtype {
            Some(obj) => extract_ir_dtype(obj)?,
            None => DType::F32,
        };
        self.with_builder(|b| {
            b.parameter(name, shape, dt, trainable)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn constant(&self, value: f32) -> PyResult<PyNodeId> {
        self.with_builder(|b| Ok(PyNodeId::from(b.constant(value))))
    }

    pub fn full(&self, value: f32, shape: Vec<usize>) -> PyResult<PyNodeId> {
        self.with_builder(|b| b.full(value, shape).map(PyNodeId::from).map_err(map_ir_err))
    }

    #[pyo3(signature = (lhs, rhs, transpose_lhs=false, transpose_rhs=false, epilogue=None))]
    pub fn gemm(
        &self,
        lhs: PyNodeId,
        rhs: PyNodeId,
        transpose_lhs: bool,
        transpose_rhs: bool,
        epilogue: Option<PyGemmEpilogue>,
    ) -> PyResult<PyNodeId> {
        let ep = epilogue.map_or(GemmEpilogue::None, |e| e.inner);
        self.with_builder(|b| {
            b.gemm(lhs.inner, rhs.inner, transpose_lhs, transpose_rhs, ep)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn matmul(&self, lhs: PyNodeId, rhs: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.matmul(lhs.inner, rhs.inner)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn add(&self, lhs: PyNodeId, rhs: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.add(lhs.inner, rhs.inner)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn mul(&self, lhs: PyNodeId, rhs: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.mul(lhs.inner, rhs.inner)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn max(&self, lhs: PyNodeId, rhs: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.max(lhs.inner, rhs.inner)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn sub(&self, lhs: PyNodeId, rhs: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.sub(lhs.inner, rhs.inner)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn div(&self, lhs: PyNodeId, rhs: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.div(lhs.inner, rhs.inner)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn neg(&self, input: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| b.neg(input.inner).map(PyNodeId::from).map_err(map_ir_err))
    }

    pub fn recip(&self, input: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| b.recip(input.inner).map(PyNodeId::from).map_err(map_ir_err))
    }

    pub fn exp(&self, input: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| b.exp(input.inner).map(PyNodeId::from).map_err(map_ir_err))
    }

    pub fn log(&self, input: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| b.log(input.inner).map(PyNodeId::from).map_err(map_ir_err))
    }

    pub fn rsqrt(&self, input: PyNodeId) -> PyResult<PyNodeId> {
        self.with_builder(|b| b.rsqrt(input.inner).map(PyNodeId::from).map_err(map_ir_err))
    }

    pub fn cast(&self, input: PyNodeId, to: &Bound<'_, PyAny>) -> PyResult<PyNodeId> {
        let dt = extract_ir_dtype(to)?;
        self.with_builder(|b| {
            b.cast(input.inner, dt)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn where_op(
        &self,
        cond: PyNodeId,
        on_true: PyNodeId,
        on_false: PyNodeId,
    ) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.where_op(cond.inner, on_true.inner, on_false.inner)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    #[pyo3(signature = (input, axes, keep_dims=false))]
    pub fn sum(
        &self,
        input: PyNodeId,
        axes: Vec<usize>,
        keep_dims: bool,
    ) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.sum(input.inner, axes, keep_dims)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    #[pyo3(signature = (input, axes, keep_dims=false))]
    pub fn max_reduce(
        &self,
        input: PyNodeId,
        axes: Vec<usize>,
        keep_dims: bool,
    ) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.max_reduce(input.inner, axes, keep_dims)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn reshape(&self, input: PyNodeId, shape: Vec<usize>) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.reshape(input.inner, shape)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn permute(&self, input: PyNodeId, dims: Vec<usize>) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.permute(input.inner, dims)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn slice(&self, input: PyNodeId, ranges: Vec<(usize, usize)>) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.slice(input.inner, ranges)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn broadcast(&self, input: PyNodeId, shape: Vec<usize>) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.broadcast(input.inner, shape)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    #[pyo3(signature = (input, padding, value=0.0))]
    pub fn pad(
        &self,
        input: PyNodeId,
        padding: Vec<(usize, usize)>,
        value: f32,
    ) -> PyResult<PyNodeId> {
        self.with_builder(|b| {
            b.pad(input.inner, padding, value)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn boundary_export(
        &self,
        input: PyNodeId,
        compress_to: &Bound<'_, PyAny>,
        scale: f32,
    ) -> PyResult<PyNodeId> {
        let dt = extract_ir_dtype(compress_to)?;
        self.with_builder(|b| {
            b.boundary_export(input.inner, dt, scale)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn boundary_import(
        &self,
        input: PyNodeId,
        decompress_from: &Bound<'_, PyAny>,
        output_dtype: &Bound<'_, PyAny>,
        scale: f32,
    ) -> PyResult<PyNodeId> {
        let df = extract_ir_dtype(decompress_from)?;
        let od = extract_ir_dtype(output_dtype)?;
        self.with_builder(|b| {
            b.boundary_import(input.inner, df, od, scale)
                .map(PyNodeId::from)
                .map_err(map_ir_err)
        })
    }

    pub fn build(&self, outputs: Vec<PyNodeId>) -> PyResult<PyGraph> {
        let b = self
            .inner
            .lock()
            .map_err(map_lock_err)?
            .take()
            .ok_or_else(|| {
                PyValueError::new_err("GraphBuilder has already been consumed by build()")
            })?;
        let out_ids: Vec<NodeId> = outputs.into_iter().map(|n| n.inner).collect();
        b.build(out_ids).map(PyGraph::from).map_err(map_ir_err)
    }
}

#[pyclass(name = "Graph", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyGraph {
    pub inner: Graph,
}

impl From<Graph> for PyGraph {
    fn from(inner: Graph) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyGraph {
    #[getter]
    pub fn num_nodes(&self) -> usize {
        self.inner.nodes().len()
    }

    pub fn outputs(&self) -> Vec<PyNodeId> {
        self.inner.outputs().iter().copied().map(PyNodeId::from).collect()
    }

    pub fn inputs(&self) -> Vec<PyNodeId> {
        self.inner.inputs().into_iter().map(PyNodeId::from).collect()
    }

    pub fn parameters(&self) -> Vec<PyNodeId> {
        self.inner
            .parameters()
            .into_iter()
            .map(PyNodeId::from)
            .collect()
    }

    pub fn input_names(&self) -> Vec<String> {
        self.inner
            .nodes()
            .iter()
            .filter_map(|n| match &n.op {
                xla_ir::Op::Input { name } => Some(name.clone()),
                _ => None,
            })
            .collect()
    }

    pub fn parameter_names(&self) -> Vec<String> {
        self.inner
            .nodes()
            .iter()
            .filter_map(|n| match &n.op {
                xla_ir::Op::Parameter { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect()
    }

    pub fn node_by_name(&self, name: &str) -> Option<PyNodeId> {
        self.inner.node_by_name(name).map(PyNodeId::from)
    }

    pub fn meta(&self, id: PyNodeId) -> PyResult<PyTensorMeta> {
        self.inner
            .get_node(id.inner)
            .map(|n| PyTensorMeta::from(n.meta.clone()))
            .ok_or_else(|| PyValueError::new_err(format!("invalid node id {}", id.inner)))
    }

    pub fn node_op_str(&self, id: PyNodeId) -> PyResult<String> {
        self.inner
            .get_node(id.inner)
            .map(|n| n.op.to_string())
            .ok_or_else(|| PyValueError::new_err(format!("invalid node id {}", id.inner)))
    }

    pub fn validate(&self) -> PyResult<()> {
        self.inner.validate().map_err(map_ir_err)
    }

    pub fn eliminate_dead_code(&self) -> PyResult<PyDceResult> {
        let res = eliminate_dead_code(&self.inner).map_err(map_ir_err)?;
        Ok(PyDceResult {
            graph: PyGraph::from(res.graph),
            old_to_new: res
                .old_to_new
                .into_iter()
                .map(|o| o.map(PyNodeId::from))
                .collect(),
            new_to_old: res.new_to_old.into_iter().map(PyNodeId::from).collect(),
            removed_count: res.removed_count,
        })
    }

    pub fn __str__(&self) -> String {
        self.inner.to_string()
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Graph(nodes={}, outputs={})",
            self.inner.nodes().len(),
            self.inner.outputs().len()
        )
    }
}

#[pyclass(name = "DceResult", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyDceResult {
    #[pyo3(get)]
    pub graph: PyGraph,
    #[pyo3(get)]
    pub old_to_new: Vec<Option<PyNodeId>>,
    #[pyo3(get)]
    pub new_to_old: Vec<PyNodeId>,
    #[pyo3(get)]
    pub removed_count: usize,
}

#[pyfunction(name = "eliminate_dead_code")]
pub fn py_eliminate_dead_code(graph: &PyGraph) -> PyResult<PyDceResult> {
    graph.eliminate_dead_code()
}

// ============================================================================
// Autograd
// ============================================================================

#[pyclass(name = "AutogradMode", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyAutogradMode {
    QLoRA = 0,
    PretrainQ4Ste = 1,
}

impl PyAutogradMode {
    pub fn to_rust(self) -> AutogradMode {
        match self {
            PyAutogradMode::QLoRA => AutogradMode::QLoRA,
            PyAutogradMode::PretrainQ4Ste => AutogradMode::PretrainQ4Ste,
        }
    }
}

#[pyclass(name = "DecoupleStrategy", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyDecoupleStrategy {
    ZeroBubbleBridged = 0,
    Standalone = 1,
}

impl PyDecoupleStrategy {
    pub fn to_rust(self) -> DecoupleStrategy {
        match self {
            PyDecoupleStrategy::ZeroBubbleBridged => DecoupleStrategy::ZeroBubbleBridged,
            PyDecoupleStrategy::Standalone => DecoupleStrategy::Standalone,
        }
    }
}

#[pyclass(name = "SeedGrad", eq, from_py_object)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PySeedGrad {
    pub inner: SeedGrad,
}

#[pymethods]
impl PySeedGrad {
    #[staticmethod]
    pub fn ones() -> Self {
        Self {
            inner: SeedGrad::Ones,
        }
    }

    #[staticmethod]
    pub fn input(name: String) -> Self {
        Self {
            inner: SeedGrad::Input { name },
        }
    }

    pub fn __repr__(&self) -> String {
        match &self.inner {
            SeedGrad::Ones => "SeedGrad.ones()".into(),
            SeedGrad::Input { name } => format!("SeedGrad.input({name:?})"),
        }
    }
}

#[pyclass(name = "AutogradConfig", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyAutogradConfig {
    pub inner: AutogradConfig,
}

#[pymethods]
impl PyAutogradConfig {
    #[new]
    #[pyo3(signature = (
        loss_node,
        mode=PyAutogradMode::QLoRA,
        decouple=PyDecoupleStrategy::ZeroBubbleBridged,
        seed_grad=None,
        accumulate_weight_grads=false,
        target_inputs=None,
        run_dce=true
    ))]
    pub fn new(
        loss_node: PyNodeId,
        mode: PyAutogradMode,
        decouple: PyDecoupleStrategy,
        seed_grad: Option<PySeedGrad>,
        accumulate_weight_grads: bool,
        target_inputs: Option<Vec<PyNodeId>>,
        run_dce: bool,
    ) -> Self {
        Self {
            inner: AutogradConfig {
                loss_node: loss_node.inner,
                mode: mode.to_rust(),
                decouple: decouple.to_rust(),
                seed_grad: seed_grad.map_or(SeedGrad::Ones, |s| s.inner),
                accumulate_weight_grads,
                target_inputs: target_inputs.map(|v| v.into_iter().map(|n| n.inner).collect()),
                run_dce,
            },
        }
    }

    #[staticmethod]
    pub fn qlora(loss_node: PyNodeId) -> Self {
        Self {
            inner: AutogradConfig::qlora(loss_node.inner),
        }
    }

    #[staticmethod]
    pub fn pretrain_q4_ste(loss_node: PyNodeId) -> Self {
        Self {
            inner: AutogradConfig::pretrain_q4_ste(loss_node.inner),
        }
    }

    pub fn with_decouple(&self, decouple: PyDecoupleStrategy) -> Self {
        Self {
            inner: self.inner.clone().with_decouple(decouple.to_rust()),
        }
    }

    pub fn with_seed_grad(&self, seed_grad: PySeedGrad) -> Self {
        Self {
            inner: self.inner.clone().with_seed_grad(seed_grad.inner),
        }
    }

    pub fn with_seed_input(&self, name: &str) -> Self {
        Self {
            inner: self.inner.clone().with_seed_input(name),
        }
    }

    pub fn with_accumulate_weight_grads(&self, accumulate: bool) -> Self {
        Self {
            inner: self.inner.clone().with_accumulate_weight_grads(accumulate),
        }
    }

    pub fn with_target_inputs(&self, targets: Vec<PyNodeId>) -> Self {
        Self {
            inner: self
                .inner
                .clone()
                .with_target_inputs(targets.into_iter().map(|n| n.inner).collect()),
        }
    }

    pub fn with_dce(&self, run_dce: bool) -> Self {
        Self {
            inner: self.inner.clone().with_dce(run_dce),
        }
    }

    #[getter]
    pub fn loss_node(&self) -> PyNodeId {
        PyNodeId::from(self.inner.loss_node)
    }

    #[getter]
    pub fn accumulate_weight_grads(&self) -> bool {
        self.inner.accumulate_weight_grads
    }
}

#[pyclass(name = "SavedTensorSpec", from_py_object)]
#[derive(Debug, Clone)]
pub struct PySavedTensorSpec {
    #[pyo3(get)]
    pub forward_id: PyNodeId,
    #[pyo3(get)]
    pub backward_name: String,
    #[pyo3(get)]
    pub meta: PyTensorMeta,
    #[pyo3(get)]
    pub used_by_dx: bool,
    #[pyo3(get)]
    pub used_by_dw: bool,
}

impl From<&SavedTensorSpec> for PySavedTensorSpec {
    fn from(s: &SavedTensorSpec) -> Self {
        Self {
            forward_id: PyNodeId::from(s.forward_id),
            backward_name: s.backward_name.clone(),
            meta: PyTensorMeta::from(s.meta.clone()),
            used_by_dx: s.used_by_dx,
            used_by_dw: s.used_by_dw,
        }
    }
}

#[pyclass(name = "BridgeGradSpec", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyBridgeGradSpec {
    #[pyo3(get)]
    pub forward_node_id: PyNodeId,
    #[pyo3(get)]
    pub bridge_name: String,
    #[pyo3(get)]
    pub dx_output_idx: usize,
    #[pyo3(get)]
    pub dx_output_id: PyNodeId,
    #[pyo3(get)]
    pub dw_input_id: PyNodeId,
    #[pyo3(get)]
    pub meta: PyTensorMeta,
}

impl From<&BridgeGradSpec> for PyBridgeGradSpec {
    fn from(s: &BridgeGradSpec) -> Self {
        Self {
            forward_node_id: PyNodeId::from(s.forward_node_id),
            bridge_name: s.bridge_name.clone(),
            dx_output_idx: s.dx_output_idx,
            dx_output_id: PyNodeId::from(s.dx_output_id),
            dw_input_id: PyNodeId::from(s.dw_input_id),
            meta: PyTensorMeta::from(s.meta.clone()),
        }
    }
}

#[pyclass(name = "GradOutputSpec", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyGradOutputSpec {
    #[pyo3(get)]
    pub target_forward_id: PyNodeId,
    #[pyo3(get)]
    pub target_name: String,
    #[pyo3(get)]
    pub output_idx: usize,
    #[pyo3(get)]
    pub backward_output_id: PyNodeId,
    #[pyo3(get)]
    pub acc_input_id: Option<PyNodeId>,
    #[pyo3(get)]
    pub meta: PyTensorMeta,
}

impl From<&GradOutputSpec> for PyGradOutputSpec {
    fn from(s: &GradOutputSpec) -> Self {
        Self {
            target_forward_id: PyNodeId::from(s.target_forward_id),
            target_name: s.target_name.clone(),
            output_idx: s.output_idx,
            backward_output_id: PyNodeId::from(s.backward_output_id),
            acc_input_id: s.acc_input_id.map(PyNodeId::from),
            meta: PyTensorMeta::from(s.meta.clone()),
        }
    }
}

#[pyclass(name = "AutogradGraphs", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyAutogradGraphs {
    pub inner: AutogradGraphs,
}

impl From<AutogradGraphs> for PyAutogradGraphs {
    fn from(inner: AutogradGraphs) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyAutogradGraphs {
    #[getter]
    pub fn backward_input(&self) -> PyGraph {
        PyGraph::from(self.inner.backward_input.clone())
    }

    #[getter]
    pub fn backward_weight(&self) -> PyGraph {
        PyGraph::from(self.inner.backward_weight.clone())
    }

    #[getter]
    pub fn input_grads(&self) -> Vec<PyGradOutputSpec> {
        self.inner
            .input_grads
            .iter()
            .map(PyGradOutputSpec::from)
            .collect()
    }

    #[getter]
    pub fn weight_grads(&self) -> Vec<PyGradOutputSpec> {
        self.inner
            .weight_grads
            .iter()
            .map(PyGradOutputSpec::from)
            .collect()
    }

    #[getter]
    pub fn bridge_grads(&self) -> Vec<PyBridgeGradSpec> {
        self.inner
            .bridge_grads
            .iter()
            .map(PyBridgeGradSpec::from)
            .collect()
    }

    #[getter]
    pub fn saved_tensors(&self) -> Vec<PySavedTensorSpec> {
        self.inner
            .saved_tensors
            .iter()
            .map(PySavedTensorSpec::from)
            .collect()
    }

    #[getter]
    pub fn seed_input_name(&self) -> Option<String> {
        self.inner.seed_input_name.clone()
    }

    pub fn forward_with_saved_outputs(&self, forward: &PyGraph) -> PyResult<PyGraph> {
        self.inner
            .forward_with_saved_outputs(&forward.inner)
            .map(PyGraph::from)
            .map_err(map_ir_err)
    }
}

#[pyfunction(name = "differentiate")]
pub fn py_differentiate(forward: &PyGraph, config: PyAutogradConfig) -> PyResult<PyAutogradGraphs> {
    differentiate(&forward.inner, &config.inner)
        .map(PyAutogradGraphs::from)
        .map_err(map_ir_err)
}

// ============================================================================
// Rematerialization
// ============================================================================

#[pyclass(name = "VramBreakdown", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyVramBreakdown {
    #[pyo3(get)]
    pub weights_bytes: usize,
    #[pyo3(get)]
    pub optimizer_bytes: usize,
    #[pyo3(get)]
    pub saved_slot_bytes: usize,
    #[pyo3(get)]
    pub num_activation_slots: usize,
    #[pyo3(get)]
    pub saved_total_bytes: usize,
    #[pyo3(get)]
    pub transient_fwd_bytes: usize,
    #[pyo3(get)]
    pub transient_dx_bytes: usize,
    #[pyo3(get)]
    pub transient_dw_bytes: usize,
    #[pyo3(get)]
    pub transient_peak_bytes: usize,
    #[pyo3(get)]
    pub total_peak_bytes: usize,
}

impl From<&VramBreakdown> for PyVramBreakdown {
    fn from(v: &VramBreakdown) -> Self {
        Self {
            weights_bytes: v.weights_bytes,
            optimizer_bytes: v.optimizer_bytes,
            saved_slot_bytes: v.saved_slot_bytes,
            num_activation_slots: v.num_activation_slots,
            saved_total_bytes: v.saved_total_bytes,
            transient_fwd_bytes: v.transient_fwd_bytes,
            transient_dx_bytes: v.transient_dx_bytes,
            transient_dw_bytes: v.transient_dw_bytes,
            transient_peak_bytes: v.transient_peak_bytes,
            total_peak_bytes: v.total_peak_bytes,
        }
    }
}

#[pyclass(name = "RematConfig", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyRematConfig {
    pub inner: RematConfig,
}

#[pymethods]
impl PyRematConfig {
    #[new]
    #[pyo3(signature = (
        vram_budget_bytes,
        num_activation_slots=1,
        extra_optimizer_bytes=0,
        align=256,
        remat_cheap_threshold_bytes_per_flop=None
    ))]
    pub fn new(
        vram_budget_bytes: usize,
        num_activation_slots: usize,
        extra_optimizer_bytes: usize,
        align: usize,
        remat_cheap_threshold_bytes_per_flop: Option<f64>,
    ) -> Self {
        Self {
            inner: RematConfig::new(vram_budget_bytes)
                .with_num_slots(num_activation_slots)
                .with_extra_optimizer_bytes(extra_optimizer_bytes)
                .with_align(align)
                .with_cheap_remat_threshold(remat_cheap_threshold_bytes_per_flop),
        }
    }

    pub fn with_num_slots(&self, num_slots: usize) -> Self {
        Self {
            inner: self.inner.clone().with_num_slots(num_slots),
        }
    }

    pub fn with_extra_optimizer_bytes(&self, bytes: usize) -> Self {
        Self {
            inner: self.inner.clone().with_extra_optimizer_bytes(bytes),
        }
    }

    pub fn with_align(&self, align: usize) -> Self {
        Self {
            inner: self.inner.clone().with_align(align),
        }
    }

    pub fn with_cheap_remat_threshold(&self, threshold: Option<f64>) -> Self {
        Self {
            inner: self.inner.clone().with_cheap_remat_threshold(threshold),
        }
    }
}

#[pyclass(name = "RematDecision", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyRematDecision {
    #[pyo3(get)]
    pub discarded_forward_id: PyNodeId,
    #[pyo3(get)]
    pub saved_bytes_freed: usize,
    #[pyo3(get)]
    pub marginal_recompute_flops: f64,
    #[pyo3(get)]
    pub score_bytes_per_flop: f64,
    #[pyo3(get)]
    pub peak_vram_after: usize,
}

impl From<&RematDecision> for PyRematDecision {
    fn from(d: &RematDecision) -> Self {
        Self {
            discarded_forward_id: PyNodeId::from(d.discarded_forward_id),
            saved_bytes_freed: d.saved_bytes_freed,
            marginal_recompute_flops: d.marginal_recompute_flops,
            score_bytes_per_flop: d.score_bytes_per_flop,
            peak_vram_after: d.peak_vram_after,
        }
    }
}

#[pyclass(name = "RematResult", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyRematResult {
    pub inner: RematResult,
}

impl From<RematResult> for PyRematResult {
    fn from(inner: RematResult) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyRematResult {
    #[getter]
    pub fn forward_with_saved(&self) -> PyGraph {
        PyGraph::from(self.inner.forward_with_saved.clone())
    }

    #[getter]
    pub fn autograd(&self) -> PyAutogradGraphs {
        PyAutogradGraphs::from(self.inner.autograd.clone())
    }

    #[getter]
    pub fn initial_vram(&self) -> PyVramBreakdown {
        PyVramBreakdown::from(&self.inner.initial_vram)
    }

    #[getter]
    pub fn final_vram(&self) -> PyVramBreakdown {
        PyVramBreakdown::from(&self.inner.final_vram)
    }

    #[getter]
    pub fn decisions(&self) -> Vec<PyRematDecision> {
        self.inner
            .decisions
            .iter()
            .map(PyRematDecision::from)
            .collect()
    }

    #[getter]
    pub fn total_recompute_flops(&self) -> f64 {
        self.inner.total_recompute_flops
    }

    #[getter]
    pub fn forward_flops(&self) -> f64 {
        self.inner.forward_flops
    }
}

#[pyfunction(name = "rematerialize_to_budget")]
pub fn py_rematerialize_to_budget(
    forward: &PyGraph,
    autograd: &PyAutogradGraphs,
    config: PyRematConfig,
) -> PyResult<PyRematResult> {
    rematerialize_to_budget(&forward.inner, &autograd.inner, &config.inner)
        .map(PyRematResult::from)
        .map_err(map_ir_err)
}

#[pyfunction(name = "estimate_training_vram")]
#[pyo3(signature = (forward, autograd, num_activation_slots=1, extra_optimizer_bytes=0, align=256))]
pub fn py_estimate_training_vram(
    forward: &PyGraph,
    autograd: &PyAutogradGraphs,
    num_activation_slots: usize,
    extra_optimizer_bytes: usize,
    align: usize,
) -> PyResult<PyVramBreakdown> {
    estimate_training_vram(
        &forward.inner,
        &autograd.inner,
        num_activation_slots,
        extra_optimizer_bytes,
        align,
    )
    .map(|v| PyVramBreakdown::from(&v))
    .map_err(map_ir_err)
}

#[pyfunction(name = "estimate_op_flops")]
pub fn py_estimate_op_flops(graph: &PyGraph, id: PyNodeId) -> PyResult<f64> {
    if id.inner.0 >= graph.inner.nodes().len() {
        return Err(PyValueError::new_err(format!("invalid node id {}", id.inner)));
    }
    Ok(estimate_op_flops(&graph.inner, id.inner))
}

#[allow(dead_code)]
pub fn _check_saved_set(ids: Vec<PyNodeId>) -> HashSet<NodeId> {
    ids.into_iter().map(|i| i.inner).collect()
}

pub fn register_ir(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDType>()?;
    m.add_class::<PyQ4Layout>()?;
    m.add_class::<PyTensorMeta>()?;
    m.add_class::<PyNodeId>()?;
    m.add_class::<PyGemmEpilogue>()?;
    m.add_class::<PyGraphBuilder>()?;
    m.add_class::<PyGraph>()?;
    m.add_class::<PyDceResult>()?;
    m.add_class::<PyAutogradMode>()?;
    m.add_class::<PyDecoupleStrategy>()?;
    m.add_class::<PySeedGrad>()?;
    m.add_class::<PyAutogradConfig>()?;
    m.add_class::<PySavedTensorSpec>()?;
    m.add_class::<PyBridgeGradSpec>()?;
    m.add_class::<PyGradOutputSpec>()?;
    m.add_class::<PyAutogradGraphs>()?;
    m.add_class::<PyVramBreakdown>()?;
    m.add_class::<PyRematConfig>()?;
    m.add_class::<PyRematDecision>()?;
    m.add_class::<PyRematResult>()?;
    m.add_function(wrap_pyfunction!(py_q4_layout, m)?)?;
    m.add_function(wrap_pyfunction!(py_differentiate, m)?)?;
    m.add_function(wrap_pyfunction!(py_eliminate_dead_code, m)?)?;
    m.add_function(wrap_pyfunction!(py_rematerialize_to_budget, m)?)?;
    m.add_function(wrap_pyfunction!(py_estimate_training_vram, m)?)?;
    m.add_function(wrap_pyfunction!(py_estimate_op_flops, m)?)?;
    Ok(())
}
