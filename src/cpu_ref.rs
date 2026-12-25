use std::collections::HashMap;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use xla_cpu_ref::{
    allclose_f32, compare_f32, dequantize_q4_bytes, f16_to_f32, f32_to_f16, quantize_q4_bytes,
    CpuEvaluator, ErrorStats, TensorData,
};
use xla_ir::{DType, NodeId, TensorMeta};

use crate::buffers::{
    alloc_numpy_array, borrow_f16_as_u16, BorrowedBytes, BorrowedMutBytes, BorrowedSlice,
};
use crate::error::{map_cpu_ref_err, map_ir_err};
use crate::ir::{extract_ir_dtype, PyDType, PyGraph, PyNodeId, PyTensorMeta};

#[pyclass(name = "TensorData", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyTensorData {
    pub inner: TensorData,
}

impl From<TensorData> for PyTensorData {
    fn from(inner: TensorData) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyTensorData {
    /// Construct a `TensorData` directly from a C-contiguous NumPy array (`f32`, `f16`, or `i8`).
    #[staticmethod]
    pub fn from_numpy(array: &Bound<'_, PyAny>) -> PyResult<Self> {
        let buf = crate::buffers::RawPyBuffer::get(array, false)?;
        let shape = buf.shape();
        let fmt = buf.format().to_str().unwrap_or("").to_owned();
        let item_size = buf.item_size();
        drop(buf);

        let code = fmt
            .strip_prefix(['=', '<', '@'])
            .unwrap_or(&fmt);
        match (code, item_size) {
            ("f", 4) => {
                let s = BorrowedSlice::<f32>::from_obj(array)?;
                let td = unsafe { TensorData::from_f32(shape, s.as_slice()) }
                    .map_err(map_cpu_ref_err)?;
                Ok(Self { inner: td })
            }
            ("e", 2) => {
                let s = borrow_f16_as_u16(array)?;
                let td = unsafe { TensorData::from_f16(shape, s.as_slice()) }
                    .map_err(map_cpu_ref_err)?;
                Ok(Self { inner: td })
            }
            ("b", 1) => {
                let s = BorrowedSlice::<i8>::from_obj(array)?;
                let td = unsafe { TensorData::from_i8(shape, s.as_slice()) }
                    .map_err(map_cpu_ref_err)?;
                Ok(Self { inner: td })
            }
            _ => Err(PyTypeError::new_err(format!(
                "TensorData.from_numpy supports float32, float16, int8; got format={fmt:?} item_size={item_size}"
            ))),
        }
    }

    #[staticmethod]
    pub fn from_f32(shape: Vec<usize>, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(s) = BorrowedSlice::<f32>::from_obj(values) {
            let td = unsafe { TensorData::from_f32(shape, s.as_slice()) }.map_err(map_cpu_ref_err)?;
            return Ok(Self { inner: td });
        }
        let v: Vec<f32> = values.extract()?;
        TensorData::from_f32(shape, &v)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    #[staticmethod]
    pub fn scalar_f32(value: f32) -> Self {
        Self {
            inner: TensorData::scalar_f32(value),
        }
    }

    #[staticmethod]
    pub fn from_f16(shape: Vec<usize>, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(s) = BorrowedSlice::<u16>::from_obj(values) {
            let td = unsafe { TensorData::from_f16(shape, s.as_slice()) }.map_err(map_cpu_ref_err)?;
            return Ok(Self { inner: td });
        }
        let v: Vec<u16> = values.extract()?;
        TensorData::from_f16(shape, &v)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    #[staticmethod]
    pub fn from_f32_as_f16(shape: Vec<usize>, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(s) = BorrowedSlice::<f32>::from_obj(values) {
            let td = unsafe { TensorData::from_f32_as_f16(shape, s.as_slice()) }
                .map_err(map_cpu_ref_err)?;
            return Ok(Self { inner: td });
        }
        let v: Vec<f32> = values.extract()?;
        TensorData::from_f32_as_f16(shape, &v)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    #[staticmethod]
    pub fn from_i8(shape: Vec<usize>, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(s) = BorrowedSlice::<i8>::from_obj(values) {
            let td = unsafe { TensorData::from_i8(shape, s.as_slice()) }.map_err(map_cpu_ref_err)?;
            return Ok(Self { inner: td });
        }
        let v: Vec<i8> = values.extract()?;
        TensorData::from_i8(shape, &v)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    #[staticmethod]
    pub fn quantize_q4(
        shape: Vec<usize>,
        values: &Bound<'_, PyAny>,
        group_size: usize,
    ) -> PyResult<Self> {
        if let Ok(s) = BorrowedSlice::<f32>::from_obj(values) {
            let td = unsafe { TensorData::quantize_q4(shape, s.as_slice(), group_size) }
                .map_err(map_cpu_ref_err)?;
            return Ok(Self { inner: td });
        }
        let v: Vec<f32> = values.extract()?;
        TensorData::quantize_q4(shape, &v, group_size)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    #[staticmethod]
    pub fn from_raw(meta: PyTensorMeta, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let b = BorrowedBytes::from_obj(data)?;
        let bytes = unsafe { b.as_slice() }.to_vec();
        TensorData::from_raw(meta.inner, bytes)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    #[getter]
    pub fn meta(&self) -> PyTensorMeta {
        PyTensorMeta::from(self.inner.meta().clone())
    }

    #[getter]
    pub fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }

    #[getter]
    pub fn dtype(&self) -> PyDType {
        PyDType::from_rust(self.inner.dtype())
    }

    pub fn as_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.inner.as_bytes())
    }

    pub fn to_f32_list(&self) -> Vec<f32> {
        self.inner.to_f32_vec()
    }

    pub fn to_f32_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let vals = self.inner.to_f32_vec();
        let arr = alloc_numpy_array(py, self.inner.shape(), "float32")?;
        let out = BorrowedMutBytes::from_obj(&arr)?;
        let bytes_len = vals.len() * 4;
        if bytes_len > 0 {
            let src = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, bytes_len) };
            let dst = unsafe { std::slice::from_raw_parts_mut(out.send_mut_ptr().0, bytes_len) };
            dst.copy_from_slice(src);
        }
        drop(out);
        Ok(arr)
    }

    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let np_name = match self.inner.dtype() {
            DType::F32 => "float32",
            DType::F16 => "float16",
            DType::I8 => "int8",
            DType::Q4Block { .. } => {
                return Err(PyTypeError::new_err(
                    "Q4Block TensorData cannot convert directly to NumPy; use to_f32_numpy() or as_bytes()",
                ))
            }
        };
        if !self.inner.meta().is_contiguous() || self.inner.meta().offset != 0 {
            let c = self.inner.cast(self.inner.dtype()).map_err(map_cpu_ref_err)?;
            return PyTensorData::from(c).to_numpy(py);
        }
        let arr = alloc_numpy_array(py, self.inner.shape(), np_name)?;
        let out = BorrowedMutBytes::from_obj(&arr)?;
        let nbytes = out.len();
        if nbytes > 0 {
            let dst = unsafe { std::slice::from_raw_parts_mut(out.send_mut_ptr().0, nbytes) };
            dst.copy_from_slice(&self.inner.as_bytes()[..nbytes]);
        }
        drop(out);
        Ok(arr)
    }

    pub fn cast(&self, target: &Bound<'_, PyAny>) -> PyResult<Self> {
        let dt = extract_ir_dtype(target)?;
        self.inner
            .cast(dt)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    pub fn reshape(&self, shape: Vec<usize>) -> PyResult<Self> {
        self.inner
            .reshape(shape)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    pub fn permute(&self, dims: Vec<usize>) -> PyResult<Self> {
        self.inner
            .permute(&dims)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    pub fn slice(&self, ranges: Vec<(usize, usize)>) -> PyResult<Self> {
        self.inner
            .slice(&ranges)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    pub fn broadcast_to(&self, shape: Vec<usize>) -> PyResult<Self> {
        self.inner
            .broadcast_to(shape)
            .map(PyTensorData::from)
            .map_err(map_cpu_ref_err)
    }

    pub fn shares_storage(&self, other: &PyTensorData) -> bool {
        self.inner.shares_storage(&other.inner)
    }

    pub fn __repr__(&self) -> String {
        format!("TensorData(meta={})", self.inner.meta())
    }
}

fn extract_tensor_data(obj: &Bound<'_, PyAny>) -> PyResult<TensorData> {
    if let Ok(td) = obj.extract::<PyRef<'_, PyTensorData>>() {
        return Ok(td.inner.clone());
    }
    Ok(PyTensorData::from_numpy(obj)?.inner)
}

#[pyclass(name = "CpuEvaluator")]
pub struct PyCpuEvaluator;

#[pymethods]
impl PyCpuEvaluator {
    #[staticmethod]
    pub fn eval(
        py: Python<'_>,
        graph: &PyGraph,
        feeds: &Bound<'_, PyDict>,
    ) -> PyResult<Vec<PyTensorData>> {
        let mut map: HashMap<NodeId, TensorData> = HashMap::with_capacity(feeds.len());
        for (k, v) in feeds.iter() {
            let id: PyNodeId = k.extract()?;
            map.insert(id.inner, extract_tensor_data(&v)?);
        }
        let g = graph.inner.clone();
        let outs = py.detach(move || CpuEvaluator::eval(&g, &map).map_err(map_cpu_ref_err))?;
        Ok(outs.into_iter().map(PyTensorData::from).collect())
    }

    #[staticmethod]
    pub fn eval_by_name(
        py: Python<'_>,
        graph: &PyGraph,
        feeds: &Bound<'_, PyDict>,
    ) -> PyResult<Vec<PyTensorData>> {
        let mut map: HashMap<String, TensorData> = HashMap::with_capacity(feeds.len());
        for (k, v) in feeds.iter() {
            let name: String = k.extract()?;
            map.insert(name, extract_tensor_data(&v)?);
        }
        let g = graph.inner.clone();
        let outs = py.detach(move || CpuEvaluator::eval_by_name(&g, &map).map_err(map_cpu_ref_err))?;
        Ok(outs.into_iter().map(PyTensorData::from).collect())
    }

    #[staticmethod]
    pub fn eval_all(
        py: Python<'_>,
        graph: &PyGraph,
        feeds: &Bound<'_, PyDict>,
    ) -> PyResult<HashMap<PyNodeId, PyTensorData>> {
        let mut map: HashMap<NodeId, TensorData> = HashMap::with_capacity(feeds.len());
        for (k, v) in feeds.iter() {
            let id: PyNodeId = k.extract()?;
            map.insert(id.inner, extract_tensor_data(&v)?);
        }
        let g = graph.inner.clone();
        let all = py.detach(move || CpuEvaluator::eval_all(&g, &map).map_err(map_cpu_ref_err))?;
        Ok(all
            .into_iter()
            .map(|(k, v)| (PyNodeId::from(k), PyTensorData::from(v)))
            .collect())
    }

    #[staticmethod]
    pub fn eval_all_by_name(
        py: Python<'_>,
        graph: &PyGraph,
        feeds: &Bound<'_, PyDict>,
    ) -> PyResult<HashMap<PyNodeId, PyTensorData>> {
        let mut map: HashMap<String, TensorData> = HashMap::with_capacity(feeds.len());
        for (k, v) in feeds.iter() {
            let name: String = k.extract()?;
            map.insert(name, extract_tensor_data(&v)?);
        }
        let g = graph.inner.clone();
        let all =
            py.detach(move || CpuEvaluator::eval_all_by_name(&g, &map).map_err(map_cpu_ref_err))?;
        Ok(all
            .into_iter()
            .map(|(k, v)| (PyNodeId::from(k), PyTensorData::from(v)))
            .collect())
    }
}

#[pyclass(name = "ErrorStats", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyErrorStats {
    pub inner: ErrorStats,
    #[pyo3(get)]
    pub max_abs_err: f32,
    #[pyo3(get)]
    pub max_rel_err: f32,
    #[pyo3(get)]
    pub rmse: f32,
    #[pyo3(get)]
    pub max_abs_idx: usize,
    #[pyo3(get)]
    pub max_rel_idx: usize,
    #[pyo3(get)]
    pub num_elements: usize,
    #[pyo3(get)]
    pub has_nan_or_inf_mismatch: bool,
}

impl From<ErrorStats> for PyErrorStats {
    fn from(s: ErrorStats) -> Self {
        Self {
            inner: s,
            max_abs_err: s.max_abs_err,
            max_rel_err: s.max_rel_err,
            rmse: s.rmse,
            max_abs_idx: s.max_abs_idx,
            max_rel_idx: s.max_rel_idx,
            num_elements: s.num_elements,
            has_nan_or_inf_mismatch: s.has_nan_or_inf_mismatch,
        }
    }
}

#[pymethods]
impl PyErrorStats {
    pub fn within_tol(&self, abs_tol: f32, rel_tol: f32) -> bool {
        self.inner.within_tol(abs_tol, rel_tol)
    }

    pub fn __repr__(&self) -> String {
        format!(
            "ErrorStats(max_abs={:.3e}, max_rel={:.3e}, rmse={:.3e}, n={}, nan_inf={})",
            self.max_abs_err,
            self.max_rel_err,
            self.rmse,
            self.num_elements,
            self.has_nan_or_inf_mismatch
        )
    }
}

fn with_f32_slice<R>(
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f32]) -> PyResult<R>,
) -> PyResult<R> {
    if let Ok(s) = BorrowedSlice::<f32>::from_obj(obj) {
        return f(unsafe { s.as_slice() });
    }
    let v: Vec<f32> = obj.extract()?;
    f(&v)
}

#[pyfunction(name = "compare_f32")]
pub fn py_compare_f32(
    actual: &Bound<'_, PyAny>,
    expected: &Bound<'_, PyAny>,
) -> PyResult<PyErrorStats> {
    with_f32_slice(actual, |a| {
        with_f32_slice(expected, |e| {
            if a.len() != e.len() {
                return Err(PyValueError::new_err(format!(
                    "compare_f32 length mismatch: actual {} vs expected {}",
                    a.len(),
                    e.len()
                )));
            }
            Ok(PyErrorStats::from(compare_f32(a, e)))
        })
    })
}

#[pyfunction(name = "allclose_f32")]
#[pyo3(signature = (actual, expected, rtol=1e-4, atol=1e-4))]
pub fn py_allclose_f32(
    actual: &Bound<'_, PyAny>,
    expected: &Bound<'_, PyAny>,
    rtol: f32,
    atol: f32,
) -> PyResult<bool> {
    with_f32_slice(actual, |a| {
        with_f32_slice(expected, |e| Ok(allclose_f32(a, e, rtol, atol)))
    })
}

#[pyfunction(name = "quantize_q4_bytes")]
pub fn py_quantize_q4_bytes<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    group_size: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = with_f32_slice(values, |v| quantize_q4_bytes(v, group_size).map_err(map_cpu_ref_err))?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction(name = "dequantize_q4_bytes")]
pub fn py_dequantize_q4_bytes<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    num_elements: usize,
    group_size: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let b = BorrowedBytes::from_obj(data)?;
    let vals = unsafe { dequantize_q4_bytes(b.as_slice(), num_elements, group_size) }
        .map_err(map_cpu_ref_err)?;
    let arr = alloc_numpy_array(py, &[num_elements], "float32")?;
    let out = BorrowedMutBytes::from_obj(&arr)?;
    if !vals.is_empty() {
        let src = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        let dst = unsafe { std::slice::from_raw_parts_mut(out.send_mut_ptr().0, vals.len() * 4) };
        dst.copy_from_slice(src);
    }
    drop(out);
    Ok(arr)
}

#[pyfunction(name = "f32_to_f16")]
pub fn py_f32_to_f16(val: f32) -> u16 {
    f32_to_f16(val)
}

#[pyfunction(name = "f16_to_f32")]
pub fn py_f16_to_f32(bits: u16) -> f32 {
    f16_to_f32(bits)
}

#[allow(dead_code)]
fn _ensure_tuple_and_meta(_: Option<&PyTuple>, _: Option<&TensorMeta>) -> PyResult<()> {
    let _ = map_ir_err;
    Ok(())
}

pub fn register_cpu_ref(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensorData>()?;
    m.add_class::<PyCpuEvaluator>()?;
    m.add_class::<PyErrorStats>()?;
    m.add_function(wrap_pyfunction!(py_compare_f32, m)?)?;
    m.add_function(wrap_pyfunction!(py_allclose_f32, m)?)?;
    m.add_function(wrap_pyfunction!(py_quantize_q4_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequantize_q4_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_f32_to_f16, m)?)?;
    m.add_function(wrap_pyfunction!(py_f16_to_f32, m)?)?;
    Ok(())
}
