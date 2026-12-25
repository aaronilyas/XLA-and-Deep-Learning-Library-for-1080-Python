use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyRuntimeError};
use pyo3::prelude::*;

use xla_codegen::CodegenError;
use xla_cpu_ref::CpuRefError;
use xla_ir::IrError;
use xla_runtime::RuntimeError;

create_exception!(xla1080._core, XlaError, PyException, "Base exception for xla1080 errors.");
create_exception!(
    xla1080._core,
    XlaRuntimeError,
    XlaError,
    "CUDA driver, VRAM arena, stream, event, pinned memory, or PTX JIT error."
);
create_exception!(
    xla1080._core,
    XlaIrError,
    XlaError,
    "Static DAG IR construction, shape/dtype validation, autograd, or remat error."
);
create_exception!(
    xla1080._core,
    XlaCodegenError,
    XlaError,
    "PTX kernel generation, compilation, or launch argument error."
);
create_exception!(
    xla1080._core,
    XlaCheckpointError,
    XlaError,
    "Checkpoint, GGUF, Safetensors, or host I/O error."
);

pub fn register_exceptions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("XlaError", py.get_type::<XlaError>())?;
    m.add("XlaRuntimeError", py.get_type::<XlaRuntimeError>())?;
    m.add("XlaIrError", py.get_type::<XlaIrError>())?;
    m.add("XlaCodegenError", py.get_type::<XlaCodegenError>())?;
    m.add("XlaCheckpointError", py.get_type::<XlaCheckpointError>())?;
    Ok(())
}

#[inline]
pub fn map_runtime_err(err: RuntimeError) -> PyErr {
    XlaRuntimeError::new_err(err.to_string())
}

#[inline]
pub fn map_ir_err(err: IrError) -> PyErr {
    XlaIrError::new_err(err.to_string())
}

#[inline]
pub fn map_codegen_err(err: CodegenError) -> PyErr {
    match err {
        CodegenError::Runtime(e) => map_runtime_err(e),
        CodegenError::Ir(e) => map_ir_err(e),
        CodegenError::Checkpoint(msg) => XlaCheckpointError::new_err(msg),
        CodegenError::Export(msg) => XlaCheckpointError::new_err(msg),
        CodegenError::Io(e) => XlaCheckpointError::new_err(e.to_string()),
        other => XlaCodegenError::new_err(other.to_string()),
    }
}

#[inline]
pub fn map_cpu_ref_err(err: CpuRefError) -> PyErr {
    match err {
        CpuRefError::Ir(e) => map_ir_err(e),
        other => XlaError::new_err(other.to_string()),
    }
}

#[inline]
pub fn map_lock_err<T>(_: T) -> PyErr {
    PyRuntimeError::new_err("internal lock poisoned")
}
