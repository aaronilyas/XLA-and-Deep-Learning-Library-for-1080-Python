use pyo3::prelude::*;

mod buffers;
mod codegen;
mod cpu_ref;
mod error;
mod interop;
mod ir;
mod kernels;
mod runtime;
mod transformer;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    error::register_exceptions(m)?;
    runtime::register_runtime(m)?;
    ir::register_ir(m)?;
    cpu_ref::register_cpu_ref(m)?;
    codegen::register_codegen(m)?;
    kernels::register_kernels(m)?;
    interop::register_interop(m)?;
    transformer::register_transformer(m)?;
    Ok(())
}
