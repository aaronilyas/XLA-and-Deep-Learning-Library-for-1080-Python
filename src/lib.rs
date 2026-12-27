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

/// Compile-time verification that every `#[pyclass]` exported by `xla1080._core` is
/// `Send + Sync`, upholding free-threaded Python (`gil_used = false`) safety.
#[allow(dead_code)]
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    // buffers
    assert_send_sync::<buffers::PyDeviceBuffer>();
    assert_send_sync::<buffers::PyAsyncTransfer>();
    // runtime
    assert_send_sync::<runtime::PyStreamKind>();
    assert_send_sync::<runtime::PyDeviceProps>();
    assert_send_sync::<runtime::PyGpuStream>();
    assert_send_sync::<runtime::PyGpuEvent>();
    assert_send_sync::<runtime::PyTimingEvent>();
    assert_send_sync::<runtime::PyDeviceContext>();
    assert_send_sync::<runtime::PyVramArena>();
    assert_send_sync::<runtime::PyRegionKind>();
    assert_send_sync::<runtime::PyThreeRegionSpec>();
    assert_send_sync::<runtime::PyThreeRegionArena>();
    assert_send_sync::<runtime::PyPinnedBuffer>();
    assert_send_sync::<runtime::PyPinnedPoolStats>();
    assert_send_sync::<runtime::PyPooledPinnedBuffer>();
    assert_send_sync::<runtime::PyPinnedBufferPool>();
    assert_send_sync::<runtime::PyJitStats>();
    assert_send_sync::<runtime::PyPtxModule>();
    assert_send_sync::<runtime::PyPtxKernel>();
    // ir
    assert_send_sync::<ir::PyDType>();
    assert_send_sync::<ir::PyQ4Layout>();
    assert_send_sync::<ir::PyTensorMeta>();
    assert_send_sync::<ir::PyNodeId>();
    assert_send_sync::<ir::PyGemmEpilogue>();
    assert_send_sync::<ir::PyGraphBuilder>();
    assert_send_sync::<ir::PyGraph>();
    assert_send_sync::<ir::PyDceResult>();
    assert_send_sync::<ir::PyAutogradMode>();
    assert_send_sync::<ir::PyDecoupleStrategy>();
    assert_send_sync::<ir::PySeedGrad>();
    assert_send_sync::<ir::PyAutogradConfig>();
    assert_send_sync::<ir::PySavedTensorSpec>();
    assert_send_sync::<ir::PyBridgeGradSpec>();
    assert_send_sync::<ir::PyGradOutputSpec>();
    assert_send_sync::<ir::PyAutogradGraphs>();
    assert_send_sync::<ir::PyVramBreakdown>();
    assert_send_sync::<ir::PyRematConfig>();
    assert_send_sync::<ir::PyRematDecision>();
    assert_send_sync::<ir::PyRematResult>();
    // cpu_ref
    assert_send_sync::<cpu_ref::PyTensorData>();
    assert_send_sync::<cpu_ref::PyCpuEvaluator>();
    assert_send_sync::<cpu_ref::PyErrorStats>();
    // codegen
    assert_send_sync::<codegen::PyTargetArch>();
    assert_send_sync::<codegen::PyEpilogueKind>();
    assert_send_sync::<codegen::PyOccupancyInfo>();
    assert_send_sync::<codegen::PyCompiledKernelStat>();
    assert_send_sync::<codegen::PyFusedMemoryPlan>();
    assert_send_sync::<codegen::PyCompiledGraph>();
    assert_send_sync::<codegen::PyTrainingPlanConfig>();
    assert_send_sync::<codegen::PyPlannedTrainingStats>();
    assert_send_sync::<codegen::PyPlannedTrainingStep>();
    // kernels
    assert_send_sync::<kernels::PyGemmF32Variant>();
    assert_send_sync::<kernels::PyGemmF32Config>();
    assert_send_sync::<kernels::PyGemmF32Kernel>();
    assert_send_sync::<kernels::PyGemmQ4Variant>();
    assert_send_sync::<kernels::PyGemmQ4Config>();
    assert_send_sync::<kernels::PyGemmQ4Kernel>();
    assert_send_sync::<kernels::PyFlashAttnLayout>();
    assert_send_sync::<kernels::PyFlashAttnConfig>();
    assert_send_sync::<kernels::PyFlashAttnQkvStrides>();
    assert_send_sync::<kernels::PyFlashAttnFwdKernel>();
    assert_send_sync::<kernels::PyFlashAttnBwdKernel>();
    assert_send_sync::<kernels::PyAdamWParams>();
    assert_send_sync::<kernels::PyAdamWF32Kernel>();
    assert_send_sync::<kernels::PyAdamWQ4Config>();
    assert_send_sync::<kernels::PyAdamWQ4StochasticKernel>();
    assert_send_sync::<kernels::PyOptimizerKind>();
    assert_send_sync::<kernels::PyQuantStateLayout>();
    assert_send_sync::<kernels::PyAdamW8BitF32Kernel>();
    assert_send_sync::<kernels::PyAdamW8BitQ4Kernel>();
    assert_send_sync::<kernels::PyAdamW4BitF32Kernel>();
    assert_send_sync::<kernels::PyAdamW4BitQ4Kernel>();
    assert_send_sync::<kernels::PyAdafactor2DLayout>();
    assert_send_sync::<kernels::PyAdafactorF32VectorKernel>();
    assert_send_sync::<kernels::PyAdafactorFactors2DKernel>();
    assert_send_sync::<kernels::PyAdafactorF32MatrixKernel>();
    assert_send_sync::<kernels::PyAdafactorQ4Kernel>();
    assert_send_sync::<kernels::PyEmbeddingFwdQ4Kernel>();
    assert_send_sync::<kernels::PyEmbeddingFwdQ4F16Kernel>();
    // interop
    assert_send_sync::<interop::PyTransformerTensorRole>();
    assert_send_sync::<interop::PyTransformerTensorDesc>();
    assert_send_sync::<interop::PyCheckpointMode>();
    assert_send_sync::<interop::PyCheckpointArchConfig>();
    assert_send_sync::<interop::PyTrainingCheckpointMeta>();
    assert_send_sync::<interop::PyCheckpointTensorEntry>();
    assert_send_sync::<interop::PyCheckpointHeader>();
    assert_send_sync::<interop::PyLoadCheckpointOptions>();
    assert_send_sync::<interop::PyLoadedCheckpoint>();
    assert_send_sync::<interop::PyGgufExportDType>();
    assert_send_sync::<interop::PyGgufTokenizerMeta>();
    assert_send_sync::<interop::PyGgufExportOptions>();
    assert_send_sync::<interop::PyGgufTensorInfo>();
    assert_send_sync::<interop::PyGgufFileInfo>();
    assert_send_sync::<interop::PySafetensorsDType>();
    assert_send_sync::<interop::PySafetensorsExportOptions>();
    assert_send_sync::<interop::PySafetensorsTensorInfo>();
    assert_send_sync::<interop::PySafetensorsHeader>();
    // transformer
    assert_send_sync::<transformer::PyRematPolicy>();
    assert_send_sync::<transformer::PyTransformer4BitConfig>();
    assert_send_sync::<transformer::PyTransformerVramStats>();
    assert_send_sync::<transformer::PyTransformerMemoryStats>();
    assert_send_sync::<transformer::PyStepProfile>();
    assert_send_sync::<transformer::PyTransformerKernelStat>();
    assert_send_sync::<transformer::PyWeightedStepResult>();
    assert_send_sync::<transformer::PyEvalLogprobsResult>();
    assert_send_sync::<transformer::PyApplyGradsResult>();
    assert_send_sync::<transformer::PyGenerateConfig>();
    assert_send_sync::<transformer::PyGenerateBatchResult>();
    assert_send_sync::<transformer::PyTransformer4BitEngine>();
    assert_send_sync::<transformer::PySampleConfig>();
    assert_send_sync::<transformer::PyPrefillStats>();
    assert_send_sync::<transformer::PyDecodeStepOutput>();
    assert_send_sync::<transformer::PyDecodeSession>();
};

#[pymodule(gil_used = false)]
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
