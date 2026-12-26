use std::collections::HashMap;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use xla_codegen::{
    compute_occupancy, CompiledGraph, CompiledKernelStat, EpilogueKind, FusedMemoryPlan,
    OccupancyInfo, PlannedTrainingStats, PlannedTrainingStep, TargetArch, TrainingPlanConfig,
};
use xla_ir::{DType, NodeId, Op, TensorMeta};
use xla_runtime::{BufferSlice, DeviceContext, StreamKind, DEFAULT_ALIGN};

use crate::buffers::{ArenaBacking, BorrowedBytes, BufferDType, PyDeviceBuffer};
use crate::error::{map_codegen_err, map_lock_err, XlaRuntimeError};
use crate::ir::{
    PyAutogradConfig, PyAutogradGraphs, PyDType, PyGraph, PyNodeId, PyRematResult,
};
use crate::runtime::{PyDeviceContext, PyDeviceProps, PyGpuStream, PyJitStats, PyVramArena};

// ============================================================================
// TargetArch, EpilogueKind, OccupancyInfo
// ============================================================================

#[pyclass(name = "TargetArch", eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyTargetArch {
    Sm61 = 0,
    Sm52 = 1,
}

impl PyTargetArch {
    pub fn to_rust(self) -> TargetArch {
        match self {
            PyTargetArch::Sm61 => TargetArch::Sm61,
            PyTargetArch::Sm52 => TargetArch::Sm52,
        }
    }

    pub fn from_rust(a: TargetArch) -> Self {
        match a {
            TargetArch::Sm61 => PyTargetArch::Sm61,
            TargetArch::Sm52 => PyTargetArch::Sm52,
        }
    }
}

#[pymethods]
impl PyTargetArch {
    #[getter]
    pub fn ptx_target(&self) -> &'static str {
        self.to_rust().ptx_target()
    }

    #[staticmethod]
    pub fn from_device_props(props: &PyDeviceProps) -> Self {
        match (props.compute_major, props.compute_minor) {
            (5, _) => PyTargetArch::Sm52,
            _ => PyTargetArch::Sm61,
        }
    }

    pub fn max_smem_per_block(&self) -> u32 {
        self.to_rust().max_smem_per_block()
    }

    pub fn max_smem_per_sm(&self) -> u32 {
        self.to_rust().max_smem_per_sm()
    }

    pub fn max_warps_per_sm(&self) -> u32 {
        self.to_rust().max_warps_per_sm()
    }

    pub fn max_blocks_per_sm(&self) -> u32 {
        self.to_rust().max_blocks_per_sm()
    }

    pub fn max_regs_per_sm(&self) -> u32 {
        self.to_rust().max_regs_per_sm()
    }

    pub fn warp_schedulers_per_sm(&self) -> u32 {
        self.to_rust().warp_schedulers_per_sm()
    }

    pub fn __str__(&self) -> &'static str {
        self.ptx_target()
    }
}

pub fn extract_target_arch(obj: Option<&Bound<'_, PyAny>>, ctx: &DeviceContext) -> PyResult<TargetArch> {
    let Some(o) = obj else {
        return Ok(TargetArch::from_device_props(ctx.props()));
    };
    if let Ok(a) = o.extract::<PyTargetArch>() {
        return Ok(a.to_rust());
    }
    if let Ok(s) = o.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "sm_61" | "sm61" | "pascal" => Ok(TargetArch::Sm61),
            "sm_52" | "sm52" | "maxwell" => Ok(TargetArch::Sm52),
            other => Err(PyValueError::new_err(format!("unsupported TargetArch: {other:?}"))),
        };
    }
    Err(PyTypeError::new_err("expected TargetArch or 'sm_61'/'sm_52'"))
}

#[pyclass(name = "EpilogueKind", frozen, eq, hash, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyEpilogueKind {
    pub inner: EpilogueKind,
}

impl From<EpilogueKind> for PyEpilogueKind {
    fn from(inner: EpilogueKind) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEpilogueKind {
    #[classattr]
    #[allow(non_snake_case)]
    pub fn NONE() -> Self {
        Self {
            inner: EpilogueKind::None,
        }
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn BIAS() -> Self {
        Self {
            inner: EpilogueKind::Bias,
        }
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn Bias() -> Self {
        Self::BIAS()
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn SILU() -> Self {
        Self {
            inner: EpilogueKind::SiLU,
        }
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn SiLU() -> Self {
        Self::SILU()
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn BIAS_SILU() -> Self {
        Self {
            inner: EpilogueKind::BiasSiLU,
        }
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn BiasSiLU() -> Self {
        Self::BIAS_SILU()
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn CAST_F16() -> Self {
        Self {
            inner: EpilogueKind::CastF16,
        }
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn CastF16() -> Self {
        Self::CAST_F16()
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn CAST_I8() -> Self {
        Self {
            inner: EpilogueKind::CastI8,
        }
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn CastI8() -> Self {
        Self::CAST_I8()
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn BIAS_CAST_F16() -> Self {
        Self {
            inner: EpilogueKind::BiasCastF16,
        }
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn BiasCastF16() -> Self {
        Self::BIAS_CAST_F16()
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn BIAS_CAST_I8() -> Self {
        Self {
            inner: EpilogueKind::BiasCastI8,
        }
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn BiasCastI8() -> Self {
        Self::BIAS_CAST_I8()
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn ACCUMULATE() -> Self {
        Self {
            inner: EpilogueKind::Accumulate,
        }
    }
    #[classattr]
    #[allow(non_snake_case)]
    pub fn Accumulate() -> Self {
        Self::ACCUMULATE()
    }

    #[getter]
    pub fn has_bias(&self) -> bool {
        self.inner.has_bias()
    }

    #[getter]
    pub fn has_silu(&self) -> bool {
        self.inner.has_silu()
    }

    #[getter]
    pub fn output_dtype(&self) -> PyDType {
        PyDType::from_rust(self.inner.output_dtype())
    }

    #[getter]
    pub fn output_elem_bytes(&self) -> usize {
        self.inner.output_elem_bytes()
    }

    #[getter]
    pub fn symbol_suffix(&self) -> &'static str {
        self.inner.symbol_suffix()
    }

    pub fn __repr__(&self) -> String {
        format!("EpilogueKind({})", self.inner.symbol_suffix())
    }
}

#[pyclass(name = "OccupancyInfo", from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyOccupancyInfo {
    #[pyo3(get)]
    pub active_blocks_per_sm: u32,
    #[pyo3(get)]
    pub active_warps_per_sm: u32,
    #[pyo3(get)]
    pub max_warps_per_sm: u32,
    #[pyo3(get)]
    pub occupancy: f64,
    #[pyo3(get)]
    pub blocks_by_threads: u32,
    #[pyo3(get)]
    pub blocks_by_regs: u32,
    #[pyo3(get)]
    pub blocks_by_smem: u32,
}

impl From<OccupancyInfo> for PyOccupancyInfo {
    fn from(o: OccupancyInfo) -> Self {
        Self {
            active_blocks_per_sm: o.active_blocks_per_sm,
            active_warps_per_sm: o.active_warps_per_sm,
            max_warps_per_sm: o.max_warps_per_sm,
            occupancy: o.occupancy,
            blocks_by_threads: o.blocks_by_threads,
            blocks_by_regs: o.blocks_by_regs,
            blocks_by_smem: o.blocks_by_smem,
        }
    }
}

#[pymethods]
impl PyOccupancyInfo {
    pub fn percent(&self) -> f64 {
        self.occupancy * 100.0
    }

    pub fn __repr__(&self) -> String {
        format!(
            "OccupancyInfo(blocks/sm={}, warps/sm={}/{}, occ={:.1}%)",
            self.active_blocks_per_sm,
            self.active_warps_per_sm,
            self.max_warps_per_sm,
            self.percent()
        )
    }
}

#[pyfunction(name = "compute_occupancy")]
pub fn py_compute_occupancy(
    arch: PyTargetArch,
    threads_per_block: u32,
    regs_per_thread: u32,
    smem_bytes_per_block: u32,
) -> PyOccupancyInfo {
    PyOccupancyInfo::from(compute_occupancy(
        arch.to_rust(),
        threads_per_block,
        regs_per_thread,
        smem_bytes_per_block,
    ))
}

#[pyclass(name = "CompiledKernelStat", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyCompiledKernelStat {
    #[pyo3(get)]
    pub stage_idx: usize,
    #[pyo3(get)]
    pub kind: String,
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

impl From<&CompiledKernelStat> for PyCompiledKernelStat {
    fn from(s: &CompiledKernelStat) -> Self {
        Self {
            stage_idx: s.stage_idx,
            kind: s.kind.to_string(),
            name: s.name.clone(),
            jit_stats: PyJitStats::from(&s.jit_stats),
            occupancy: s.occupancy.map(PyOccupancyInfo::from),
            threads_per_block: s.threads_per_block,
            smem_bytes: s.smem_bytes,
        }
    }
}

#[pyclass(name = "FusedMemoryPlan", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyFusedMemoryPlan {
    pub inner: FusedMemoryPlan,
}

#[pymethods]
impl PyFusedMemoryPlan {
    #[getter]
    pub fn transient_bytes(&self) -> usize {
        self.inner.transient_bytes
    }

    #[getter]
    pub fn naive_bytes(&self) -> usize {
        self.inner.naive_bytes
    }

    #[getter]
    pub fn peak_live_bytes(&self) -> usize {
        self.inner.peak_live_bytes
    }

    #[getter]
    pub fn num_inplace_aliases(&self) -> usize {
        self.inner.active_inplace_aliases.len()
    }

    pub fn verify(&self) -> PyResult<()> {
        self.inner.verify().map_err(map_codegen_err)
    }

    pub fn __repr__(&self) -> String {
        format!(
            "FusedMemoryPlan(transient={}, naive={}, peak_live={}, inplace={})",
            self.inner.transient_bytes,
            self.inner.naive_bytes,
            self.inner.peak_live_bytes,
            self.inner.active_inplace_aliases.len()
        )
    }
}

// ============================================================================
// CompiledGraph
// ============================================================================

#[pyclass(name = "CompiledGraph")]
pub struct PyCompiledGraph {
    inner: Arc<CompiledGraph>,
    metas: Vec<TensorMeta>,
    name_to_id: HashMap<String, NodeId>,
    outputs: Vec<NodeId>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

impl PyCompiledGraph {
    fn resolve_feeds(
        &self,
        arena_backing: &ArenaBacking,
        feeds: &Bound<'_, PyDict>,
    ) -> PyResult<(HashMap<NodeId, BufferSlice>, Vec<ArenaBacking>)> {
        let mut out = HashMap::with_capacity(feeds.len());
        let mut keep = Vec::with_capacity(feeds.len());
        for (k, v) in feeds.iter() {
            let nid = if let Ok(id) = k.extract::<PyNodeId>() {
                id.inner
            } else if let Ok(name) = k.extract::<String>() {
                *self.name_to_id.get(&name).ok_or_else(|| {
                    PyValueError::new_err(format!("unknown input/parameter name {name:?}"))
                })?
            } else {
                return Err(PyTypeError::new_err("feed keys must be NodeId or str"));
            };
            let buf: PyRef<'_, PyDeviceBuffer> = v.extract()?;
            buf.ensure_same_arena(arena_backing, "CompiledGraph feed")?;
            out.insert(nid, buf.slice());
            keep.push(buf.backing().clone());
        }
        Ok((out, keep))
    }

    fn wrap_slice(
        &self,
        backing: &ArenaBacking,
        id: NodeId,
        slice: BufferSlice,
    ) -> PyResult<PyDeviceBuffer> {
        let meta = self.metas.get(id.0);
        if let Some(m) = meta {
            PyDeviceBuffer::new(
                backing.clone(),
                slice,
                m.shape.clone(),
                BufferDType::from_ir_dtype(m.dtype),
                Arc::clone(&self.ctx),
            )
        } else {
            PyDeviceBuffer::from_raw_slice(backing.clone(), slice, Arc::clone(&self.ctx))
        }
    }
}

#[pymethods]
impl PyCompiledGraph {
    #[staticmethod]
    #[pyo3(signature = (ctx, graph, arch=None))]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        graph: &PyGraph,
        arch: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target = extract_target_arch(arch, &ctx.inner)?;
        let g = graph.inner.clone();
        let inner_ctx = Arc::clone(&ctx.inner);
        let compiled = py.detach(move || {
            CompiledGraph::compile(&inner_ctx, &g, target).map_err(map_codegen_err)
        })?;
        let metas: Vec<TensorMeta> = graph.inner.nodes().iter().map(|n| n.meta.clone()).collect();
        let mut name_to_id = HashMap::new();
        for node in graph.inner.nodes() {
            if let Op::Input { name } | Op::Parameter { name, .. } = &node.op {
                name_to_id.insert(name.clone(), node.id);
            }
        }
        let outputs = graph.inner.outputs().to_vec();
        Ok(Self {
            inner: Arc::new(compiled),
            metas,
            name_to_id,
            outputs,
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn num_kernels(&self) -> usize {
        self.inner.plan().num_kernels()
    }

    pub fn kernel_stats(&self) -> Vec<PyCompiledKernelStat> {
        self.inner
            .kernel_stats()
            .iter()
            .map(PyCompiledKernelStat::from)
            .collect()
    }

    #[pyo3(signature = (align=DEFAULT_ALIGN))]
    pub fn plan_memory(&self, align: usize) -> PyResult<PyFusedMemoryPlan> {
        self.inner
            .plan_memory(align)
            .map(|inner| PyFusedMemoryPlan { inner })
            .map_err(map_codegen_err)
    }

    #[pyo3(signature = (arena, feeds, stream=None))]
    pub fn execute(
        &self,
        py: Python<'_>,
        arena: &PyVramArena,
        feeds: &Bound<'_, PyDict>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<HashMap<PyNodeId, PyDeviceBuffer>> {
        let backing = arena.backing();
        let (feed_map, _keep) = self.resolve_feeds(&backing, feeds)?;
        let inner = Arc::clone(&self.inner);
        let arena_lock = Arc::clone(&arena.arena);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let raw_outs = py.detach(move || {
            let st = ctx.stream(target_stream);
            let mut guard = arena_lock.write().map_err(map_lock_err)?;
            inner
                .execute(&mut guard, st, &feed_map)
                .map_err(map_codegen_err)
        })?;
        let mut py_outs = HashMap::with_capacity(raw_outs.len());
        for (id, slice) in raw_outs {
            py_outs.insert(PyNodeId::from(id), self.wrap_slice(&backing, id, slice)?);
        }
        Ok(py_outs)
    }

    #[pyo3(signature = (arena, feeds, stream=None))]
    pub fn execute_outputs(
        &self,
        py: Python<'_>,
        arena: &PyVramArena,
        feeds: &Bound<'_, PyDict>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Vec<PyDeviceBuffer>> {
        let backing = arena.backing();
        let (feed_map, _keep) = self.resolve_feeds(&backing, feeds)?;
        let inner = Arc::clone(&self.inner);
        let arena_lock = Arc::clone(&arena.arena);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let raw_outs = py.detach(move || {
            let st = ctx.stream(target_stream);
            let mut guard = arena_lock.write().map_err(map_lock_err)?;
            inner
                .execute_outputs(&mut guard, st, &feed_map)
                .map_err(map_codegen_err)
        })?;
        let mut out = Vec::with_capacity(raw_outs.len());
        for (id, slice) in self.outputs.iter().zip(raw_outs) {
            out.push(self.wrap_slice(&backing, *id, slice)?);
        }
        Ok(out)
    }

    #[pyo3(signature = (scratch, memory_plan, feeds, external_output_targets=None, stream=None))]
    pub fn execute_planned(
        &self,
        py: Python<'_>,
        scratch: &PyDeviceBuffer,
        memory_plan: &PyFusedMemoryPlan,
        feeds: &Bound<'_, PyDict>,
        external_output_targets: Option<&Bound<'_, PyDict>>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<HashMap<PyNodeId, PyDeviceBuffer>> {
        let backing = scratch.backing().clone();
        let (feed_map, _keep) = self.resolve_feeds(&backing, feeds)?;
        let mut ext_map: HashMap<NodeId, BufferSlice> = HashMap::new();
        if let Some(ext) = external_output_targets {
            for (k, v) in ext.iter() {
                let id: PyNodeId = k.extract()?;
                let buf: PyRef<'_, PyDeviceBuffer> = v.extract()?;
                buf.ensure_same_arena(&backing, "execute_planned external target")?;
                ext_map.insert(id.inner, buf.slice());
            }
        }
        let inner = Arc::clone(&self.inner);
        let plan = memory_plan.inner.clone();
        let scratch_slice = scratch.slice();
        let backing_clone = backing.clone();
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let raw_outs = py.detach(move || {
            let st = ctx.stream(target_stream);
            backing_clone.with_arena(|arena| {
                inner
                    .execute_planned(arena, scratch_slice, &plan, st, &feed_map, &ext_map)
                    .map_err(map_codegen_err)
            })
        })?;
        let mut py_outs = HashMap::with_capacity(raw_outs.len());
        for (id, slice) in raw_outs {
            py_outs.insert(PyNodeId::from(id), self.wrap_slice(&backing, id, slice)?);
        }
        Ok(py_outs)
    }
}

// ============================================================================
// TrainingPlanConfig, PlannedTrainingStats, PlannedTrainingStep
// ============================================================================

#[pyclass(name = "TrainingPlanConfig", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyTrainingPlanConfig {
    pub inner: TrainingPlanConfig,
}

#[pymethods]
impl PyTrainingPlanConfig {
    #[new]
    #[pyo3(signature = (
        autograd,
        vram_budget_bytes,
        arch=None,
        num_activation_slots=1,
        extra_optimizer_bytes=0,
        include_adamw_states=false,
        remat_cheap_threshold_bytes_per_flop=None,
        align=DEFAULT_ALIGN
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        autograd: PyAutogradConfig,
        vram_budget_bytes: usize,
        arch: Option<&Bound<'_, PyAny>>,
        num_activation_slots: usize,
        extra_optimizer_bytes: usize,
        include_adamw_states: bool,
        remat_cheap_threshold_bytes_per_flop: Option<f64>,
        align: usize,
    ) -> PyResult<Self> {
        let target = match arch {
            Some(o) => {
                if let Ok(a) = o.extract::<PyTargetArch>() {
                    a.to_rust()
                } else if let Ok(s) = o.extract::<String>() {
                    match s.trim().to_ascii_lowercase().as_str() {
                        "sm_61" | "sm61" | "pascal" => TargetArch::Sm61,
                        "sm_52" | "sm52" | "maxwell" => TargetArch::Sm52,
                        other => {
                            return Err(PyValueError::new_err(format!(
                                "unsupported TargetArch: {other:?}"
                            )))
                        }
                    }
                } else {
                    return Err(PyTypeError::new_err(
                        "expected TargetArch or 'sm_61'/'sm_52'",
                    ));
                }
            }
            None => TargetArch::Sm61,
        };
        let cfg = TrainingPlanConfig::new(autograd.inner, vram_budget_bytes, target)
            .with_num_slots(num_activation_slots)
            .with_extra_optimizer_bytes(extra_optimizer_bytes)
            .with_adamw_states(include_adamw_states)
            .with_cheap_remat_threshold(remat_cheap_threshold_bytes_per_flop)
            .with_align(align);
        Ok(Self { inner: cfg })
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

    pub fn with_adamw_states(&self, include: bool) -> Self {
        Self {
            inner: self.inner.clone().with_adamw_states(include),
        }
    }

    pub fn with_cheap_remat_threshold(&self, threshold: Option<f64>) -> Self {
        Self {
            inner: self.inner.clone().with_cheap_remat_threshold(threshold),
        }
    }

    pub fn with_align(&self, align: usize) -> Self {
        Self {
            inner: self.inner.clone().with_align(align),
        }
    }
}

#[pyclass(name = "PlannedTrainingStats", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyPlannedTrainingStats {
    #[pyo3(get)]
    pub weights_bytes: usize,
    #[pyo3(get)]
    pub grad_acc_bytes: usize,
    #[pyo3(get)]
    pub optimizer_bytes: usize,
    #[pyo3(get)]
    pub slot_stride_bytes: usize,
    #[pyo3(get)]
    pub num_slots: usize,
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
    pub naive_total_bytes: usize,
    #[pyo3(get)]
    pub total_vram_bytes: usize,
    #[pyo3(get)]
    pub inplace_grad_acc_count: usize,
    #[pyo3(get)]
    pub remat_decisions_count: usize,
    #[pyo3(get)]
    pub recompute_flops: f64,
    #[pyo3(get)]
    pub forward_flops: f64,
    #[pyo3(get)]
    pub fwd_kernels: usize,
    #[pyo3(get)]
    pub dx_kernels: usize,
    #[pyo3(get)]
    pub dw_kernels: usize,
}

impl From<&PlannedTrainingStats> for PyPlannedTrainingStats {
    fn from(s: &PlannedTrainingStats) -> Self {
        Self {
            weights_bytes: s.weights_bytes,
            grad_acc_bytes: s.grad_acc_bytes,
            optimizer_bytes: s.optimizer_bytes,
            slot_stride_bytes: s.slot_stride_bytes,
            num_slots: s.num_slots,
            saved_total_bytes: s.saved_total_bytes,
            transient_fwd_bytes: s.transient_fwd_bytes,
            transient_dx_bytes: s.transient_dx_bytes,
            transient_dw_bytes: s.transient_dw_bytes,
            transient_peak_bytes: s.transient_peak_bytes,
            naive_total_bytes: s.naive_total_bytes,
            total_vram_bytes: s.total_vram_bytes,
            inplace_grad_acc_count: s.inplace_grad_acc_count,
            remat_decisions_count: s.remat_decisions_count,
            recompute_flops: s.recompute_flops,
            forward_flops: s.forward_flops,
            fwd_kernels: s.fwd_kernels,
            dx_kernels: s.dx_kernels,
            dw_kernels: s.dw_kernels,
        }
    }
}

#[pymethods]
impl PyPlannedTrainingStats {
    pub fn __repr__(&self) -> String {
        format!(
            "PlannedTrainingStats(total={} B, weights={} B, grad_acc={} B, saved={} B, transient={} B, remat={})",
            self.total_vram_bytes,
            self.weights_bytes,
            self.grad_acc_bytes,
            self.saved_total_bytes,
            self.transient_peak_bytes,
            self.remat_decisions_count
        )
    }
}

#[pyclass(name = "PlannedTrainingStep")]
pub struct PyPlannedTrainingStep {
    pub(crate) inner: Arc<PlannedTrainingStep>,
    param_metas: HashMap<String, TensorMeta>,
    input_metas: HashMap<String, TensorMeta>,
    output_metas: Vec<TensorMeta>,
    // MUST remain last for CUDA drop order safety.
    ctx: Arc<DeviceContext>,
}

impl PyPlannedTrainingStep {
    fn backing(&self) -> ArenaBacking {
        ArenaBacking::PlannedStep(Arc::clone(&self.inner))
    }

    fn make_buf(
        &self,
        slice: BufferSlice,
        meta: Option<&TensorMeta>,
    ) -> PyResult<PyDeviceBuffer> {
        match meta {
            Some(m) => PyDeviceBuffer::new(
                self.backing(),
                slice,
                m.shape.clone(),
                BufferDType::from_ir_dtype(m.dtype),
                Arc::clone(&self.ctx),
            ),
            None => PyDeviceBuffer::from_raw_slice(self.backing(), slice, Arc::clone(&self.ctx)),
        }
    }

    fn extract_path(obj: &Bound<'_, PyAny>) -> PyResult<String> {
        if let Ok(s) = obj.extract::<String>() {
            return Ok(s);
        }
        let os = obj.py().import("os")?;
        let fs: String = os.call_method1("fspath", (obj,))?.extract()?;
        Ok(fs)
    }
}

#[pymethods]
impl PyPlannedTrainingStep {
    #[staticmethod]
    pub fn compile(
        py: Python<'_>,
        ctx: &PyDeviceContext,
        forward: &PyGraph,
        config: PyTrainingPlanConfig,
    ) -> PyResult<Self> {
        let g = forward.inner.clone();
        let inner_ctx = Arc::clone(&ctx.inner);
        let step = py.detach(move || {
            PlannedTrainingStep::compile(&inner_ctx, &g, config.inner).map_err(map_codegen_err)
        })?;
        let mut param_metas = HashMap::new();
        let mut input_metas = HashMap::new();
        for node in forward.inner.nodes() {
            match &node.op {
                Op::Parameter { name, .. } => {
                    param_metas.insert(name.clone(), node.meta.clone());
                }
                Op::Input { name } => {
                    input_metas.insert(name.clone(), node.meta.clone());
                }
                _ => {}
            }
        }
        let output_metas: Vec<TensorMeta> = forward
            .inner
            .outputs()
            .iter()
            .map(|id| forward.inner.meta(*id).clone())
            .collect();
        Ok(Self {
            inner: Arc::new(step),
            param_metas,
            input_metas,
            output_metas,
            ctx: Arc::clone(&ctx.inner),
        })
    }

    #[getter]
    pub fn stats(&self) -> PyPlannedTrainingStats {
        PyPlannedTrainingStats::from(self.inner.stats())
    }

    #[getter]
    pub fn autograd(&self) -> PyAutogradGraphs {
        PyAutogradGraphs::from(self.inner.autograd().clone())
    }

    #[getter]
    pub fn remat_result(&self) -> PyRematResult {
        PyRematResult::from(self.inner.remat_result().clone())
    }

    pub fn param_names(&self) -> Vec<String> {
        self.inner
            .param_names()
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    pub fn param_buffer(&self, name: &str) -> PyResult<PyDeviceBuffer> {
        let slice = self
            .inner
            .param_slice(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown parameter {name:?}")))?;
        self.make_buf(slice, self.param_metas.get(name))
    }

    pub fn weight_grad_buffer(&self, name: &str) -> PyResult<Option<PyDeviceBuffer>> {
        let Some(slice) = self.inner.weight_grad_slice(name) else {
            return Ok(None);
        };
        let meta = self
            .inner
            .autograd()
            .weight_grads
            .iter()
            .find(|w| w.target_name == name)
            .map(|w| &w.meta);
        Ok(Some(self.make_buf(slice, meta)?))
    }

    pub fn optimizer_region(&self) -> PyResult<PyDeviceBuffer> {
        self.make_buf(self.inner.optimizer_region(), None)
    }

    pub fn slot_input_buffer(
        &self,
        slot_idx: usize,
        name: &str,
    ) -> PyResult<Option<PyDeviceBuffer>> {
        let opt = self
            .inner
            .slot_input_slice(slot_idx, name)
            .map_err(map_codegen_err)?;
        match opt {
            Some(s) => Ok(Some(self.make_buf(s, self.input_metas.get(name))?)),
            None => Ok(None),
        }
    }

    pub fn slot_saved_buffer(
        &self,
        slot_idx: usize,
        fwd_id: PyNodeId,
    ) -> PyResult<Option<PyDeviceBuffer>> {
        let opt = self
            .inner
            .slot_saved_slice(slot_idx, fwd_id.inner)
            .map_err(map_codegen_err)?;
        let meta = self
            .inner
            .autograd()
            .saved_tensors
            .iter()
            .find(|s| s.forward_id == fwd_id.inner)
            .map(|s| &s.meta);
        match opt {
            Some(s) => Ok(Some(self.make_buf(s, meta)?)),
            None => Ok(None),
        }
    }

    pub fn slot_bridge_buffer(
        &self,
        slot_idx: usize,
        fwd_id: PyNodeId,
    ) -> PyResult<Option<PyDeviceBuffer>> {
        let opt = self
            .inner
            .slot_bridge_slice(slot_idx, fwd_id.inner)
            .map_err(map_codegen_err)?;
        let meta = self
            .inner
            .autograd()
            .bridge_grads
            .iter()
            .find(|b| b.forward_node_id == fwd_id.inner)
            .map(|b| &b.meta);
        match opt {
            Some(s) => Ok(Some(self.make_buf(s, meta)?)),
            None => Ok(None),
        }
    }

    pub fn slot_seed_buffer(&self, slot_idx: usize) -> PyResult<Option<PyDeviceBuffer>> {
        let opt = self
            .inner
            .slot_seed_slice(slot_idx)
            .map_err(map_codegen_err)?;
        match opt {
            Some(s) => Ok(Some(self.make_buf(s, None)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (name, data, stream=None))]
    pub fn upload_parameter(
        &self,
        py: Python<'_>,
        name: &str,
        data: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let borrowed = BorrowedBytes::from_obj(data)?;
        let ptr = borrowed.send_ptr();
        let nbytes = borrowed.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_owned = name.to_string();
        py.detach(move || {
            let ptr = ptr;
            let st = ctx.stream(target_stream);
            let bytes = if nbytes == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.0, nbytes) }
            };
            inner
                .upload_parameter(&name_owned, bytes, st)
                .map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (name, stream=None))]
    pub fn download_parameter_bytes<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_owned = name.to_string();
        let data = py.detach(move || {
            let st = ctx.stream(target_stream);
            inner
                .download_parameter(&name_owned, st)
                .map_err(map_codegen_err)
        })?;
        Ok(PyBytes::new(py, &data))
    }

    #[pyo3(signature = (name, stream=None))]
    pub fn download_parameter<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let buf = self.param_buffer(name)?;
        if matches!(buf.buffer_dtype(), BufferDType::Q4Block { .. }) {
            return Ok(self.download_parameter_bytes(py, name, stream)?.into_any());
        }
        buf.to_numpy(py, stream)
    }

    #[pyo3(signature = (slot_idx, name, data, stream=None))]
    pub fn upload_input_to_slot(
        &self,
        py: Python<'_>,
        slot_idx: usize,
        name: &str,
        data: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyDeviceBuffer> {
        let borrowed = BorrowedBytes::from_obj(data)?;
        let ptr = borrowed.send_ptr();
        let nbytes = borrowed.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let name_owned = name.to_string();
        let slice = py.detach(move || {
            let ptr = ptr;
            let st = ctx.stream(target_stream);
            let bytes = if nbytes == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.0, nbytes) }
            };
            inner
                .upload_input_to_slot(slot_idx, &name_owned, bytes, st)
                .map_err(map_codegen_err)
        })?;
        self.make_buf(slice, self.input_metas.get(name))
    }

    #[pyo3(signature = (slot_idx, data, stream=None))]
    pub fn upload_seed_grad_to_slot(
        &self,
        py: Python<'_>,
        slot_idx: usize,
        data: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<PyDeviceBuffer> {
        let borrowed = BorrowedBytes::from_obj(data)?;
        let ptr = borrowed.send_ptr();
        let nbytes = borrowed.len();
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let slice = py.detach(move || {
            let ptr = ptr;
            let st = ctx.stream(target_stream);
            let bytes = if nbytes == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr.0, nbytes) }
            };
            inner
                .upload_seed_grad_to_slot(slot_idx, bytes, st)
                .map_err(map_codegen_err)
        })?;
        self.make_buf(slice, None)
    }

    #[pyo3(signature = (stream=None))]
    pub fn zero_weight_grads(&self, py: Python<'_>, stream: Option<&PyGpuStream>) -> PyResult<()> {
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let st = ctx.stream(target_stream);
            inner.zero_weight_grads(st).map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (slot_idx, inputs, stream=None))]
    pub fn run_forward(
        &self,
        py: Python<'_>,
        slot_idx: usize,
        inputs: &Bound<'_, PyDict>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Vec<PyDeviceBuffer>> {
        let mut inp_map: HashMap<String, BufferSlice> = HashMap::with_capacity(inputs.len());
        let mut keep = Vec::with_capacity(inputs.len());
        let backing = self.backing();
        for (k, v) in inputs.iter() {
            let name: String = k.extract()?;
            let buf: PyRef<'_, PyDeviceBuffer> = v.extract()?;
            buf.ensure_same_arena(&backing, "PlannedTrainingStep.run_forward")?;
            inp_map.insert(name, buf.slice());
            keep.push(buf.backing().clone());
        }
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let outs = py.detach(move || {
            let _ = &keep;
            let st = ctx.stream(target_stream);
            inner
                .run_forward(st, slot_idx, &inp_map)
                .map_err(map_codegen_err)
        })?;
        let mut res = Vec::with_capacity(outs.len());
        for (i, slice) in outs.into_iter().enumerate() {
            res.push(self.make_buf(slice, self.output_metas.get(i))?);
        }
        Ok(res)
    }

    #[pyo3(signature = (slot_idx, seed_grad=None, stream=None))]
    pub fn run_backward_input(
        &self,
        py: Python<'_>,
        slot_idx: usize,
        seed_grad: Option<&PyDeviceBuffer>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Vec<PyDeviceBuffer>> {
        let seed_slice = match seed_grad {
            Some(buf) => {
                buf.ensure_same_arena(&self.backing(), "run_backward_input seed_grad")?;
                Some(buf.slice())
            }
            None => None,
        };
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let outs = py.detach(move || {
            let st = ctx.stream(target_stream);
            inner
                .run_backward_input(st, slot_idx, seed_slice)
                .map_err(map_codegen_err)
        })?;
        let mut res = Vec::with_capacity(outs.len());
        for (spec, slice) in self
            .inner
            .autograd()
            .input_grads
            .iter()
            .zip(outs)
        {
            res.push(self.make_buf(slice, Some(&spec.meta))?);
        }
        Ok(res)
    }

    #[pyo3(signature = (slot_idx, seed_grad=None, stream=None))]
    pub fn run_backward_weight(
        &self,
        py: Python<'_>,
        slot_idx: usize,
        seed_grad: Option<&PyDeviceBuffer>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<Vec<PyDeviceBuffer>> {
        let seed_slice = match seed_grad {
            Some(buf) => {
                buf.ensure_same_arena(&self.backing(), "run_backward_weight seed_grad")?;
                Some(buf.slice())
            }
            None => None,
        };
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        let outs = py.detach(move || {
            let st = ctx.stream(target_stream);
            inner
                .run_backward_weight(st, slot_idx, seed_slice)
                .map_err(map_codegen_err)
        })?;
        let mut res = Vec::with_capacity(outs.len());
        for (spec, slice) in self
            .inner
            .autograd()
            .weight_grads
            .iter()
            .zip(outs)
        {
            res.push(self.make_buf(slice, Some(&spec.meta))?);
        }
        Ok(res)
    }

    #[pyo3(signature = (path, stream=None))]
    pub fn save_parameters(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let path_str = Self::extract_path(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let st = ctx.stream(target_stream);
            inner.save_parameters(&path_str, st).map_err(map_codegen_err)
        })
    }

    #[pyo3(signature = (path, stream=None))]
    pub fn load_parameters(
        &self,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        stream: Option<&PyGpuStream>,
    ) -> PyResult<()> {
        let path_str = Self::extract_path(path)?;
        let inner = Arc::clone(&self.inner);
        let ctx = Arc::clone(&self.ctx);
        let target_stream = stream.map_or(StreamKind::Compute, |s| s.kind_raw());
        py.detach(move || {
            let st = ctx.stream(target_stream);
            inner.load_parameters(&path_str, st).map_err(map_codegen_err)
        })
    }
}

#[allow(dead_code)]
fn _unused_types() {
    let _ = (DType::F32, XlaRuntimeError::new_err(""));
}

pub fn register_codegen(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTargetArch>()?;
    m.add_class::<PyEpilogueKind>()?;
    m.add_class::<PyOccupancyInfo>()?;
    m.add_class::<PyCompiledKernelStat>()?;
    m.add_class::<PyFusedMemoryPlan>()?;
    m.add_class::<PyCompiledGraph>()?;
    m.add_class::<PyTrainingPlanConfig>()?;
    m.add_class::<PyPlannedTrainingStats>()?;
    m.add_class::<PyPlannedTrainingStep>()?;
    m.add_function(wrap_pyfunction!(py_compute_occupancy, m)?)?;
    Ok(())
}
