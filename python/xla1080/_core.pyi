"""Type stubs for the native `xla1080._core` extension."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, os.PathLike[str]]
DTypeLike = Union[DType, str, np.dtype[Any], type[np.generic]]
TargetArchLike = Union[TargetArch, str]

DEFAULT_ALIGN: int
MIN_BUCKET_BYTES: int
CHECKPOINT_VERSION: int
CHECKPOINT_VERSION_V1: int

def host_mem_available_bytes() -> Optional[int]: ...
def process_vm_hwm_bytes() -> Optional[int]: ...

class XlaError(Exception): ...
class XlaRuntimeError(XlaError): ...
class XlaIrError(XlaError): ...
class XlaCodegenError(XlaError): ...
class XlaCheckpointError(XlaError): ...

class StreamKind:
    Compute: StreamKind
    Tx: StreamKind
    Rx: StreamKind

class DeviceProps:
    ordinal: int
    name: str
    compute_major: int
    compute_minor: int
    total_vram_bytes: int
    sm_count: int
    warp_size: int
    max_threads_per_block: int
    max_smem_per_block: int
    max_smem_per_sm: int
    max_regs_per_block: int
    max_regs_per_sm: int
    async_engine_count: int
    sm_version: Tuple[int, int]
    target_arch: str

class GpuStream:
    kind: StreamKind
    def synchronize(self) -> None: ...
    def is_idle(self) -> bool: ...
    def wait_event(self, event: GpuEvent) -> None: ...
    def wait_timing_event(self, event: TimingEvent) -> None: ...

class GpuEvent:
    def __init__(self, ctx: DeviceContext) -> None: ...
    def record(self, stream: GpuStream) -> None: ...
    def stream_wait(self, stream: GpuStream) -> None: ...
    def is_complete(self) -> bool: ...
    def synchronize(self) -> None: ...

class TimingEvent:
    def __init__(self, ctx: DeviceContext) -> None: ...
    def record(self, stream: GpuStream) -> None: ...
    def stream_wait(self, stream: GpuStream) -> None: ...
    def is_complete(self) -> bool: ...
    def synchronize(self) -> None: ...
    @staticmethod
    def elapsed_ms(start: TimingEvent, end: TimingEvent) -> float: ...

class DeviceContext:
    props: DeviceProps
    ordinal: int
    target_arch: TargetArch
    def __init__(self, ordinal: int = 0) -> None: ...
    def bind_to_thread(self) -> None: ...
    def stream(self, kind: StreamKind) -> GpuStream: ...
    def compute_stream(self) -> GpuStream: ...
    def tx_stream(self) -> GpuStream: ...
    def rx_stream(self) -> GpuStream: ...
    def sync_stream(self, kind: StreamKind) -> None: ...
    def sync_all(self) -> None: ...
    def create_event(self) -> GpuEvent: ...
    def create_timing_event(self) -> TimingEvent: ...
    def mem_info(self) -> Tuple[int, int]: ...
    def default_arch(self) -> str: ...

class AsyncTransfer:
    event: GpuEvent
    def wait(self) -> None: ...
    def synchronize(self) -> None: ...
    def is_complete(self) -> bool: ...
    def stream_wait(self, stream: GpuStream) -> None: ...

class DeviceBuffer:
    shape: List[int]
    dtype: Union[DType, str]
    dtype_name: str
    nbytes: int
    offset: int
    numel: int
    device_ptr: int
    device_ordinal: int
    __cuda_array_interface__: Dict[str, Any]
    def subslice(self, rel_offset: int, len: int) -> DeviceBuffer: ...
    def reshape(self, shape: Sequence[int], dtype: Optional[DTypeLike] = None) -> DeviceBuffer: ...
    def as_raw_u8(self) -> DeviceBuffer: ...
    def copy_from_numpy(self, array: Any, stream: Optional[GpuStream] = None) -> None: ...
    def copy_from_bytes(self, data: Any, stream: Optional[GpuStream] = None) -> None: ...
    def to_numpy(self, stream: Optional[GpuStream] = None) -> np.ndarray[Any, Any]: ...
    def to_bytes(self, stream: Optional[GpuStream] = None) -> bytes: ...
    def copy_from_device(self, src: DeviceBuffer, stream: Optional[GpuStream] = None) -> None: ...
    def copy_from_cuda_array(self, obj: Any, stream: Optional[GpuStream] = None) -> None: ...
    def copy_from_pinned_async(
        self, pinned: Union[PinnedBuffer, PooledPinnedBuffer], stream: Optional[GpuStream] = None
    ) -> AsyncTransfer: ...
    def copy_to_pinned_async(
        self, pinned: Union[PinnedBuffer, PooledPinnedBuffer], stream: Optional[GpuStream] = None
    ) -> AsyncTransfer: ...
    def zero_async(self, stream: Optional[GpuStream] = None) -> None: ...
    def fill_u8_async(self, value: int, stream: Optional[GpuStream] = None) -> None: ...
    def __dlpack_device__(self) -> Tuple[int, int]: ...
    def __dlpack__(
        self,
        stream: Optional[Any] = None,
        max_version: Optional[Any] = None,
        dl_device: Optional[Tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any: ...

class VramArena:
    capacity: int
    used: int
    remaining: int
    def __init__(self, ctx: DeviceContext, capacity: int) -> None: ...
    def checkpoint(self) -> int: ...
    def restore(self, mark: int) -> None: ...
    def reset(self) -> None: ...
    def alloc_bytes(self, nbytes: int, align: int = ...) -> DeviceBuffer: ...
    def alloc_tensor(
        self, shape: Sequence[int], dtype: Optional[DTypeLike] = None, align: int = ...
    ) -> DeviceBuffer: ...
    def from_numpy(
        self, array: Any, stream: Optional[GpuStream] = None, align: int = ...
    ) -> DeviceBuffer: ...
    def alloc_from_numpy(
        self, array: Any, stream: Optional[GpuStream] = None, align: int = ...
    ) -> DeviceBuffer: ...
    def slice_at(self, offset: int, nbytes: int) -> DeviceBuffer: ...

class RegionKind:
    WeightsAndOptimizer: RegionKind
    SavedActivations: RegionKind
    TransientScratchpad: RegionKind

class ThreeRegionSpec:
    weights_bytes: int
    slot_bytes: int
    num_slots: int
    transient_bytes: int
    align: int
    def __init__(
        self,
        weights_bytes: int,
        slot_bytes: int,
        num_slots: int,
        transient_bytes: int,
        align: int = ...,
    ) -> None: ...
    def total_bytes(self) -> int: ...

class ThreeRegionArena:
    num_slots: int
    slot_stride_bytes: int
    total_bytes: int
    capacity: int
    def __init__(self, ctx: DeviceContext, spec: ThreeRegionSpec) -> None: ...
    def weights_region(self) -> DeviceBuffer: ...
    def saved_region(self) -> DeviceBuffer: ...
    def transient_region(self) -> DeviceBuffer: ...
    def region(self, kind: RegionKind) -> DeviceBuffer: ...
    def slot(self, slot_idx: int) -> DeviceBuffer: ...
    def weight_subslice(self, rel_offset: int, len: int) -> DeviceBuffer: ...
    def slot_subslice(self, slot_idx: int, rel_offset: int, len: int) -> DeviceBuffer: ...
    def transient_subslice(self, rel_offset: int, len: int) -> DeviceBuffer: ...

class PinnedBuffer:
    capacity: int
    len: int
    def __init__(self, ctx: DeviceContext, capacity: int) -> None: ...
    def __len__(self) -> int: ...
    def is_empty(self) -> bool: ...
    def data_ptr(self) -> int: ...
    def set_len(self, new_len: int) -> None: ...
    def view(
        self, dtype: Optional[DTypeLike] = None, shape: Optional[Sequence[int]] = None
    ) -> np.ndarray[Any, Any]: ...
    def as_numpy(
        self, dtype: Optional[DTypeLike] = None, shape: Optional[Sequence[int]] = None
    ) -> np.ndarray[Any, Any]: ...
    def copy_from_bytes(self, data: Any) -> None: ...
    def copy_from_numpy(self, array: Any) -> None: ...
    def to_bytes(self) -> bytes: ...
    def to_numpy(self) -> np.ndarray[Any, Any]: ...

class PinnedPoolStats:
    allocations_total: int
    pool_hits: int
    pool_misses: int
    pooled_bytes: int
    pooled_buffers: int

class PooledPinnedBuffer:
    capacity: int
    len: int
    def __len__(self) -> int: ...
    def data_ptr(self) -> int: ...
    def set_len(self, new_len: int) -> None: ...
    def view(
        self, dtype: Optional[DTypeLike] = None, shape: Optional[Sequence[int]] = None
    ) -> np.ndarray[Any, Any]: ...
    def as_numpy(
        self, dtype: Optional[DTypeLike] = None, shape: Optional[Sequence[int]] = None
    ) -> np.ndarray[Any, Any]: ...
    def copy_from_bytes(self, data: Any) -> None: ...
    def copy_from_numpy(self, array: Any) -> None: ...
    def to_bytes(self) -> bytes: ...
    def release(self) -> None: ...
    def __enter__(self) -> PooledPinnedBuffer: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool: ...

class PinnedBufferPool:
    def __init__(self, ctx: DeviceContext) -> None: ...
    def acquire(self, min_bytes: int) -> PooledPinnedBuffer: ...
    def stats(self) -> PinnedPoolStats: ...
    def clear(self) -> None: ...

class JitStats:
    registers: Optional[int]
    stack_frame_bytes: Optional[int]
    spill_stores_bytes: Optional[int]
    spill_loads_bytes: Optional[int]
    smem_bytes: Optional[int]
    cmem0_bytes: Optional[int]
    raw_log: str
    def summary(self) -> str: ...

class PtxModule:
    jit_stats: JitStats
    @staticmethod
    def load(ctx: DeviceContext, ptx: str, max_registers: Optional[int] = None) -> PtxModule: ...
    def kernel(self, name: str) -> PtxKernel: ...

class PtxKernel:
    name: str
    jit_stats: JitStats
    def num_regs(self) -> int: ...
    def static_shared_mem_bytes(self) -> int: ...
    def local_mem_bytes(self) -> int: ...
    def max_threads_per_block(self) -> int: ...
    def launch(
        self,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: Sequence[Any],
        shared_mem_bytes: int = 0,
        stream: Optional[GpuStream] = None,
    ) -> None: ...
    def info(self) -> Dict[str, Any]: ...

class DType:
    F32: DType
    F16: DType
    I8: DType
    name: str
    is_q4: bool
    is_float: bool
    group_size: Optional[int]
    element_bytes: Optional[int]
    @staticmethod
    def q4(group_size: int) -> DType: ...
    def storage_bytes(self, num_elements: int) -> int: ...

class Q4Layout:
    num_elements: int
    group_size: int
    nibble_bytes: int
    scales_offset: int
    num_blocks: int
    scales_bytes: int
    total_bytes: int

def q4_layout(num_elements: int, group_size: int) -> Q4Layout: ...

class TensorMeta:
    shape: List[int]
    strides: List[int]
    offset: int
    dtype: DType
    numel: int
    rank: int
    is_contiguous: bool
    storage_numel: int
    def __init__(
        self, shape: Sequence[int], strides: Sequence[int], offset: int, dtype: Union[DType, str]
    ) -> None: ...
    @staticmethod
    def contiguous(shape: Sequence[int], dtype: Union[DType, str]) -> TensorMeta: ...
    @staticmethod
    def scalar(dtype: Union[DType, str]) -> TensorMeta: ...
    def byte_size(self) -> int: ...
    def storage_byte_size(self) -> int: ...
    def linear_index(self, coords: Sequence[int]) -> int: ...
    def reshape(self, new_shape: Sequence[int]) -> TensorMeta: ...
    def permute(self, dims: Sequence[int]) -> TensorMeta: ...
    def slice(self, ranges: Sequence[Tuple[int, int]]) -> TensorMeta: ...
    def broadcast_to(self, target_shape: Sequence[int]) -> TensorMeta: ...

class NodeId:
    index: int
    def __init__(self, index: int) -> None: ...
    def __int__(self) -> int: ...

class GemmEpilogue:
    @staticmethod
    def none() -> GemmEpilogue: ...
    @staticmethod
    def bias(bias: NodeId) -> GemmEpilogue: ...
    @staticmethod
    def silu() -> GemmEpilogue: ...
    @staticmethod
    def bias_silu(bias: NodeId) -> GemmEpilogue: ...
    @staticmethod
    def cast(to: Union[DType, str]) -> GemmEpilogue: ...
    @staticmethod
    def bias_cast(bias: NodeId, to: Union[DType, str]) -> GemmEpilogue: ...
    @staticmethod
    def boundary_export(compress_to: Union[DType, str], scale: float) -> GemmEpilogue: ...
    def bias_node(self) -> Optional[NodeId]: ...
    def output_dtype(self) -> DType: ...

class GraphBuilder:
    def __init__(self) -> None: ...
    def __len__(self) -> int: ...
    def is_empty(self) -> bool: ...
    def meta(self, id: NodeId) -> TensorMeta: ...
    def input(
        self, name: str, shape: Sequence[int], dtype: Optional[Union[DType, str]] = None
    ) -> NodeId: ...
    def parameter(
        self,
        name: str,
        shape: Sequence[int],
        dtype: Optional[Union[DType, str]] = None,
        trainable: bool = True,
    ) -> NodeId: ...
    def constant(self, value: float) -> NodeId: ...
    def full(self, value: float, shape: Sequence[int]) -> NodeId: ...
    def gemm(
        self,
        lhs: NodeId,
        rhs: NodeId,
        transpose_lhs: bool = False,
        transpose_rhs: bool = False,
        epilogue: Optional[GemmEpilogue] = None,
    ) -> NodeId: ...
    def matmul(self, lhs: NodeId, rhs: NodeId) -> NodeId: ...
    def add(self, lhs: NodeId, rhs: NodeId) -> NodeId: ...
    def mul(self, lhs: NodeId, rhs: NodeId) -> NodeId: ...
    def max(self, lhs: NodeId, rhs: NodeId) -> NodeId: ...
    def sub(self, lhs: NodeId, rhs: NodeId) -> NodeId: ...
    def div(self, lhs: NodeId, rhs: NodeId) -> NodeId: ...
    def neg(self, input: NodeId) -> NodeId: ...
    def recip(self, input: NodeId) -> NodeId: ...
    def exp(self, input: NodeId) -> NodeId: ...
    def log(self, input: NodeId) -> NodeId: ...
    def rsqrt(self, input: NodeId) -> NodeId: ...
    def cast(self, input: NodeId, to: Union[DType, str]) -> NodeId: ...
    def where_op(self, cond: NodeId, on_true: NodeId, on_false: NodeId) -> NodeId: ...
    def sum(self, input: NodeId, axes: Sequence[int], keep_dims: bool = False) -> NodeId: ...
    def max_reduce(self, input: NodeId, axes: Sequence[int], keep_dims: bool = False) -> NodeId: ...
    def reshape(self, input: NodeId, shape: Sequence[int]) -> NodeId: ...
    def permute(self, input: NodeId, dims: Sequence[int]) -> NodeId: ...
    def slice(self, input: NodeId, ranges: Sequence[Tuple[int, int]]) -> NodeId: ...
    def broadcast(self, input: NodeId, shape: Sequence[int]) -> NodeId: ...
    def pad(
        self, input: NodeId, padding: Sequence[Tuple[int, int]], value: float = 0.0
    ) -> NodeId: ...
    def boundary_export(
        self, input: NodeId, compress_to: Union[DType, str], scale: float
    ) -> NodeId: ...
    def boundary_import(
        self,
        input: NodeId,
        decompress_from: Union[DType, str],
        output_dtype: Union[DType, str],
        scale: float,
    ) -> NodeId: ...
    def build(self, outputs: Sequence[NodeId]) -> Graph: ...

class Graph:
    num_nodes: int
    def outputs(self) -> List[NodeId]: ...
    def inputs(self) -> List[NodeId]: ...
    def parameters(self) -> List[NodeId]: ...
    def input_names(self) -> List[str]: ...
    def parameter_names(self) -> List[str]: ...
    def node_by_name(self, name: str) -> Optional[NodeId]: ...
    def meta(self, id: NodeId) -> TensorMeta: ...
    def node_op_str(self, id: NodeId) -> str: ...
    def validate(self) -> None: ...
    def eliminate_dead_code(self) -> DceResult: ...

class DceResult:
    graph: Graph
    old_to_new: List[Optional[NodeId]]
    new_to_old: List[NodeId]
    removed_count: int

def eliminate_dead_code(graph: Graph) -> DceResult: ...

class AutogradMode:
    QLoRA: AutogradMode
    PretrainQ4Ste: AutogradMode

class DecoupleStrategy:
    ZeroBubbleBridged: DecoupleStrategy
    Standalone: DecoupleStrategy

class SeedGrad:
    @staticmethod
    def ones() -> SeedGrad: ...
    @staticmethod
    def input(name: str) -> SeedGrad: ...

class AutogradConfig:
    loss_node: NodeId
    accumulate_weight_grads: bool
    def __init__(
        self,
        loss_node: NodeId,
        mode: AutogradMode = ...,
        decouple: DecoupleStrategy = ...,
        seed_grad: Optional[SeedGrad] = None,
        accumulate_weight_grads: bool = False,
        target_inputs: Optional[Sequence[NodeId]] = None,
        run_dce: bool = True,
    ) -> None: ...
    @staticmethod
    def qlora(loss_node: NodeId) -> AutogradConfig: ...
    @staticmethod
    def pretrain_q4_ste(loss_node: NodeId) -> AutogradConfig: ...
    def with_decouple(self, decouple: DecoupleStrategy) -> AutogradConfig: ...
    def with_seed_grad(self, seed_grad: SeedGrad) -> AutogradConfig: ...
    def with_seed_input(self, name: str) -> AutogradConfig: ...
    def with_accumulate_weight_grads(self, accumulate: bool) -> AutogradConfig: ...
    def with_target_inputs(self, targets: Sequence[NodeId]) -> AutogradConfig: ...
    def with_dce(self, run_dce: bool) -> AutogradConfig: ...

class SavedTensorSpec:
    forward_id: NodeId
    backward_name: str
    meta: TensorMeta
    used_by_dx: bool
    used_by_dw: bool

class BridgeGradSpec:
    forward_node_id: NodeId
    bridge_name: str
    dx_output_idx: int
    dx_output_id: NodeId
    dw_input_id: NodeId
    meta: TensorMeta

class GradOutputSpec:
    target_forward_id: NodeId
    target_name: str
    output_idx: int
    backward_output_id: NodeId
    acc_input_id: Optional[NodeId]
    meta: TensorMeta

class AutogradGraphs:
    backward_input: Graph
    backward_weight: Graph
    input_grads: List[GradOutputSpec]
    weight_grads: List[GradOutputSpec]
    bridge_grads: List[BridgeGradSpec]
    saved_tensors: List[SavedTensorSpec]
    seed_input_name: Optional[str]
    def forward_with_saved_outputs(self, forward: Graph) -> Graph: ...

def differentiate(forward: Graph, config: AutogradConfig) -> AutogradGraphs: ...

class VramBreakdown:
    weights_bytes: int
    optimizer_bytes: int
    saved_slot_bytes: int
    num_activation_slots: int
    saved_total_bytes: int
    transient_fwd_bytes: int
    transient_dx_bytes: int
    transient_dw_bytes: int
    transient_peak_bytes: int
    total_peak_bytes: int

class RematConfig:
    def __init__(
        self,
        vram_budget_bytes: int,
        num_activation_slots: int = 1,
        extra_optimizer_bytes: int = 0,
        align: int = 256,
        remat_cheap_threshold_bytes_per_flop: Optional[float] = None,
    ) -> None: ...
    def with_num_slots(self, num_slots: int) -> RematConfig: ...
    def with_extra_optimizer_bytes(self, bytes: int) -> RematConfig: ...
    def with_align(self, align: int) -> RematConfig: ...
    def with_cheap_remat_threshold(self, threshold: Optional[float]) -> RematConfig: ...

class RematDecision:
    discarded_forward_id: NodeId
    saved_bytes_freed: int
    marginal_recompute_flops: float
    score_bytes_per_flop: float
    peak_vram_after: int

class RematResult:
    forward_with_saved: Graph
    autograd: AutogradGraphs
    initial_vram: VramBreakdown
    final_vram: VramBreakdown
    decisions: List[RematDecision]
    total_recompute_flops: float
    forward_flops: float

def rematerialize_to_budget(
    forward: Graph, autograd: AutogradGraphs, config: RematConfig
) -> RematResult: ...
def estimate_training_vram(
    forward: Graph,
    autograd: AutogradGraphs,
    num_activation_slots: int = 1,
    extra_optimizer_bytes: int = 0,
    align: int = 256,
) -> VramBreakdown: ...
def estimate_op_flops(graph: Graph, id: NodeId) -> float: ...

class TensorData:
    meta: TensorMeta
    shape: List[int]
    dtype: DType
    @staticmethod
    def from_numpy(array: Any) -> TensorData: ...
    @staticmethod
    def from_f32(shape: Sequence[int], values: Any) -> TensorData: ...
    @staticmethod
    def scalar_f32(value: float) -> TensorData: ...
    @staticmethod
    def from_f16(shape: Sequence[int], values: Any) -> TensorData: ...
    @staticmethod
    def from_f32_as_f16(shape: Sequence[int], values: Any) -> TensorData: ...
    @staticmethod
    def from_i8(shape: Sequence[int], values: Any) -> TensorData: ...
    @staticmethod
    def quantize_q4(shape: Sequence[int], values: Any, group_size: int) -> TensorData: ...
    @staticmethod
    def from_raw(meta: TensorMeta, data: Any) -> TensorData: ...
    def as_bytes(self) -> bytes: ...
    def to_f32_list(self) -> List[float]: ...
    def to_f32_numpy(self) -> np.ndarray[Any, np.dtype[np.float32]]: ...
    def to_numpy(self) -> np.ndarray[Any, Any]: ...
    def cast(self, target: Union[DType, str]) -> TensorData: ...
    def reshape(self, shape: Sequence[int]) -> TensorData: ...
    def permute(self, dims: Sequence[int]) -> TensorData: ...
    def slice(self, ranges: Sequence[Tuple[int, int]]) -> TensorData: ...
    def broadcast_to(self, shape: Sequence[int]) -> TensorData: ...
    def shares_storage(self, other: TensorData) -> bool: ...

class CpuEvaluator:
    @staticmethod
    def eval(graph: Graph, feeds: Dict[NodeId, Any]) -> List[TensorData]: ...
    @staticmethod
    def eval_by_name(graph: Graph, feeds: Dict[str, Any]) -> List[TensorData]: ...
    @staticmethod
    def eval_all(graph: Graph, feeds: Dict[NodeId, Any]) -> Dict[NodeId, TensorData]: ...
    @staticmethod
    def eval_all_by_name(graph: Graph, feeds: Dict[str, Any]) -> Dict[NodeId, TensorData]: ...

class ErrorStats:
    max_abs_err: float
    max_rel_err: float
    rmse: float
    max_abs_idx: int
    max_rel_idx: int
    num_elements: int
    has_nan_or_inf_mismatch: bool
    def within_tol(self, abs_tol: float, rel_tol: float) -> bool: ...

def compare_f32(actual: Any, expected: Any) -> ErrorStats: ...
def allclose_f32(actual: Any, expected: Any, rtol: float = 1e-4, atol: float = 1e-4) -> bool: ...
def quantize_q4_bytes(values: Any, group_size: int) -> bytes: ...
def dequantize_q4_bytes(
    data: Any, num_elements: int, group_size: int
) -> np.ndarray[Any, np.dtype[np.float32]]: ...
def f32_to_f16(val: float) -> int: ...
def f16_to_f32(bits: int) -> float: ...

class TargetArch:
    Sm61: TargetArch
    Sm52: TargetArch
    ptx_target: str
    @staticmethod
    def from_device_props(props: DeviceProps) -> TargetArch: ...
    def max_smem_per_block(self) -> int: ...
    def max_smem_per_sm(self) -> int: ...
    def max_warps_per_sm(self) -> int: ...
    def max_blocks_per_sm(self) -> int: ...
    def max_regs_per_sm(self) -> int: ...
    def warp_schedulers_per_sm(self) -> int: ...

class EpilogueKind:
    NONE: EpilogueKind
    BIAS: EpilogueKind
    Bias: EpilogueKind
    SILU: EpilogueKind
    SiLU: EpilogueKind
    BIAS_SILU: EpilogueKind
    BiasSiLU: EpilogueKind
    CAST_F16: EpilogueKind
    CastF16: EpilogueKind
    CAST_I8: EpilogueKind
    CastI8: EpilogueKind
    BIAS_CAST_F16: EpilogueKind
    BiasCastF16: EpilogueKind
    BIAS_CAST_I8: EpilogueKind
    BiasCastI8: EpilogueKind
    ACCUMULATE: EpilogueKind
    Accumulate: EpilogueKind
    has_bias: bool
    has_silu: bool
    output_dtype: DType
    output_elem_bytes: int
    symbol_suffix: str

class OccupancyInfo:
    active_blocks_per_sm: int
    active_warps_per_sm: int
    max_warps_per_sm: int
    occupancy: float
    blocks_by_threads: int
    blocks_by_regs: int
    blocks_by_smem: int
    def percent(self) -> float: ...

def compute_occupancy(
    arch: TargetArch,
    threads_per_block: int,
    regs_per_thread: int,
    smem_bytes_per_block: int,
) -> OccupancyInfo: ...

class CompiledKernelStat:
    stage_idx: int
    kind: str
    name: str
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    threads_per_block: int
    smem_bytes: int

class FusedMemoryPlan:
    transient_bytes: int
    naive_bytes: int
    peak_live_bytes: int
    num_inplace_aliases: int
    def verify(self) -> None: ...

class CompiledGraph:
    num_kernels: int
    @staticmethod
    def compile(
        ctx: DeviceContext, graph: Graph, arch: Optional[TargetArchLike] = None
    ) -> CompiledGraph: ...
    def kernel_stats(self) -> List[CompiledKernelStat]: ...
    def plan_memory(self, align: int = ...) -> FusedMemoryPlan: ...
    def execute(
        self,
        arena: VramArena,
        feeds: Dict[Union[NodeId, str], DeviceBuffer],
        stream: Optional[GpuStream] = None,
    ) -> Dict[NodeId, DeviceBuffer]: ...
    def execute_outputs(
        self,
        arena: VramArena,
        feeds: Dict[Union[NodeId, str], DeviceBuffer],
        stream: Optional[GpuStream] = None,
    ) -> List[DeviceBuffer]: ...
    def execute_planned(
        self,
        scratch: DeviceBuffer,
        memory_plan: FusedMemoryPlan,
        feeds: Dict[Union[NodeId, str], DeviceBuffer],
        external_output_targets: Optional[Dict[NodeId, DeviceBuffer]] = None,
        stream: Optional[GpuStream] = None,
    ) -> Dict[NodeId, DeviceBuffer]: ...

class TrainingPlanConfig:
    def __init__(
        self,
        autograd: AutogradConfig,
        vram_budget_bytes: int,
        arch: Optional[TargetArchLike] = None,
        num_activation_slots: int = 1,
        extra_optimizer_bytes: int = 0,
        include_adamw_states: bool = False,
        remat_cheap_threshold_bytes_per_flop: Optional[float] = None,
        align: int = ...,
    ) -> None: ...
    def with_num_slots(self, num_slots: int) -> TrainingPlanConfig: ...
    def with_extra_optimizer_bytes(self, bytes: int) -> TrainingPlanConfig: ...
    def with_adamw_states(self, include: bool) -> TrainingPlanConfig: ...
    def with_cheap_remat_threshold(self, threshold: Optional[float]) -> TrainingPlanConfig: ...
    def with_align(self, align: int) -> TrainingPlanConfig: ...

class PlannedTrainingStats:
    weights_bytes: int
    grad_acc_bytes: int
    optimizer_bytes: int
    slot_stride_bytes: int
    num_slots: int
    saved_total_bytes: int
    transient_fwd_bytes: int
    transient_dx_bytes: int
    transient_dw_bytes: int
    transient_peak_bytes: int
    naive_total_bytes: int
    total_vram_bytes: int
    inplace_grad_acc_count: int
    remat_decisions_count: int
    recompute_flops: float
    forward_flops: float
    fwd_kernels: int
    dx_kernels: int
    dw_kernels: int

class PlannedTrainingStep:
    stats: PlannedTrainingStats
    autograd: AutogradGraphs
    remat_result: RematResult
    @staticmethod
    def compile(
        ctx: DeviceContext, forward: Graph, config: TrainingPlanConfig
    ) -> PlannedTrainingStep: ...
    def param_names(self) -> List[str]: ...
    def param_buffer(self, name: str) -> DeviceBuffer: ...
    def weight_grad_buffer(self, name: str) -> Optional[DeviceBuffer]: ...
    def optimizer_region(self) -> DeviceBuffer: ...
    def slot_input_buffer(self, slot_idx: int, name: str) -> Optional[DeviceBuffer]: ...
    def slot_saved_buffer(self, slot_idx: int, fwd_id: NodeId) -> Optional[DeviceBuffer]: ...
    def slot_bridge_buffer(self, slot_idx: int, fwd_id: NodeId) -> Optional[DeviceBuffer]: ...
    def slot_seed_buffer(self, slot_idx: int) -> Optional[DeviceBuffer]: ...
    def upload_parameter(self, name: str, data: Any, stream: Optional[GpuStream] = None) -> None: ...
    def download_parameter_bytes(self, name: str, stream: Optional[GpuStream] = None) -> bytes: ...
    def download_parameter(self, name: str, stream: Optional[GpuStream] = None) -> Any: ...
    def upload_input_to_slot(
        self, slot_idx: int, name: str, data: Any, stream: Optional[GpuStream] = None
    ) -> DeviceBuffer: ...
    def upload_seed_grad_to_slot(
        self, slot_idx: int, data: Any, stream: Optional[GpuStream] = None
    ) -> DeviceBuffer: ...
    def zero_weight_grads(self, stream: Optional[GpuStream] = None) -> None: ...
    def run_forward(
        self, slot_idx: int, inputs: Dict[str, DeviceBuffer], stream: Optional[GpuStream] = None
    ) -> List[DeviceBuffer]: ...
    def run_backward_input(
        self,
        slot_idx: int,
        seed_grad: Optional[DeviceBuffer] = None,
        stream: Optional[GpuStream] = None,
    ) -> List[DeviceBuffer]: ...
    def run_backward_weight(
        self,
        slot_idx: int,
        seed_grad: Optional[DeviceBuffer] = None,
        stream: Optional[GpuStream] = None,
    ) -> List[DeviceBuffer]: ...
    def save_parameters(self, path: PathLike, stream: Optional[GpuStream] = None) -> None: ...
    def load_parameters(self, path: PathLike, stream: Optional[GpuStream] = None) -> None: ...

class GemmF32Variant:
    Skinny16: GemmF32Variant
    Skinny32: GemmF32Variant
    LargeBk32: GemmF32Variant
    Large: GemmF32Variant

class GemmF32Config:
    kernel_name: str
    num_threads: int
    smem_bytes: int
    transpose_lhs: bool
    transpose_rhs: bool
    epilogue: EpilogueKind
    target: TargetArch
    def __init__(
        self,
        transpose_lhs: bool = False,
        transpose_rhs: bool = False,
        epilogue: Optional[EpilogueKind] = None,
        target: Optional[Union[TargetArch, str]] = None,
        bm: int = 128,
        bn: int = 128,
        bk: int = 16,
        tm: int = 8,
        tn: int = 8,
        max_registers: Optional[int] = None,
    ) -> None: ...
    @staticmethod
    def baseline(
        transpose_lhs: bool = False,
        transpose_rhs: bool = False,
        epilogue: Optional[EpilogueKind] = None,
        target: Optional[Union[TargetArch, str]] = None,
    ) -> GemmF32Config: ...

class GemmF32Kernel:
    config: GemmF32Config
    target: TargetArch
    ptx_source: str
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(ctx: DeviceContext, config: GemmF32Config) -> GemmF32Kernel: ...
    def select_variant(self, m: int, n: int, k: int, batch: int = 1) -> GemmF32Variant: ...
    def splitk_workspace_bytes(self, m: int, n: int, k: int, batch: int = 1) -> int: ...
    def launch(
        self,
        a: DeviceBuffer,
        b: DeviceBuffer,
        c: DeviceBuffer,
        m: int,
        n: int,
        k: int,
        bias: Optional[DeviceBuffer] = None,
        batch: int = 1,
        batch_stride_a_bytes: Optional[int] = None,
        batch_stride_b_bytes: Optional[int] = None,
        batch_stride_c_bytes: Optional[int] = None,
        splitk_workspace: Optional[DeviceBuffer] = None,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class GemmQ4Variant:
    Gemv: GemmQ4Variant
    GemvBatch: GemmQ4Variant
    Skinny: GemmQ4Variant
    Large: GemmQ4Variant

class GemmQ4Config:
    group_size: int
    transpose_rhs: bool
    kernel_name: str
    num_threads: int
    smem_bytes: int
    def __init__(
        self,
        group_size: int = 32,
        transpose_rhs: bool = True,
        epilogue: Optional[EpilogueKind] = None,
        target: Optional[Union[TargetArch, str]] = None,
        transpose_lhs: bool = False,
        bm: int = 128,
        bn: int = 128,
        bk: int = 16,
        tm: int = 8,
        tn: int = 8,
        max_registers: Optional[int] = None,
    ) -> None: ...
    @staticmethod
    def baseline(
        group_size: int = 32,
        transpose_rhs: bool = True,
        epilogue: Optional[EpilogueKind] = None,
        target: Optional[Union[TargetArch, str]] = None,
    ) -> GemmQ4Config: ...

class GemmQ4Kernel:
    config: GemmQ4Config
    target: TargetArch
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(ctx: DeviceContext, config: GemmQ4Config) -> GemmQ4Kernel: ...
    def variant_jit_stats(self, variant: GemmQ4Variant) -> Tuple[JitStats, int, int]: ...
    def variant_occupancy(self, variant: GemmQ4Variant) -> Optional[OccupancyInfo]: ...
    def select_variant(self, m: int, n: int, k: int) -> GemmQ4Variant: ...
    def splitk_workspace_bytes(self, m: int, n: int, k: int, batch: int = 1) -> int: ...
    def launch(
        self,
        a: DeviceBuffer,
        b_q4: DeviceBuffer,
        c: DeviceBuffer,
        m: int,
        n: int,
        k: int,
        bias: Optional[DeviceBuffer] = None,
        batch: int = 1,
        batch_stride_a_bytes: int = 0,
        batch_stride_b_bytes: int = 0,
        batch_stride_c_bytes: int = 0,
        splitk_workspace: Optional[DeviceBuffer] = None,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class FlashAttnLayout:
    Bhnd: FlashAttnLayout
    Bnhd: FlashAttnLayout

class FlashAttnConfig:
    head_dim: int
    causal: bool
    apply_rope: bool
    fwd_smem_bytes: int
    bwd_smem_bytes: int
    def __init__(
        self,
        head_dim: int = 64,
        causal: bool = True,
        apply_rope: bool = True,
        layout: FlashAttnLayout = ...,
        arch: Optional[Union[TargetArch, str]] = None,
    ) -> None: ...

class FlashAttnQkvStrides:
    q_row_stride_elems: int
    k_row_stride_elems: int
    v_row_stride_elems: int
    def __init__(
        self, q_row_stride_elems: int, k_row_stride_elems: int, v_row_stride_elems: int
    ) -> None: ...
    @staticmethod
    def packed_qkv(num_q_heads: int, num_kv_heads: int, head_dim: int) -> FlashAttnQkvStrides: ...

def flash_attn_lse_bytes(batch: int, num_q_heads: int, seq_len: int) -> int: ...
def flash_attn_workspace_bytes(batch: int, num_q_heads: int, seq_len: int) -> int: ...
def flash_attn_packed_qkv_views(
    qkv: DeviceBuffer, num_q_heads: int, num_kv_heads: int, head_dim: int
) -> Tuple[DeviceBuffer, DeviceBuffer, DeviceBuffer, FlashAttnQkvStrides]: ...

class FlashAttnFwdKernel:
    config: FlashAttnConfig
    jit_stats: JitStats
    smem_bytes: int
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(ctx: DeviceContext, config: FlashAttnConfig) -> FlashAttnFwdKernel: ...
    def launch(
        self,
        q: DeviceBuffer,
        k: DeviceBuffer,
        v: DeviceBuffer,
        o: DeviceBuffer,
        lse: DeviceBuffer,
        batch: int,
        num_q_heads: int,
        num_kv_heads: int,
        seq_len: int,
        scale: Optional[float] = None,
        rope_theta: float = 10000.0,
        pos_offset: int = 0,
        strides: Optional[FlashAttnQkvStrides] = None,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class FlashAttnBwdKernel:
    config: FlashAttnConfig
    jit_stats: JitStats
    preprocess_jit_stats: JitStats
    zero_dq_jit_stats: JitStats
    smem_bytes: int
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(ctx: DeviceContext, config: FlashAttnConfig) -> FlashAttnBwdKernel: ...
    def launch(
        self,
        q: DeviceBuffer,
        k: DeviceBuffer,
        v: DeviceBuffer,
        o: DeviceBuffer,
        d_o: DeviceBuffer,
        lse: DeviceBuffer,
        d_vec: DeviceBuffer,
        dq: DeviceBuffer,
        dk: DeviceBuffer,
        dv: DeviceBuffer,
        batch: int,
        num_q_heads: int,
        num_kv_heads: int,
        seq_len: int,
        scale: Optional[float] = None,
        rope_theta: float = 10000.0,
        pos_offset: int = 0,
        strides: Optional[FlashAttnQkvStrides] = None,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

def flash_attn_fwd_cpu_ref(
    q: Any,
    k: Any,
    v: Any,
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    scale: Optional[float] = None,
    causal: bool = True,
    apply_rope: bool = True,
    rope_theta: float = 10000.0,
    pos_offset: int = 0,
    layout: FlashAttnLayout = ...,
) -> Tuple[np.ndarray[Any, np.dtype[np.float32]], np.ndarray[Any, np.dtype[np.float32]]]: ...

def flash_attn_bwd_cpu_ref(
    q: Any,
    k: Any,
    v: Any,
    o: Any,
    d_o: Any,
    lse: Any,
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    scale: Optional[float] = None,
    causal: bool = True,
    apply_rope: bool = True,
    rope_theta: float = 10000.0,
    pos_offset: int = 0,
    layout: FlashAttnLayout = ...,
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
]: ...

class AdamWParams:
    lr: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    step: int
    grad_scale: float
    rng_seed: int
    def __init__(
        self,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        step: int = 1,
        grad_scale: float = 1.0,
        rng_seed: int = 0,
    ) -> None: ...
    def validate(self) -> None: ...

class AdamWF32Kernel:
    target: TargetArch
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(ctx: DeviceContext, target: Optional[TargetArchLike] = None) -> AdamWF32Kernel: ...
    def launch(
        self,
        w: DeviceBuffer,
        grad: DeviceBuffer,
        m: DeviceBuffer,
        v: DeviceBuffer,
        numel: int,
        params: AdamWParams,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class AdamWQ4Config:
    group_size: int
    kernel_name: str
    def __init__(self, group_size: int = 32, arch: Optional[Union[TargetArch, str]] = None) -> None: ...

class AdamWQ4StochasticKernel:
    config: AdamWQ4Config
    group_size: int
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(ctx: DeviceContext, config: AdamWQ4Config) -> AdamWQ4StochasticKernel: ...
    def launch(
        self,
        w_q4: DeviceBuffer,
        grad: DeviceBuffer,
        m: DeviceBuffer,
        v: DeviceBuffer,
        numel: int,
        params: AdamWParams,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

def adamw_f32_cpu_ref(
    w: Any, grad: Any, m: Any, v: Any, params: AdamWParams
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
]: ...

def adamw_q4_expected_fp32_cpu_ref(
    w_q4_bytes: Any,
    grad: Any,
    m: Any,
    v: Any,
    numel: int,
    group_size: int,
    params: AdamWParams,
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
]: ...

class OptimizerKind:
    AdamWFp32: OptimizerKind
    AdamW8Bit: OptimizerKind
    AdamW4Bit: OptimizerKind
    Adafactor: OptimizerKind
    AdamW8BitCpuOffload: OptimizerKind
    AdamW4BitCpuOffload: OptimizerKind
    @property
    def is_cpu_offloaded(self) -> bool: ...
    @property
    def is_8bit(self) -> bool: ...
    @property
    def is_4bit(self) -> bool: ...
    @property
    def is_adafactor(self) -> bool: ...
    @property
    def label(self) -> str: ...
    @property
    def name(self) -> str: ...

class QuantStateLayout:
    numel: int
    block_size: int
    data_bytes: int
    scales_offset: int
    num_blocks: int
    total_bytes: int

def quant8_layout(numel: int) -> QuantStateLayout: ...
def quant4_layout(numel: int) -> QuantStateLayout: ...

class AdamW8BitF32Kernel:
    target: TargetArch
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(
        ctx: DeviceContext, target: Optional[TargetArchLike] = None
    ) -> AdamW8BitF32Kernel: ...
    def launch(
        self,
        w: DeviceBuffer,
        grad: DeviceBuffer,
        m_q: DeviceBuffer,
        v_q: DeviceBuffer,
        numel: int,
        params: AdamWParams,
        elem_offset: int = 0,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class AdamW8BitQ4Kernel:
    config: AdamWQ4Config
    group_size: int
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(ctx: DeviceContext, config: AdamWQ4Config) -> AdamW8BitQ4Kernel: ...
    def launch(
        self,
        w_q4: DeviceBuffer,
        grad: DeviceBuffer,
        m_q: DeviceBuffer,
        v_q: DeviceBuffer,
        numel: int,
        params: AdamWParams,
        elem_offset: int = 0,
        w_total_numel: Optional[int] = None,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class AdamW4BitF32Kernel:
    target: TargetArch
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(
        ctx: DeviceContext, target: Optional[TargetArchLike] = None
    ) -> AdamW4BitF32Kernel: ...
    def launch(
        self,
        w: DeviceBuffer,
        grad: DeviceBuffer,
        m_q: DeviceBuffer,
        v_q: DeviceBuffer,
        numel: int,
        params: AdamWParams,
        elem_offset: int = 0,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class AdamW4BitQ4Kernel:
    config: AdamWQ4Config
    group_size: int
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(ctx: DeviceContext, config: AdamWQ4Config) -> AdamW4BitQ4Kernel: ...
    def launch(
        self,
        w_q4: DeviceBuffer,
        grad: DeviceBuffer,
        m_q: DeviceBuffer,
        v_q: DeviceBuffer,
        numel: int,
        params: AdamWParams,
        elem_offset: int = 0,
        w_total_numel: Optional[int] = None,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class Adafactor2DLayout:
    rows: int
    cols: int
    vr_bytes: int
    vc_bytes: int
    total_state_bytes: int

def adafactor_2d_layout(rows: int, cols: int) -> Adafactor2DLayout: ...
def adafactor_1d_state_bytes(numel: int) -> int: ...
def adafactor_scratch_bytes(rows: int, cols: int) -> int: ...

class AdafactorF32VectorKernel:
    target: TargetArch
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(
        ctx: DeviceContext, target: Optional[TargetArchLike] = None
    ) -> AdafactorF32VectorKernel: ...
    def launch(
        self,
        w: DeviceBuffer,
        grad: DeviceBuffer,
        v: DeviceBuffer,
        numel: int,
        params: AdamWParams,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class AdafactorFactors2DKernel:
    target: TargetArch
    reduce_jit_stats: JitStats
    finalize_jit_stats: JitStats
    reduce_occupancy: Optional[OccupancyInfo]
    finalize_occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(
        ctx: DeviceContext, target: Optional[TargetArchLike] = None
    ) -> AdafactorFactors2DKernel: ...
    @staticmethod
    def mean_vr_slice(scratch: DeviceBuffer, rows: int, cols: int) -> DeviceBuffer: ...
    def launch(
        self,
        grad: DeviceBuffer,
        v_r: DeviceBuffer,
        v_c: DeviceBuffer,
        scratch: DeviceBuffer,
        rows: int,
        cols: int,
        params: AdamWParams,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class AdafactorF32MatrixKernel:
    target: TargetArch
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(
        ctx: DeviceContext, target: Optional[TargetArchLike] = None
    ) -> AdafactorF32MatrixKernel: ...
    def launch(
        self,
        w: DeviceBuffer,
        grad: DeviceBuffer,
        v_r: DeviceBuffer,
        v_c: DeviceBuffer,
        mean_vr: DeviceBuffer,
        rows: int,
        cols: int,
        params: AdamWParams,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class AdafactorQ4Kernel:
    config: AdamWQ4Config
    group_size: int
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(ctx: DeviceContext, config: AdamWQ4Config) -> AdafactorQ4Kernel: ...
    def launch(
        self,
        w_q4: DeviceBuffer,
        grad: DeviceBuffer,
        v_r: DeviceBuffer,
        v_c: DeviceBuffer,
        mean_vr: DeviceBuffer,
        rows: int,
        cols: int,
        params: AdamWParams,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class EmbeddingFwdQ4Kernel:
    group_size: int
    target: TargetArch
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(
        ctx: DeviceContext, group_size: int = 32, target: Optional[TargetArchLike] = None
    ) -> EmbeddingFwdQ4Kernel: ...
    def launch(
        self,
        w_q4: DeviceBuffer,
        tokens: DeviceBuffer,
        out_f32: DeviceBuffer,
        num_tokens: int,
        vocab_size: int,
        d_model: int,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

class EmbeddingFwdQ4F16Kernel:
    group_size: int
    target: TargetArch
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    @staticmethod
    def compile(
        ctx: DeviceContext, group_size: int = 32, target: Optional[TargetArchLike] = None
    ) -> EmbeddingFwdQ4F16Kernel: ...
    def launch(
        self,
        w_q4: DeviceBuffer,
        tokens: DeviceBuffer,
        out_f16: DeviceBuffer,
        num_tokens: int,
        vocab_size: int,
        d_model: int,
        stream: Optional[GpuStream] = None,
    ) -> None: ...

def embedding_fwd_q4_cpu_ref(
    w_q4_bytes: Any, tokens: Any, vocab_size: int, d_model: int, group_size: int
) -> np.ndarray[Any, np.dtype[np.float32]]: ...

def adamw_8bit_f32_cpu_ref(
    w: Any, grad: Any, m_q8: Any, v_q8: Any, params: AdamWParams
) -> Tuple[np.ndarray[Any, np.dtype[np.float32]], bytes, bytes]: ...

def adamw_8bit_q4_expected_fp32_cpu_ref(
    w_q4_bytes: Any,
    grad: Any,
    m_q8: Any,
    v_q8: Any,
    numel: int,
    group_size: int,
    params: AdamWParams,
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
    bytes,
    bytes,
]: ...

def adamw_4bit_f32_cpu_ref(
    w: Any, grad: Any, m_q4: Any, v_q4: Any, params: AdamWParams
) -> Tuple[np.ndarray[Any, np.dtype[np.float32]], bytes, bytes]: ...

def adamw_4bit_q4_expected_fp32_cpu_ref(
    w_q4_bytes: Any,
    grad: Any,
    m_q4: Any,
    v_q4: Any,
    numel: int,
    group_size: int,
    params: AdamWParams,
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
    bytes,
    bytes,
]: ...

def adafactor_1d_f32_cpu_ref(
    w: Any, grad: Any, v: Any, params: AdamWParams
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
]: ...

def adafactor_2d_f32_cpu_ref(
    w: Any, grad: Any, v_r: Any, v_c: Any, rows: int, cols: int, params: AdamWParams
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
]: ...

def adafactor_2d_q4_expected_fp32_cpu_ref(
    w_q4_bytes: Any,
    grad: Any,
    v_r: Any,
    v_c: Any,
    rows: int,
    cols: int,
    group_size: int,
    params: AdamWParams,
) -> Tuple[
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
]: ...

def encode_q8_signed_host(vals: Any) -> bytes: ...
def encode_q8_unsigned_sqrt_host(vals: Any) -> bytes: ...
def encode_q4_signed_host(vals: Any) -> bytes: ...
def encode_q4_unsigned_sqrt_host(vals: Any) -> bytes: ...
def decode_q8_signed_host(buf: Any, numel: int) -> np.ndarray[Any, np.dtype[np.float32]]: ...
def decode_q8_unsigned_sqrt_host(buf: Any, numel: int) -> np.ndarray[Any, np.dtype[np.float32]]: ...
def decode_q4_signed_host(buf: Any, numel: int) -> np.ndarray[Any, np.dtype[np.float32]]: ...
def decode_q4_unsigned_sqrt_host(buf: Any, numel: int) -> np.ndarray[Any, np.dtype[np.float32]]: ...

class TransformerTensorRole:
    Weight: TransformerTensorRole
    Grad: TransformerTensorRole
    AdamM: TransformerTensorRole
    AdamV: TransformerTensorRole
    Quant8M: TransformerTensorRole
    Quant8V: TransformerTensorRole
    Quant4M: TransformerTensorRole
    Quant4V: TransformerTensorRole
    AdafactorVr: TransformerTensorRole
    AdafactorVc: TransformerTensorRole
    AdafactorV: TransformerTensorRole
    @property
    def name(self) -> str: ...

class TransformerTensorDesc:
    name: str
    role: TransformerTensorRole
    shape: List[int]
    dtype: DType
    numel: int
    byte_size: int

class CheckpointMode:
    FullTraining: CheckpointMode
    WeightsOnly: CheckpointMode
    @property
    def name(self) -> str: ...

class CheckpointArchConfig:
    vocab_size: int
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ffn: int
    q4_group_size: int
    rope_theta: float
    rms_eps: float
    q4_embeddings: bool
    tie_embeddings: bool
    optimizer_kind: OptimizerKind
    no_rope_layer_interval: Optional[int]

class TrainingCheckpointMeta:
    step: int
    rng_seed: int
    last_loss: Optional[float]
    adamw: Optional[AdamWParams]
    include_optimizer_state: bool
    include_grads: bool
    def __init__(
        self,
        step: int = 0,
        rng_seed: int = 0,
        last_loss: Optional[float] = None,
        adamw: Optional[AdamWParams] = None,
        include_optimizer_state: bool = True,
        include_grads: bool = False,
    ) -> None: ...
    @staticmethod
    def weights_only() -> TrainingCheckpointMeta: ...
    def with_last_loss(self, loss: float) -> TrainingCheckpointMeta: ...
    def with_adamw(self, params: AdamWParams) -> TrainingCheckpointMeta: ...
    def with_include_grads(self, include: bool) -> TrainingCheckpointMeta: ...

class CheckpointTensorEntry:
    name: str
    role: TransformerTensorRole
    dtype: DType
    shape: List[int]
    byte_offset: int
    byte_len: int
    crc32: int

class CheckpointHeader:
    version: int
    flags: int
    arch: CheckpointArchConfig
    meta: TrainingCheckpointMeta
    tensors: List[CheckpointTensorEntry]
    mode: CheckpointMode

class LoadCheckpointOptions:
    def __init__(
        self,
        load_optimizer_state: bool = True,
        load_grads: bool = True,
        zero_optimizer_if_missing: bool = True,
        zero_grads_if_missing: bool = True,
    ) -> None: ...
    @staticmethod
    def weights_only() -> LoadCheckpointOptions: ...

class LoadedCheckpoint:
    header: CheckpointHeader
    mode: CheckpointMode
    loaded_optimizer_state: bool
    loaded_grads: bool

def read_checkpoint_header(path: PathLike) -> CheckpointHeader: ...
def verify_checkpoint_file(path: PathLike) -> CheckpointHeader: ...
def q4_expected_bytes(numel: int, group_size: int) -> int: ...

class GgufExportDType:
    F32: GgufExportDType
    F16: GgufExportDType
    Q4_0: GgufExportDType
    @property
    def name(self) -> str: ...

class GgufTokenizerMeta:
    model: str
    tokens: List[str]
    bos_token_id: Optional[int]
    eos_token_id: Optional[int]
    chat_template: Optional[str]
    def __init__(
        self,
        model: str,
        tokens: Sequence[str],
        scores: Optional[Sequence[float]] = None,
        token_types: Optional[Sequence[int]] = None,
        merges: Optional[Sequence[str]] = None,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        unk_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        chat_template: Optional[str] = None,
    ) -> None: ...
    @staticmethod
    def synthetic_for_vocab(vocab_size: int) -> GgufTokenizerMeta: ...
    @staticmethod
    def from_bpe(
        tokens: Sequence[str],
        merges: Sequence[str],
        token_types: Optional[Sequence[int]] = None,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        pre: Optional[str] = None,
        chat_template: Optional[str] = None,
    ) -> GgufTokenizerMeta: ...
    @staticmethod
    def from_gguf(path: PathLike) -> GgufTokenizerMeta: ...
    @staticmethod
    def from_file_info(info: GgufFileInfo) -> GgufTokenizerMeta: ...

class GgufExportOptions:
    def __init__(
        self,
        weight_dtype: GgufExportDType = ...,
        embd_dtype: Optional[GgufExportDType] = None,
        output_dtype: Optional[GgufExportDType] = None,
        model_name: Optional[str] = None,
        context_length: Optional[int] = None,
        tokenizer: Optional[GgufTokenizerMeta] = None,
        alignment: int = 32,
    ) -> None: ...
    def with_model_name(self, name: str) -> GgufExportOptions: ...
    def with_context_length(self, ctx_len: int) -> GgufExportOptions: ...
    def with_tokenizer(self, tokenizer: GgufTokenizerMeta) -> GgufExportOptions: ...

class GgufTensorInfo:
    name: str
    dimensions: List[int]
    ggml_type: int
    offset: int
    byte_size: Optional[int]

class GgufFileInfo:
    version: int
    alignment: int
    tensor_data_offset: int
    file_size: int
    tensors: List[GgufTensorInfo]
    def metadata_dict(self) -> Dict[str, Any]: ...
    def get_tensor(self, name: str) -> Optional[GgufTensorInfo]: ...

def read_gguf_info(path: PathLike) -> GgufFileInfo: ...
def repack_q4_to_gguf_q4_0(q4_bytes: Any, numel: int, group_size: int) -> bytes: ...
def repack_gguf_q4_0_to_q4(q4_0_bytes: Any, numel: int, group_size: int) -> bytes: ...
def quantize_f32_to_gguf_q4_0(values: Any) -> bytes: ...
def dequantize_gguf_q4_0_to_f32(bytes: Any, numel: int) -> np.ndarray[Any, np.dtype[np.float32]]: ...

class SafetensorsDType:
    F32: SafetensorsDType
    F16: SafetensorsDType
    BF16: SafetensorsDType
    @property
    def name(self) -> str: ...

class SafetensorsExportOptions:
    def __init__(
        self,
        dtype: SafetensorsDType = ...,
        keep_norms_f32: bool = True,
        permute_rope_for_hf: bool = True,
        extra_metadata: Optional[Dict[str, str]] = None,
    ) -> None: ...
    def with_metadata(self, key: str, value: str) -> SafetensorsExportOptions: ...

class SafetensorsTensorInfo:
    name: str
    dtype: str
    shape: List[int]
    data_offsets: Tuple[int, int]

class SafetensorsHeader:
    header_len: int
    data_start: int
    file_size: int
    metadata: Dict[str, str]
    tensors: Dict[str, SafetensorsTensorInfo]

def read_safetensors_header(path: PathLike) -> SafetensorsHeader: ...
def permute_rope_interleaved_to_hf(
    weights: Any, n_heads: int, head_dim: int, d_model: int
) -> np.ndarray[Any, np.dtype[np.float32]]: ...
def permute_rope_hf_to_interleaved(
    weights: Any, n_heads: int, head_dim: int, d_model: int
) -> np.ndarray[Any, np.dtype[np.float32]]: ...

class RematPolicy:
    @staticmethod
    def none() -> RematPolicy: ...
    @staticmethod
    def cheap_remat() -> RematPolicy: ...
    @staticmethod
    def every_k(k: int) -> RematPolicy: ...
    @staticmethod
    def full() -> RematPolicy: ...
    @staticmethod
    def auto_budget(budget_bytes: int) -> RematPolicy: ...
    def label(self) -> str: ...
    def saves_layer_work(self, layer_idx: int) -> bool: ...
    def saves_cheap_acts(self) -> bool: ...

IGNORE_TARGET_ID: int

def kv_cache_bytes(
    n_layers: int, batch: int, max_seq: int, n_kv_heads: int, head_dim: int
) -> int: ...

class Transformer4BitConfig:
    vocab_size: int
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ffn: int
    q4_group_size: int
    batch_size: int
    seq_len: int
    streaming_optimizer: bool
    f16_gate_up: bool
    f16_residual: bool
    arch: TargetArch
    optimizer_kind: OptimizerKind
    q4_embeddings: bool
    tie_embeddings: bool
    max_host_ram_bytes: Optional[int]
    no_rope_layer_interval: Optional[int]
    lm_head_vocab_tile: int
    rope_theta: float
    rms_eps: float
    inference_only: bool
    skip_weight_init: bool
    qk_norm: bool
    def __init__(
        self,
        vocab_size: int,
        n_layers: int,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        d_ffn: int,
        q4_group_size: int = 32,
        batch_size: int = 1,
        seq_len: int = 128,
        rope_theta: float = 10000.0,
        rms_eps: float = 1e-5,
        checkpoint_layers: bool = False,
        remat_policy: Optional[RematPolicy] = None,
        streaming_optimizer: bool = False,
        f16_gate_up: bool = True,
        f16_residual: bool = True,
        lm_head_chunk_tokens: int = 2048,
        num_slots: int = 1,
        arch: Optional[Union[TargetArch, str]] = None,
        optimizer_kind: OptimizerKind = ...,
        q4_embeddings: bool = False,
        tie_embeddings: bool = False,
        max_host_ram_bytes: Optional[int] = None,
        no_rope_layer_interval: Optional[int] = None,
        lm_head_vocab_tile: int = 0,
        inference_only: bool = False,
        skip_weight_init: bool = False,
        qk_norm: bool = False,
    ) -> None: ...
    @staticmethod
    def preset_100m(
        batch_size: int,
        seq_len: int,
        checkpoint_layers: bool = False,
        arch: Optional[Union[TargetArch, str]] = None,
    ) -> Transformer4BitConfig: ...
    @staticmethod
    def preset_100m_with_policy(
        batch_size: int,
        seq_len: int,
        policy: RematPolicy,
        arch: Optional[Union[TargetArch, str]] = None,
    ) -> Transformer4BitConfig: ...
    @staticmethod
    def preset_smollm3_3b(
        batch_size: int,
        seq_len: int,
        arch: Optional[Union[TargetArch, str]] = None,
    ) -> Transformer4BitConfig: ...
    def with_streaming_optimizer(self, enabled: bool) -> Transformer4BitConfig: ...
    def with_f16_gate_up(self, enabled: bool) -> Transformer4BitConfig: ...
    def with_f16_residual(self, enabled: bool) -> Transformer4BitConfig: ...
    def with_remat_policy(self, policy: RematPolicy) -> Transformer4BitConfig: ...
    def with_lm_head_chunk_tokens(self, chunk_tokens: int) -> Transformer4BitConfig: ...
    def with_arch(self, arch: Union[TargetArch, str]) -> Transformer4BitConfig: ...
    def with_optimizer_kind(self, kind: OptimizerKind) -> Transformer4BitConfig: ...
    def with_q4_embeddings(self, enabled: bool) -> Transformer4BitConfig: ...
    def with_tie_embeddings(self, enabled: bool) -> Transformer4BitConfig: ...
    def with_max_host_ram_bytes(self, max_bytes: Optional[int]) -> Transformer4BitConfig: ...
    def with_no_rope_layer_interval(self, interval: Optional[int]) -> Transformer4BitConfig: ...
    def with_lm_head_vocab_tile(self, tile_rows: int) -> Transformer4BitConfig: ...
    def with_inference_only(self, enabled: bool) -> Transformer4BitConfig: ...
    def with_skip_weight_init(self, enabled: bool) -> Transformer4BitConfig: ...
    def with_qk_norm(self, enabled: bool) -> Transformer4BitConfig: ...
    def is_nope_layer(self, layer_idx: int) -> bool: ...
    def effective_lm_head_vocab_tile(self) -> Optional[int]: ...
    def validate(self) -> None: ...
    def d_q(self) -> int: ...
    def d_kv(self) -> int: ...
    def d_qkv(self) -> int: ...
    def num_tokens(self) -> int: ...
    def param_count(self) -> Tuple[int, int, int]: ...
    def estimated_flops_per_step(self) -> float: ...

class TransformerVramStats:
    region1_weights_bytes: int
    region1_grad_bytes: int
    region1_opt_bytes: int
    region2_saved_bytes: int
    region3_transient_bytes: int
    total_vram_bytes: int
    total_vram_mib: float
    def summary(self) -> str: ...

class TransformerMemoryStats:
    vram: TransformerVramStats
    host_opt_bytes: int
    host_staging_bytes: int
    total_host_bytes: int
    total_vram_mib: float
    host_opt_mib: float
    host_staging_mib: float
    total_host_mib: float
    def summary(self) -> str: ...

def plan_transformer_memory(cfg: Transformer4BitConfig) -> TransformerMemoryStats: ...

class StepProfile:
    loss: float
    total_ms: float
    fwd_gemm_ms: float
    fwd_attn_ms: float
    lm_head_ce_ms: float
    bwd_attn_ms: float
    bwd_dx_ms: float
    bwd_dw_ms: float
    norms_swiglu_ms: float
    optimizer_ms: float
    def summary(self) -> str: ...

class TransformerKernelStat:
    name: str
    jit_stats: JitStats
    occupancy: Optional[OccupancyInfo]
    threads_per_block: int
    smem_bytes: int

class WeightedStepResult:
    loss: float
    logprobs: np.ndarray[Any, np.dtype[np.float32]]
    entropies: np.ndarray[Any, np.dtype[np.float32]]
    valid_tokens: int

class EvalLogprobsResult:
    mean_loss: float
    logprobs: np.ndarray[Any, np.dtype[np.float32]]
    entropies: np.ndarray[Any, np.dtype[np.float32]]
    valid_tokens: int

class ApplyGradsResult:
    raw_grad_norm: float
    scaled_grad_norm: float
    effective_scale: float
    clipped: bool
    microbatches: int

class GenerateConfig:
    max_new_tokens: int
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    stop_token_ids: List[int]
    seed: int
    max_kv_len: int
    def __init__(
        self,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        stop_token_ids: Optional[Sequence[int]] = None,
        seed: int = 42,
        max_kv_len: int = 0,
    ) -> None: ...

class GenerateBatchResult:
    sequences: List[List[int]]
    token_logprobs: List[List[float]]
    stopped_by_eos: List[bool]
    kv_cache_bytes: int
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> List[int]: ...

class Transformer4BitEngine:
    config: Transformer4BitConfig
    memory_stats: TransformerMemoryStats
    is_inference_only: bool
    def __init__(self, ctx: DeviceContext, cfg: Transformer4BitConfig) -> None: ...
    def region1_weights_bytes(self) -> int: ...
    def export_raw_weights(self, stream: Optional[GpuStream] = None) -> bytes: ...
    def import_raw_weights(
        self, data: Union[bytes, bytearray, memoryview, Any], stream: Optional[GpuStream] = None
    ) -> None: ...
    def effective_remat_policy(self) -> RematPolicy: ...
    def effective_lm_head_chunk_tokens(self) -> int: ...
    def vram_stats(self) -> TransformerVramStats: ...
    def jit_kernel_stats(self) -> List[TransformerKernelStat]: ...
    def has_persistent_grads(self) -> bool: ...
    def weight_descriptors(self) -> List[TransformerTensorDesc]: ...
    def weight_descriptor(self, name: str) -> Optional[TransformerTensorDesc]: ...
    def train_step(self, tokens: Any, targets: Any, opt: AdamWParams) -> float: ...
    def train_step_profiled(self, tokens: Any, targets: Any, opt: AdamWParams) -> StepProfile: ...
    def eval_loss(self, tokens: Any, targets: Any) -> float: ...
    def forward_backward(self, tokens: Any, targets: Any) -> float: ...
    def download_weight_bytes(self, name: str, stream: Optional[GpuStream] = None) -> bytes: ...
    def download_weight_numpy(
        self, name: str, stream: Optional[GpuStream] = None
    ) -> Union[np.ndarray[Any, np.dtype[np.float32]], bytes]: ...
    def download_weight_dequantized(
        self, name: str, stream: Optional[GpuStream] = None
    ) -> Union[np.ndarray[Any, np.dtype[np.float32]], bytes]: ...
    def upload_weight_bytes(
        self, name: str, data: Any, stream: Optional[GpuStream] = None
    ) -> None: ...
    def download_optimizer_state(
        self, name: str, stream: Optional[GpuStream] = None
    ) -> Tuple[bytes, bytes]: ...
    def download_optimizer_state_numpy(
        self, name: str, stream: Optional[GpuStream] = None
    ) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...
    def upload_optimizer_state(
        self, name: str, m_data: Any, v_data: Any, stream: Optional[GpuStream] = None
    ) -> None: ...
    def zero_optimizer_states(self, stream: Optional[GpuStream] = None) -> None: ...
    def download_grad_bytes(
        self, name: str, stream: Optional[GpuStream] = None
    ) -> Optional[bytes]: ...
    def download_grad_numpy(
        self, name: str, stream: Optional[GpuStream] = None
    ) -> Optional[np.ndarray[Any, np.dtype[np.float32]]]: ...
    def upload_grad_bytes(
        self, name: str, data: Any, stream: Optional[GpuStream] = None
    ) -> None: ...
    def zero_grads(self, stream: Optional[GpuStream] = None) -> None: ...
    def save_checkpoint(
        self, path: PathLike, meta: TrainingCheckpointMeta, stream: Optional[GpuStream] = None
    ) -> CheckpointHeader: ...
    def save_checkpoint_with_mode(
        self,
        path: PathLike,
        mode: CheckpointMode,
        meta: TrainingCheckpointMeta,
        stream: Optional[GpuStream] = None,
    ) -> CheckpointHeader: ...
    def save_weights(
        self, path: PathLike, stream: Optional[GpuStream] = None
    ) -> CheckpointHeader: ...
    def load_checkpoint(
        self, path: PathLike, stream: Optional[GpuStream] = None
    ) -> LoadedCheckpoint: ...
    def load_checkpoint_with_options(
        self,
        path: PathLike,
        options: LoadCheckpointOptions,
        stream: Optional[GpuStream] = None,
    ) -> LoadedCheckpoint: ...
    def load_weights(
        self, path: PathLike, stream: Optional[GpuStream] = None
    ) -> LoadedCheckpoint: ...
    def export_gguf(
        self, path: PathLike, opts: GgufExportOptions, stream: Optional[GpuStream] = None
    ) -> GgufFileInfo: ...
    def import_gguf(self, path: PathLike, stream: Optional[GpuStream] = None) -> GgufFileInfo: ...
    def hf_config_json(self) -> str: ...
    def export_safetensors(
        self, path: PathLike, opts: SafetensorsExportOptions, stream: Optional[GpuStream] = None
    ) -> SafetensorsHeader: ...
    def import_safetensors(
        self, path: PathLike, permute_rope_from_hf: bool = True, stream: Optional[GpuStream] = None
    ) -> SafetensorsHeader: ...
    def import_safetensors_dir(
        self, dir: PathLike, permute_rope_from_hf: bool = True, stream: Optional[GpuStream] = None
    ) -> int: ...
    def init_host_grad_accum(self, max_host_bytes: Optional[int] = None) -> int: ...
    def drop_host_grad_accum(self) -> None: ...
    def has_host_grad_accum(self) -> bool: ...
    def host_grad_accum_bytes(self) -> int: ...
    def accumulated_microbatches(self) -> int: ...
    def zero_accumulated_grads(self) -> None: ...
    def eval_token_logprobs(self, tokens: Any, targets: Any) -> EvalLogprobsResult: ...
    def eval_loss_masked(self, tokens: Any, targets: Any) -> float: ...
    def train_step_weighted(
        self, tokens: Any, targets: Any, token_weights: Any, opt: AdamWParams
    ) -> WeightedStepResult: ...
    def accumulate_microbatch(
        self, tokens: Any, targets: Any, token_weights: Optional[Any] = None
    ) -> WeightedStepResult: ...
    def apply_accumulated_grads(
        self,
        opt: AdamWParams,
        grad_scale: float = 1.0,
        max_grad_norm: Optional[float] = None,
    ) -> ApplyGradsResult: ...
    def generate_batch(
        self,
        prompts: Sequence[Sequence[int]],
        config: Optional[GenerateConfig] = None,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        stop_token_ids: Optional[Sequence[int]] = None,
        eos_token_ids: Optional[Sequence[int]] = None,
        seed: int = 42,
        max_kv_len: int = 0,
    ) -> GenerateBatchResult: ...

class SampleConfig:
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repetition_penalty: float
    stop_token_ids: List[int]
    seed: int
    def __init__(
        self,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        stop_token_ids: Optional[Sequence[int]] = None,
        seed: int = 42,
    ) -> None: ...
    @classmethod
    def greedy(cls) -> SampleConfig: ...
    def validate(self) -> None: ...

class PrefillStats:
    prompt_tokens: int
    reused_tokens: int
    prefilled_tokens: int
    kv_len: int
    prefill_ms: float

class DecodeStepOutput:
    token_id: int
    logprob: float
    entropy: float
    is_stop: bool
    kv_len: int

class DecodeSession:
    max_kv_len: int
    kv_len: int
    kv_cache_bytes: int
    pinned_prefix_len: int
    cached_tokens: List[int]
    has_last_logits: bool
    def __init__(
        self,
        ctx: DeviceContext,
        engine: Transformer4BitEngine,
        max_kv_len: int,
    ) -> None: ...
    def set_pinned_prefix_len(self, length: int) -> None: ...
    def reset(self) -> None: ...
    def reset_seed(self, seed: int) -> None: ...
    def truncate(self, new_len: int) -> None: ...
    def prefill(
        self,
        engine: Transformer4BitEngine,
        ctx: DeviceContext,
        prompt_tokens: Sequence[int],
        chunk_size: Optional[int] = None,
    ) -> PrefillStats: ...
    def compact_suffix(
        self,
        engine: Transformer4BitEngine,
        ctx: DeviceContext,
        new_tokens: Sequence[int],
        chunk_size: Optional[int] = None,
    ) -> PrefillStats: ...
    def step(
        self,
        engine: Transformer4BitEngine,
        ctx: DeviceContext,
        sample_cfg: Optional[SampleConfig] = None,
    ) -> DecodeStepOutput: ...
    def generate_stream(
        self,
        engine: Transformer4BitEngine,
        ctx: DeviceContext,
        prompt_tokens: Sequence[int],
        sample_cfg: Optional[SampleConfig] = None,
        max_new_tokens: int = 256,
        chunk_size: Optional[int] = None,
        on_token: Optional[Callable[[DecodeStepOutput], Optional[bool]]] = None,
    ) -> Tuple[PrefillStats, List[DecodeStepOutput]]: ...

def quantize_q4_host(values: Any, group_size: int) -> bytes: ...
def dequantize_q4_host(
    data: Any, numel: int, group_size: int
) -> np.ndarray[Any, np.dtype[np.float32]]: ...
def validate_q4_bytes(data: Any, numel: int, group_size: int) -> None: ...
