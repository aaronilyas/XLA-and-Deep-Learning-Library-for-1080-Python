"""PyTorch-style symbolic tracing DSL lowering directly to `xla_ir.Graph`."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

from xla1080._core import (
    AutogradConfig,
    CompiledGraph,
    DType,
    DeviceContext,
    GemmEpilogue,
    Graph,
    GraphBuilder,
    NodeId,
    PlannedTrainingStep,
    TargetArch,
    TrainingPlanConfig,
)

ScalarOrTensor = Union["SymTensor", float, int]
DTypeLike = Union[DType, str]


def _resolve_dtype(dtype: Optional[DTypeLike]) -> DType:
    if dtype is None:
        return DType.F32
    if isinstance(dtype, DType):
        return dtype
    s = dtype.strip().lower()
    if s in ("f32", "float32"):
        return DType.F32
    if s in ("f16", "float16"):
        return DType.F16
    if s in ("i8", "int8"):
        return DType.I8
    if s.startswith("q4_g"):
        return DType.q4(int(s[4:]))
    raise ValueError(f"Unsupported DType: {dtype!r}")


class GraphContext:
    """Mutable tracing context backed by `xla1080._core.GraphBuilder`."""

    def __init__(self) -> None:
        self._builder = GraphBuilder()
        self._inputs: Dict[str, SymTensor] = {}
        self._params: Dict[str, SymTensor] = {}

    def input(self, name: str, shape: Sequence[int], dtype: Optional[DTypeLike] = None) -> "SymTensor":
        nid = self._builder.input(name, list(shape), _resolve_dtype(dtype))
        t = SymTensor(self, nid)
        self._inputs[name] = t
        return t

    def parameter(
        self,
        name: str,
        shape: Sequence[int],
        dtype: Optional[DTypeLike] = None,
        trainable: bool = True,
    ) -> "SymTensor":
        nid = self._builder.parameter(name, list(shape), _resolve_dtype(dtype), trainable)
        t = SymTensor(self, nid)
        self._params[name] = t
        return t

    def constant(self, value: float) -> "SymTensor":
        return SymTensor(self, self._builder.constant(float(value)))

    def full(self, value: float, shape: Sequence[int]) -> "SymTensor":
        return SymTensor(self, self._builder.full(float(value), list(shape)))

    def where(self, cond: "SymTensor", on_true: ScalarOrTensor, on_false: ScalarOrTensor) -> "SymTensor":
        t = self._coerce(on_true)
        f = self._coerce(on_false)
        return SymTensor(self, self._builder.where_op(cond.node_id, t.node_id, f.node_id))

    def _coerce(self, x: ScalarOrTensor) -> "SymTensor":
        if isinstance(x, SymTensor):
            if x.ctx is not self:
                raise ValueError("Cannot mix SymTensors from different GraphContexts")
            return x
        return self.constant(float(x))

    def build(self, outputs: Union["SymTensor", Sequence["SymTensor"]]) -> Graph:
        if isinstance(outputs, SymTensor):
            out_ids = [outputs.node_id]
        else:
            out_ids = [o.node_id for o in outputs]
        return self._builder.build(out_ids)

    @property
    def inputs(self) -> Dict[str, SymTensor]:
        return dict(self._inputs)

    @property
    def parameters(self) -> Dict[str, SymTensor]:
        return dict(self._params)


class SymTensor:
    """Symbolic SSA value in a `GraphContext` with PyTorch-style operator overloading."""

    def __init__(self, ctx: GraphContext, node_id: NodeId) -> None:
        self.ctx = ctx
        self.node_id = node_id

    @property
    def meta(self):
        return self.ctx._builder.meta(self.node_id)

    @property
    def shape(self) -> List[int]:
        return self.meta.shape

    @property
    def dtype(self) -> DType:
        return self.meta.dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def _bin(self, other: ScalarOrTensor, op_name: str) -> "SymTensor":
        rhs = self.ctx._coerce(other)
        nid = getattr(self.ctx._builder, op_name)(self.node_id, rhs.node_id)
        return SymTensor(self.ctx, nid)

    def __add__(self, other: ScalarOrTensor) -> "SymTensor":
        return self._bin(other, "add")

    def __radd__(self, other: ScalarOrTensor) -> "SymTensor":
        return self.ctx._coerce(other).__add__(self)

    def __sub__(self, other: ScalarOrTensor) -> "SymTensor":
        return self._bin(other, "sub")

    def __rsub__(self, other: ScalarOrTensor) -> "SymTensor":
        return self.ctx._coerce(other).__sub__(self)

    def __mul__(self, other: ScalarOrTensor) -> "SymTensor":
        return self._bin(other, "mul")

    def __rmul__(self, other: ScalarOrTensor) -> "SymTensor":
        return self.ctx._coerce(other).__mul__(self)

    def __truediv__(self, other: ScalarOrTensor) -> "SymTensor":
        return self._bin(other, "div")

    def __rtruediv__(self, other: ScalarOrTensor) -> "SymTensor":
        return self.ctx._coerce(other).__truediv__(self)

    def __neg__(self) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.neg(self.node_id))

    def __matmul__(self, other: "SymTensor") -> "SymTensor":
        return self.gemm(other)

    def gemm(
        self,
        rhs: "SymTensor",
        transpose_lhs: bool = False,
        transpose_rhs: bool = False,
        epilogue: Optional[GemmEpilogue] = None,
    ) -> "SymTensor":
        rhs = self.ctx._coerce(rhs)
        nid = self.ctx._builder.gemm(
            self.node_id, rhs.node_id, transpose_lhs, transpose_rhs, epilogue
        )
        return SymTensor(self.ctx, nid)

    def reshape(self, shape: Sequence[int]) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.reshape(self.node_id, list(shape)))

    def permute(self, dims: Sequence[int]) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.permute(self.node_id, list(dims)))

    def transpose(self, dim0: int = -2, dim1: int = -1) -> "SymTensor":
        rank = self.ndim
        d0 = dim0 if dim0 >= 0 else rank + dim0
        d1 = dim1 if dim1 >= 0 else rank + dim1
        dims = list(range(rank))
        dims[d0], dims[d1] = dims[d1], dims[d0]
        return self.permute(dims)

    def slice(self, ranges: Sequence[Tuple[int, int]]) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.slice(self.node_id, list(ranges)))

    def broadcast_to(self, shape: Sequence[int]) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.broadcast(self.node_id, list(shape)))

    def pad(self, padding: Sequence[Tuple[int, int]], value: float = 0.0) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.pad(self.node_id, list(padding), float(value)))

    def sum(self, axes: Union[int, Sequence[int]], keep_dims: bool = False) -> "SymTensor":
        ax = [axes] if isinstance(axes, int) else [a if a >= 0 else self.ndim + a for a in axes]
        return SymTensor(self.ctx, self.ctx._builder.sum(self.node_id, ax, keep_dims))

    def mean(self, axes: Union[int, Sequence[int]], keep_dims: bool = False) -> "SymTensor":
        ax = [axes] if isinstance(axes, int) else [a if a >= 0 else self.ndim + a for a in axes]
        count = 1
        sh = self.shape
        for a in ax:
            count *= sh[a]
        return self.sum(ax, keep_dims=keep_dims) * (1.0 / float(count))

    def max_reduce(self, axes: Union[int, Sequence[int]], keep_dims: bool = False) -> "SymTensor":
        ax = [axes] if isinstance(axes, int) else [a if a >= 0 else self.ndim + a for a in axes]
        return SymTensor(self.ctx, self.ctx._builder.max_reduce(self.node_id, ax, keep_dims))

    def max(self, other: ScalarOrTensor) -> "SymTensor":
        return self._bin(other, "max")

    def maximum(self, other: ScalarOrTensor) -> "SymTensor":
        return self.max(other)

    def exp(self) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.exp(self.node_id))

    def log(self) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.log(self.node_id))

    def rsqrt(self) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.rsqrt(self.node_id))

    def recip(self) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.recip(self.node_id))

    def cast(self, dtype: DTypeLike) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.cast(self.node_id, _resolve_dtype(dtype)))

    def where(self, on_true: ScalarOrTensor, on_false: ScalarOrTensor) -> "SymTensor":
        return self.ctx.where(self, on_true, on_false)

    def sigmoid(self) -> "SymTensor":
        return self.ctx.constant(1.0) / (self.ctx.constant(1.0) + (-self).exp())

    def silu(self) -> "SymTensor":
        return self * self.sigmoid()

    def rmsnorm(self, weight: Optional["SymTensor"] = None, eps: float = 1e-5) -> "SymTensor":
        axis = self.ndim - 1
        d = self.shape[axis]
        x2 = self * self
        mean_x2 = x2.sum([axis], keep_dims=True) * (1.0 / float(d))
        inv_rms = (mean_x2 + eps).rsqrt()
        normed = self * inv_rms
        if weight is not None:
            normed = normed * weight
        return normed

    def softmax(self, axis: int = -1) -> "SymTensor":
        ax = axis if axis >= 0 else self.ndim + axis
        m = self.max_reduce([ax], keep_dims=True)
        exps = (self - m).exp()
        denom = exps.sum([ax], keep_dims=True)
        return exps / denom

    def log_softmax(self, axis: int = -1) -> "SymTensor":
        ax = axis if axis >= 0 else self.ndim + axis
        m = self.max_reduce([ax], keep_dims=True)
        shifted = self - m
        lse = shifted.exp().sum([ax], keep_dims=True).log()
        return shifted - lse

    def cross_entropy(self, target_one_hot: "SymTensor", axis: int = -1) -> "SymTensor":
        ax = axis if axis >= 0 else self.ndim + axis
        log_probs = self.log_softmax(axis=ax)
        return -(target_one_hot * log_probs).sum([ax], keep_dims=False)

    def compile(
        self,
        ctx: DeviceContext,
        arch: Optional[Union[TargetArch, str]] = None,
    ) -> CompiledGraph:
        g = self.ctx.build([self])
        return CompiledGraph.compile(ctx, g, arch=arch)

    def compile_training(
        self,
        ctx: DeviceContext,
        autograd: AutogradConfig,
        vram_budget_bytes: int = 256 * 1024 * 1024,
        arch: Optional[Union[TargetArch, str]] = None,
        num_activation_slots: int = 1,
        extra_optimizer_bytes: int = 0,
        include_adamw_states: bool = False,
        remat_cheap_threshold_bytes_per_flop: Optional[float] = None,
    ) -> PlannedTrainingStep:
        g = self.ctx.build([self])
        resolved_arch = arch if arch is not None else ctx.default_arch()
        cfg = TrainingPlanConfig(
            autograd=autograd,
            vram_budget_bytes=vram_budget_bytes,
            arch=resolved_arch,
            num_activation_slots=num_activation_slots,
            extra_optimizer_bytes=extra_optimizer_bytes,
            include_adamw_states=include_adamw_states,
            remat_cheap_threshold_bytes_per_flop=remat_cheap_threshold_bytes_per_flop,
        )
        return PlannedTrainingStep.compile(ctx, g, cfg)

    def __repr__(self) -> str:
        return f"SymTensor(id={self.node_id}, shape={self.shape}, dtype={self.dtype})"


def Input(
    ctx: GraphContext,
    name: str,
    shape: Sequence[int],
    dtype: Optional[DTypeLike] = None,
) -> SymTensor:
    return ctx.input(name, shape, dtype=dtype)


def Parameter(
    ctx: GraphContext,
    name: str,
    shape: Sequence[int],
    dtype: Optional[DTypeLike] = None,
    trainable: bool = True,
) -> SymTensor:
    return ctx.parameter(name, shape, dtype=dtype, trainable=trainable)
