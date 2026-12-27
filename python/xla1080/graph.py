"""PyTorch-style symbolic tracing DSL lowering directly to `xla_ir.Graph`."""

from __future__ import annotations

from contextvars import ContextVar, Token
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
from xla1080._parsing import SizeLike, parse_bytes

ScalarOrTensor = Union["SymTensor", float, int]
DTypeLike = Union[DType, str]
IndexItem = Union[int, slice, "ellipsis"]

_CURRENT_GRAPH: ContextVar[Optional["GraphContext"]] = ContextVar(
    "xla1080_current_graph", default=None
)


def current_graph() -> Optional["GraphContext"]:
    """Return the active `GraphContext` inside a `with GraphContext() as gc:` block, if any."""
    return _CURRENT_GRAPH.get()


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


def _resolve_axes(
    ndim: int,
    axes: Optional[Union[int, Sequence[int]]],
    dim: Optional[Union[int, Sequence[int]]],
) -> List[int]:
    if axes is not None and dim is not None:
        raise ValueError("specify only one of `axes` or `dim`")
    raw = dim if dim is not None else axes
    if raw is None:
        return list(range(ndim))
    seq = [raw] if isinstance(raw, int) else list(raw)
    return [a if a >= 0 else ndim + a for a in seq]


class GraphContext:
    """Mutable tracing context backed by `xla1080._core.GraphBuilder`."""

    def __init__(self) -> None:
        self._builder = GraphBuilder()
        self._inputs: Dict[str, SymTensor] = {}
        self._params: Dict[str, SymTensor] = {}
        self._tokens: List[Token[Optional["GraphContext"]]] = []

    def __enter__(self) -> "GraphContext":
        self._tokens.append(_CURRENT_GRAPH.set(self))
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> bool:
        if self._tokens:
            _CURRENT_GRAPH.reset(self._tokens.pop())
        return False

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

    @property
    def T(self) -> "SymTensor":
        """Transpose the last two dimensions (PyTorch-style shorthand)."""
        return self.transpose(-2, -1)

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

    def __pow__(self, exponent: Union[int, float]) -> "SymTensor":
        if isinstance(exponent, bool) or not isinstance(exponent, (int, float)):
            return NotImplemented
        p = float(exponent)
        if p == 0.0:
            return self.ctx.full(1.0, self.shape)
        if p == 1.0:
            return self
        if p == 2.0:
            return self * self
        if p == 3.0:
            return (self * self) * self
        if p == -1.0:
            return self.recip()
        if p == 0.5:
            return self.sqrt()
        if p == -0.5:
            return self.rsqrt()
        return (self.log() * p).exp()

    def __getitem__(self, key: Union[IndexItem, Tuple[IndexItem, ...]]) -> "SymTensor":
        """Pythonic slicing (`x[:, :128]`, `x[0, 4:8]`, `x[..., :32]`) lowered to `slice` + `reshape`."""
        items: Tuple[IndexItem, ...] = key if isinstance(key, tuple) else (key,)
        sh = self.shape
        rank = len(sh)

        # Expand at most one Ellipsis
        n_ellipsis = sum(1 for item in items if item is Ellipsis)
        if n_ellipsis > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        if n_ellipsis == 1:
            idx = items.index(Ellipsis)
            explicit = len(items) - 1
            if explicit > rank:
                raise IndexError(f"too many indices for tensor of rank {rank}")
            fill = (slice(None),) * (rank - explicit)
            items = items[:idx] + fill + items[idx + 1 :]
        elif len(items) < rank:
            items = items + (slice(None),) * (rank - len(items))
        elif len(items) > rank:
            raise IndexError(f"too many indices for tensor of rank {rank}")

        ranges: List[Tuple[int, int]] = []
        squeeze_axes: List[int] = []
        for axis, (item, dim_len) in enumerate(zip(items, sh)):
            if isinstance(item, int) and not isinstance(item, bool):
                idx_val = item if item >= 0 else dim_len + item
                if idx_val < 0 or idx_val >= dim_len:
                    raise IndexError(f"index {item} out of bounds for axis {axis} with size {dim_len}")
                ranges.append((idx_val, idx_val + 1))
                squeeze_axes.append(axis)
            elif isinstance(item, slice):
                if item.step not in (None, 1):
                    raise ValueError(f"strided slice step={item.step} is not supported in xla-ir")
                start, stop, _ = item.indices(dim_len)
                if stop <= start:
                    raise ValueError(f"empty slice [{start}:{stop}] on axis {axis} is not supported")
                ranges.append((start, stop))
            else:
                raise TypeError(f"unsupported index type: {type(item).__name__}")

        out = self.slice(ranges)
        if squeeze_axes:
            new_shape = [d for i, d in enumerate(out.shape) if i not in squeeze_axes]
            if not new_shape:
                new_shape = [1]
            out = out.reshape(new_shape)
        return out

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

    def sum(
        self,
        axes: Optional[Union[int, Sequence[int]]] = None,
        keep_dims: bool = False,
        *,
        dim: Optional[Union[int, Sequence[int]]] = None,
        keepdim: Optional[bool] = None,
    ) -> "SymTensor":
        ax = _resolve_axes(self.ndim, axes, dim)
        kd = keep_dims if keepdim is None else keepdim
        return SymTensor(self.ctx, self.ctx._builder.sum(self.node_id, ax, kd))

    def mean(
        self,
        axes: Optional[Union[int, Sequence[int]]] = None,
        keep_dims: bool = False,
        *,
        dim: Optional[Union[int, Sequence[int]]] = None,
        keepdim: Optional[bool] = None,
    ) -> "SymTensor":
        ax = _resolve_axes(self.ndim, axes, dim)
        kd = keep_dims if keepdim is None else keepdim
        count = 1
        sh = self.shape
        for a in ax:
            count *= sh[a]
        return self.sum(ax, keep_dims=kd) * (1.0 / float(count))

    def max_reduce(
        self,
        axes: Optional[Union[int, Sequence[int]]] = None,
        keep_dims: bool = False,
        *,
        dim: Optional[Union[int, Sequence[int]]] = None,
        keepdim: Optional[bool] = None,
    ) -> "SymTensor":
        ax = _resolve_axes(self.ndim, axes, dim)
        kd = keep_dims if keepdim is None else keepdim
        return SymTensor(self.ctx, self.ctx._builder.max_reduce(self.node_id, ax, kd))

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

    def sqrt(self) -> "SymTensor":
        return self.rsqrt().recip()

    def recip(self) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.recip(self.node_id))

    def relu(self) -> "SymTensor":
        return self.max(0.0)

    def cast(self, dtype: DTypeLike) -> "SymTensor":
        return SymTensor(self.ctx, self.ctx._builder.cast(self.node_id, _resolve_dtype(dtype)))

    def where(self, on_true: ScalarOrTensor, on_false: ScalarOrTensor) -> "SymTensor":
        return self.ctx.where(self, on_true, on_false)

    def sigmoid(self) -> "SymTensor":
        return self.ctx.constant(1.0) / (self.ctx.constant(1.0) + (-self).exp())

    def silu(self) -> "SymTensor":
        return self * self.sigmoid()

    def gelu(self) -> "SymTensor":
        """QuickGELU (`x * sigmoid(1.702 * x)`) lowered into fusible elementwise IR ops."""
        return self * (self * 1.702).sigmoid()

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

    def softmax(self, axis: int = -1, *, dim: Optional[int] = None) -> "SymTensor":
        raw_ax = axis if dim is None else dim
        ax = raw_ax if raw_ax >= 0 else self.ndim + raw_ax
        m = self.max_reduce([ax], keep_dims=True)
        exps = (self - m).exp()
        denom = exps.sum([ax], keep_dims=True)
        return exps / denom

    def log_softmax(self, axis: int = -1, *, dim: Optional[int] = None) -> "SymTensor":
        raw_ax = axis if dim is None else dim
        ax = raw_ax if raw_ax >= 0 else self.ndim + raw_ax
        m = self.max_reduce([ax], keep_dims=True)
        shifted = self - m
        lse = shifted.exp().sum([ax], keep_dims=True).log()
        return shifted - lse

    def cross_entropy(
        self,
        target_one_hot: "SymTensor",
        axis: int = -1,
        *,
        dim: Optional[int] = None,
    ) -> "SymTensor":
        raw_ax = axis if dim is None else dim
        ax = raw_ax if raw_ax >= 0 else self.ndim + raw_ax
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
        vram_budget_bytes: SizeLike = 256 * 1024 * 1024,
        arch: Optional[Union[TargetArch, str]] = None,
        num_activation_slots: int = 1,
        extra_optimizer_bytes: int = 0,
        include_adamw_states: bool = False,
        remat_cheap_threshold_bytes_per_flop: Optional[float] = None,
    ) -> PlannedTrainingStep:
        g = self.ctx.build([self])
        resolved_arch = arch if arch is not None else ctx.target_arch
        cfg = TrainingPlanConfig(
            autograd=autograd,
            vram_budget_bytes=parse_bytes(vram_budget_bytes),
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
