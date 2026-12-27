"""PyTorch-like composable symbolic modules lowering to static `xla_ir` graphs."""

from __future__ import annotations

from typing import Callable, List, Mapping, Optional, Sequence, Union, overload

import numpy as np

from xla1080._core import (
    AutogradConfig,
    CompiledGraph,
    DType,
    DecoupleStrategy,
    DeviceContext,
    GemmEpilogue,
    GpuStream,
    NodeId,
    PlannedTrainingStep,
    TargetArch,
    TrainingPlanConfig,
    quantize_q4_bytes,
)
from xla1080._parsing import SizeLike, parse_bytes
from xla1080.graph import GraphContext, SymTensor


def _resolve_decouple(decouple: Union[DecoupleStrategy, str]) -> DecoupleStrategy:
    if isinstance(decouple, DecoupleStrategy):
        return decouple
    s = decouple.strip().lower().replace("-", "_")
    if s in ("zero_bubble", "zero_bubble_bridged", "bridged"):
        return DecoupleStrategy.ZeroBubbleBridged
    if s == "standalone":
        return DecoupleStrategy.Standalone
    raise ValueError(f"unsupported decouple strategy {decouple!r}; expected 'zero_bubble' or 'standalone'")


def load_state_dict(
    step: PlannedTrainingStep,
    state_dict: Mapping[str, Union[np.ndarray, bytes, bytearray, memoryview]],
    stream: Optional[GpuStream] = None,
) -> None:
    """Upload named parameters into a `PlannedTrainingStep`, auto-quantizing `float32` arrays for `Q4Block` params."""
    for name, value in state_dict.items():
        buf = step.param_buffer(name)
        dt = buf.dtype
        if (
            isinstance(value, np.ndarray)
            and value.dtype == np.float32
            and isinstance(dt, DType)
            and dt.is_q4
        ):
            g = dt.group_size
            assert g is not None
            payload: Union[np.ndarray, bytes, bytearray, memoryview] = quantize_q4_bytes(
                np.ascontiguousarray(value, dtype=np.float32), g
            )
        else:
            payload = value
        step.upload_parameter(name, payload, stream=stream)


class Module:
    """Base class for symbolic neural network modules.

    Supports both PyTorch-style `mod(x)` (automatically using `x.ctx`) and explicit `mod(ctx, x)`.
    """

    def __init__(self, name: str = "") -> None:
        self.name = name

    def _pname(self, suffix: str) -> str:
        return f"{self.name}.{suffix}" if self.name else suffix

    def forward(self, ctx: GraphContext, x: SymTensor) -> SymTensor:  # pragma: no cover
        raise NotImplementedError

    @overload
    def __call__(self, x: SymTensor, /) -> SymTensor: ...

    @overload
    def __call__(self, ctx: GraphContext, x: SymTensor, /) -> SymTensor: ...

    def __call__(self, first: Union[GraphContext, SymTensor], second: Optional[SymTensor] = None) -> SymTensor:
        if second is None:
            if not isinstance(first, SymTensor):
                raise TypeError("Module(x) expects a SymTensor (or pass Module(ctx, x))")
            return self.forward(first.ctx, first)
        if not isinstance(first, GraphContext):
            raise TypeError("Module(ctx, x) expects GraphContext as the first argument")
        return self.forward(first, second)

    def compile(
        self,
        dev_ctx: DeviceContext,
        input_shape: Sequence[int],
        input_dtype: DType = DType.F32,
        arch: Optional[Union[TargetArch, str]] = None,
    ) -> CompiledGraph:
        gc = GraphContext()
        x = gc.input("x", input_shape, input_dtype)
        y = self(x)
        return y.compile(dev_ctx, arch=arch)

    def compile_training(
        self,
        dev_ctx: DeviceContext,
        input_shape: Sequence[int],
        autograd_factory: Optional[Callable[[NodeId], AutogradConfig]] = None,
        vram_budget_bytes: SizeLike = 256 * 1024 * 1024,
        arch: Optional[Union[TargetArch, str]] = None,
        num_activation_slots: int = 1,
        include_adamw_states: bool = False,
        *,
        mode: str = "qlora",
        decouple: Union[DecoupleStrategy, str] = DecoupleStrategy.ZeroBubbleBridged,
        vram_budget: Optional[SizeLike] = None,
    ) -> PlannedTrainingStep:
        gc = GraphContext()
        x = gc.input("x", input_shape, DType.F32)
        y = self(x)
        loss = y.sum(list(range(y.ndim)), keep_dims=False)
        if autograd_factory is not None:
            ag_cfg = autograd_factory(loss.node_id)
        else:
            m = mode.strip().lower().replace("-", "_")
            dec = _resolve_decouple(decouple)
            if m == "qlora":
                ag_cfg = AutogradConfig.qlora(loss.node_id).with_decouple(dec)
            elif m in ("ste", "pretrain", "q4_ste", "pretrain_q4_ste"):
                ag_cfg = AutogradConfig.pretrain_q4_ste(loss.node_id).with_decouple(dec)
            else:
                raise ValueError(f"unsupported training mode {mode!r}; expected 'qlora' or 'ste'")
        g = gc.build([loss])
        resolved_arch = arch if arch is not None else dev_ctx.target_arch
        budget = parse_bytes(vram_budget if vram_budget is not None else vram_budget_bytes)
        cfg = TrainingPlanConfig(
            autograd=ag_cfg,
            vram_budget_bytes=budget,
            arch=resolved_arch,
            num_activation_slots=num_activation_slots,
            include_adamw_states=include_adamw_states,
        )
        return PlannedTrainingStep.compile(dev_ctx, g, cfg)


class Linear(Module):
    """FP32 dense linear projection `x @ weight^T (+ bias)`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        trainable: bool = True,
        name: str = "",
        silu: bool = False,
    ) -> None:
        super().__init__(name)
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        self.trainable = trainable
        self.use_silu = silu

    def forward(self, ctx: GraphContext, x: SymTensor) -> SymTensor:
        w = ctx.parameter(
            self._pname("weight"),
            [self.out_features, self.in_features],
            DType.F32,
            trainable=self.trainable,
        )
        if self.use_bias:
            b = ctx.parameter(
                self._pname("bias"),
                [self.out_features],
                DType.F32,
                trainable=self.trainable,
            )
            ep = GemmEpilogue.bias_silu(b.node_id) if self.use_silu else GemmEpilogue.bias(b.node_id)
        else:
            ep = GemmEpilogue.silu() if self.use_silu else GemmEpilogue.none()
        return x.gemm(w, transpose_lhs=False, transpose_rhs=True, epilogue=ep)


class Q4Linear(Module):
    """4-bit planar `Q4Block` linear projection `x @ weight_q4^T (+ bias)`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 32,
        bias: bool = False,
        trainable: bool = False,
        name: str = "",
        silu: bool = False,
    ) -> None:
        super().__init__(name)
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.use_bias = bias
        self.trainable = trainable
        self.use_silu = silu

    def forward(self, ctx: GraphContext, x: SymTensor) -> SymTensor:
        w = ctx.parameter(
            self._pname("weight"),
            [self.out_features, self.in_features],
            DType.q4(self.group_size),
            trainable=self.trainable,
        )
        if self.use_bias:
            b = ctx.parameter(
                self._pname("bias"),
                [self.out_features],
                DType.F32,
                trainable=True,
            )
            ep = GemmEpilogue.bias_silu(b.node_id) if self.use_silu else GemmEpilogue.bias(b.node_id)
        else:
            ep = GemmEpilogue.silu() if self.use_silu else GemmEpilogue.none()
        return x.gemm(w, transpose_lhs=False, transpose_rhs=True, epilogue=ep)


class LoRALinear(Module):
    """Frozen `Q4Block` base linear layer with trainable FP32 LoRA adapter `(x @ A^T) @ B^T * scale`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: Optional[float] = None,
        group_size: int = 32,
        name: str = "",
    ) -> None:
        super().__init__(name)
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = float(alpha if alpha is not None else rank) / float(rank)
        self.group_size = group_size

    def forward(self, ctx: GraphContext, x: SymTensor) -> SymTensor:
        w_base = ctx.parameter(
            self._pname("weight"),
            [self.out_features, self.in_features],
            DType.q4(self.group_size),
            trainable=False,
        )
        lora_a = ctx.parameter(
            self._pname("lora_a"),
            [self.rank, self.in_features],
            DType.F32,
            trainable=True,
        )
        lora_b = ctx.parameter(
            self._pname("lora_b"),
            [self.out_features, self.rank],
            DType.F32,
            trainable=True,
        )
        base = x.gemm(w_base, transpose_lhs=False, transpose_rhs=True)
        h = x.gemm(lora_a, transpose_lhs=False, transpose_rhs=True)
        delta = h.gemm(lora_b, transpose_lhs=False, transpose_rhs=True) * self.scaling
        return base + delta


class RMSNorm(Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-5, name: str = "") -> None:
        super().__init__(name)
        self.dim = dim
        self.eps = eps

    def forward(self, ctx: GraphContext, x: SymTensor) -> SymTensor:
        gamma = ctx.parameter(self._pname("weight"), [self.dim], DType.F32, trainable=True)
        return x.rmsnorm(weight=gamma, eps=self.eps)


class SwiGLU(Module):
    """SwiGLU feed-forward block: `(SiLU(x @ W_gate^T) * (x @ W_up^T)) @ W_down^T`."""

    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        use_q4: bool = False,
        group_size: int = 32,
        trainable_q4: bool = False,
        name: str = "",
    ) -> None:
        super().__init__(name)
        if use_q4:
            self.gate = Q4Linear(
                d_model, d_ffn, group_size=group_size, trainable=trainable_q4, name=self._pname("gate"), silu=True
            )
            self.up = Q4Linear(
                d_model, d_ffn, group_size=group_size, trainable=trainable_q4, name=self._pname("up")
            )
            self.down = Q4Linear(
                d_ffn, d_model, group_size=group_size, trainable=trainable_q4, name=self._pname("down")
            )
        else:
            self.gate = Linear(d_model, d_ffn, name=self._pname("gate"), silu=True)
            self.up = Linear(d_model, d_ffn, name=self._pname("up"))
            self.down = Linear(d_ffn, d_model, name=self._pname("down"))

    def forward(self, ctx: GraphContext, x: SymTensor) -> SymTensor:
        return self.down(ctx, self.gate(ctx, x) * self.up(ctx, x))


class MLP(Module):
    """Two-layer SiLU MLP block."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        use_q4: bool = False,
        group_size: int = 32,
        trainable_q4: bool = False,
        name: str = "",
    ) -> None:
        super().__init__(name)
        if use_q4:
            self.fc1 = Q4Linear(
                in_features,
                hidden_features,
                group_size=group_size,
                trainable=trainable_q4,
                name=self._pname("fc1"),
                silu=True,
            )
            self.fc2 = Q4Linear(
                hidden_features,
                out_features,
                group_size=group_size,
                trainable=trainable_q4,
                name=self._pname("fc2"),
            )
        else:
            self.fc1 = Linear(in_features, hidden_features, name=self._pname("fc1"), silu=True)
            self.fc2 = Linear(hidden_features, out_features, name=self._pname("fc2"))

    def forward(self, ctx: GraphContext, x: SymTensor) -> SymTensor:
        return self.fc2(ctx, self.fc1(ctx, x))


class Sequential(Module):
    """Ordered composition of symbolic `Module` instances."""

    def __init__(self, *modules: Module, name: str = "") -> None:
        super().__init__(name)
        self.modules: List[Module] = list(modules)

    def forward(self, ctx: GraphContext, x: SymTensor) -> SymTensor:
        out = x
        for idx, mod in enumerate(self.modules):
            if not mod.name:
                mod.name = self._pname(f"layer{idx}")
            out = mod(ctx, out)
        return out
