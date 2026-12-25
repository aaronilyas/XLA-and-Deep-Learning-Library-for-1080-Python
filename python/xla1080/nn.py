"""PyTorch-like composable symbolic modules lowering to static `xla_ir` graphs."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

from xla1080._core import (
    AutogradConfig,
    CompiledGraph,
    DType,
    DeviceContext,
    GemmEpilogue,
    PlannedTrainingStep,
    TargetArch,
    TrainingPlanConfig,
)
from xla1080.graph import GraphContext, SymTensor


class Module:
    """Base class for symbolic neural network modules."""

    def __init__(self, name: str = "") -> None:
        self.name = name

    def _pname(self, suffix: str) -> str:
        return f"{self.name}.{suffix}" if self.name else suffix

    def forward(self, ctx: GraphContext, x: SymTensor) -> SymTensor:  # pragma: no cover
        raise NotImplementedError

    def __call__(self, ctx: GraphContext, x: SymTensor) -> SymTensor:
        return self.forward(ctx, x)

    def compile(
        self,
        dev_ctx: DeviceContext,
        input_shape: Sequence[int],
        input_dtype: DType = DType.F32,
        arch: Optional[Union[TargetArch, str]] = None,
    ) -> CompiledGraph:
        gc = GraphContext()
        x = gc.input("x", input_shape, input_dtype)
        y = self.forward(gc, x)
        return y.compile(dev_ctx, arch=arch)

    def compile_training(
        self,
        dev_ctx: DeviceContext,
        input_shape: Sequence[int],
        autograd_factory,
        vram_budget_bytes: int = 256 * 1024 * 1024,
        arch: Optional[Union[TargetArch, str]] = None,
        num_activation_slots: int = 1,
        include_adamw_states: bool = False,
    ) -> PlannedTrainingStep:
        gc = GraphContext()
        x = gc.input("x", input_shape, DType.F32)
        y = self.forward(gc, x)
        loss = y.sum(list(range(y.ndim)), keep_dims=False)
        ag_cfg: AutogradConfig = autograd_factory(loss.node_id)
        g = gc.build([loss])
        resolved_arch = arch if arch is not None else dev_ctx.default_arch()
        cfg = TrainingPlanConfig(
            autograd=ag_cfg,
            vram_budget_bytes=vram_budget_bytes,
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
