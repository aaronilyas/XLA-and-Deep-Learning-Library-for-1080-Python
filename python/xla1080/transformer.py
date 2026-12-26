"""Ergonomic wrapper around `Transformer4BitEngine`."""

from __future__ import annotations

import os
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from xla1080._core import (
    AdamWParams,
    CheckpointHeader,
    CheckpointMode,
    DeviceContext,
    GgufExportDType,
    GgufExportOptions,
    GgufFileInfo,
    GgufTokenizerMeta,
    GpuStream,
    LoadCheckpointOptions,
    LoadedCheckpoint,
    OptimizerKind,
    RematPolicy,
    SafetensorsDType,
    SafetensorsExportOptions,
    SafetensorsHeader,
    StepProfile,
    TargetArch,
    TrainingCheckpointMeta,
    Transformer4BitConfig,
    Transformer4BitEngine,
    TransformerKernelStat,
    TransformerMemoryStats,
    TransformerVramStats,
)

PathLike = Union[str, os.PathLike[str]]


def as_contiguous_tokens(arr: np.ndarray, expected_shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Explicit convenience helper converting an integer array to C-contiguous `np.uint32`."""
    out = np.ascontiguousarray(arr, dtype=np.uint32)
    if expected_shape is not None and out.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {out.shape}")
    return out


class TransformerTrainer:
    """High-level ergonomic manager around `Transformer4BitEngine`."""

    def __init__(self, ctx: DeviceContext, config: Transformer4BitConfig) -> None:
        self.ctx = ctx
        self.config = config
        self.engine = Transformer4BitEngine(ctx, config)
        self.step = 0

    @classmethod
    def preset_100m(
        cls,
        ctx: DeviceContext,
        batch_size: int,
        seq_len: int,
        policy: Optional[RematPolicy] = None,
        streaming_optimizer: bool = True,
        f16_gate_up: bool = True,
        f16_residual: bool = True,
        arch: Optional[TargetArch] = None,
        optimizer_kind: Optional[OptimizerKind] = None,
        q4_embeddings: bool = False,
        tie_embeddings: bool = False,
        max_host_ram_bytes: Optional[int] = None,
    ) -> "TransformerTrainer":
        resolved_arch = arch if arch is not None else (
            TargetArch.Sm61 if ctx.default_arch() == "sm_61" else TargetArch.Sm52
        )
        if policy is None:
            cfg = Transformer4BitConfig.preset_100m(batch_size, seq_len, False, resolved_arch)
        else:
            cfg = Transformer4BitConfig.preset_100m_with_policy(batch_size, seq_len, policy, resolved_arch)
        cfg = (
            cfg.with_streaming_optimizer(streaming_optimizer)
            .with_f16_gate_up(f16_gate_up)
            .with_f16_residual(f16_residual)
        )
        if optimizer_kind is not None:
            cfg = cfg.with_optimizer_kind(optimizer_kind)
        if q4_embeddings:
            cfg = cfg.with_q4_embeddings(True)
        if tie_embeddings:
            cfg = cfg.with_tie_embeddings(True)
        if max_host_ram_bytes is not None:
            cfg = cfg.with_max_host_ram_bytes(max_host_ram_bytes)
        return cls(ctx, cfg)

    def __enter__(self) -> "TransformerTrainer":
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> bool:
        self.ctx.sync_all()
        return False

    @property
    def vram_stats(self) -> TransformerVramStats:
        return self.engine.vram_stats()

    @property
    def memory_stats(self) -> TransformerMemoryStats:
        return self.engine.memory_stats

    def jit_kernel_stats(self) -> List[TransformerKernelStat]:
        return self.engine.jit_kernel_stats()

    def train_step(
        self,
        tokens: np.ndarray,
        targets: np.ndarray,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        grad_scale: float = 1.0,
        opt: Optional[AdamWParams] = None,
    ) -> float:
        self.step += 1
        if opt is None:
            opt = AdamWParams(
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                weight_decay=weight_decay,
                step=self.step,
                grad_scale=grad_scale,
                rng_seed=(self.step * 0x9E3779B9) & 0xFFFFFFFF,
            )
        return self.engine.train_step(tokens, targets, opt)

    def train_step_profiled(
        self,
        tokens: np.ndarray,
        targets: np.ndarray,
        opt: AdamWParams,
    ) -> StepProfile:
        self.step = max(self.step, opt.step)
        return self.engine.train_step_profiled(tokens, targets, opt)

    def eval_loss(self, tokens: np.ndarray, targets: np.ndarray) -> float:
        return self.engine.eval_loss(tokens, targets)

    def fit(
        self,
        batches: Sequence[Tuple[np.ndarray, np.ndarray]],
        lr: float = 1e-3,
        callback: Optional[Callable[[int, float], None]] = None,
    ) -> List[float]:
        losses: List[float] = []
        for tokens, targets in batches:
            loss = self.train_step(tokens, targets, lr=lr)
            losses.append(loss)
            if callback is not None:
                callback(self.step, loss)
        return losses

    def save_checkpoint(
        self,
        path: PathLike,
        last_loss: Optional[float] = None,
        opt: Optional[AdamWParams] = None,
        mode: CheckpointMode = CheckpointMode.FullTraining,
        stream: Optional[GpuStream] = None,
    ) -> CheckpointHeader:
        meta = TrainingCheckpointMeta(
            step=self.step,
            rng_seed=(self.step * 0x9E3779B9) & 0xFFFFFFFF,
            last_loss=last_loss,
            adamw=opt,
            include_optimizer_state=(mode == CheckpointMode.FullTraining),
        )
        return self.engine.save_checkpoint_with_mode(path, mode, meta, stream=stream)

    def load_checkpoint(
        self,
        path: PathLike,
        options: Optional[LoadCheckpointOptions] = None,
        stream: Optional[GpuStream] = None,
    ) -> LoadedCheckpoint:
        if options is None:
            loaded = self.engine.load_checkpoint(path, stream=stream)
        else:
            loaded = self.engine.load_checkpoint_with_options(path, options, stream=stream)
        self.step = loaded.header.meta.step
        return loaded

    def export_gguf(
        self,
        path: PathLike,
        weight_dtype: GgufExportDType = GgufExportDType.Q4_0,
        model_name: Optional[str] = None,
        context_length: Optional[int] = None,
        tokenizer: Optional[GgufTokenizerMeta] = None,
        stream: Optional[GpuStream] = None,
    ) -> GgufFileInfo:
        if tokenizer is None:
            tokenizer = GgufTokenizerMeta.synthetic_for_vocab(self.config.vocab_size)
        opts = GgufExportOptions(
            weight_dtype=weight_dtype,
            model_name=model_name,
            context_length=context_length,
            tokenizer=tokenizer,
        )
        return self.engine.export_gguf(path, opts, stream=stream)

    def import_gguf(self, path: PathLike, stream: Optional[GpuStream] = None) -> GgufFileInfo:
        return self.engine.import_gguf(path, stream=stream)

    def export_safetensors(
        self,
        path: PathLike,
        dtype: SafetensorsDType = SafetensorsDType.F16,
        keep_norms_f32: bool = True,
        permute_rope_for_hf: bool = True,
        stream: Optional[GpuStream] = None,
    ) -> SafetensorsHeader:
        opts = SafetensorsExportOptions(
            dtype=dtype,
            keep_norms_f32=keep_norms_f32,
            permute_rope_for_hf=permute_rope_for_hf,
        )
        return self.engine.export_safetensors(path, opts, stream=stream)

    def import_safetensors(
        self,
        path: PathLike,
        permute_rope_from_hf: bool = True,
        stream: Optional[GpuStream] = None,
    ) -> SafetensorsHeader:
        return self.engine.import_safetensors(path, permute_rope_from_hf=permute_rope_from_hf, stream=stream)
