"""Ergonomic wrapper around `Transformer4BitEngine`, presets, and memory planning."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from xla1080._core import (
    AdamWParams,
    ApplyGradsResult,
    CheckpointHeader,
    CheckpointMode,
    DecodeSession,
    DecodeStepOutput,
    DeviceContext,
    EvalLogprobsResult,
    GenerateBatchResult,
    GenerateConfig,
    GgufExportDType,
    GgufExportOptions,
    GgufFileInfo,
    GgufTokenizerMeta,
    GpuStream,
    IGNORE_TARGET_ID,
    LoadCheckpointOptions,
    LoadedCheckpoint,
    OptimizerKind,
    PrefillStats,
    RematPolicy,
    SafetensorsDType,
    SafetensorsExportOptions,
    SafetensorsHeader,
    SampleConfig,
    StepProfile,
    TargetArch,
    TrainingCheckpointMeta,
    Transformer4BitConfig,
    Transformer4BitEngine,
    TransformerKernelStat,
    TransformerMemoryStats,
    TransformerVramStats,
    WeightedStepResult,
    XlaRuntimeError,
    host_mem_available_bytes,
    kv_cache_bytes,
    plan_transformer_memory,
)
from xla1080._parsing import (
    ArchLike,
    OptimizerLike,
    RematLike,
    SizeLike,
    parse_arch,
    parse_bytes,
    parse_max_host_ram,
    parse_optimizer,
    parse_remat,
)

PathLike = Union[str, os.PathLike[str]]
MIB = 1024.0 * 1024.0


# Verified GTX 1080 (sm_61 / sm_52) Llama-style architecture presets.
# Every preset has head_dim in {64, 128} and n_heads % n_kv_heads == 0.
LLAMA_PRESETS: Dict[str, Dict[str, Any]] = {
    "100m": {
        "vocab_size": 32_000,
        "n_layers": 12,
        "d_model": 768,
        "n_heads": 12,
        "n_kv_heads": 12,
        "head_dim": 64,
        "d_ffn": 2048,
        "q4_group_size": 32,
        "q4_embeddings": False,
        "tie_embeddings": False,
        "default_optimizer": OptimizerKind.AdamWFp32,
    },
    "1b": {
        "vocab_size": 32_000,
        "n_layers": 22,
        "d_model": 2048,
        "n_heads": 16,
        "n_kv_heads": 4,
        "head_dim": 128,
        "d_ffn": 5632,
        "q4_group_size": 128,
        "q4_embeddings": True,
        "tie_embeddings": True,
        "default_optimizer": OptimizerKind.AdamW8Bit,
    },
    "2.5b": {
        "vocab_size": 32_000,
        "n_layers": 35,
        "d_model": 2560,
        "n_heads": 20,
        "n_kv_heads": 4,
        "head_dim": 128,
        "d_ffn": 6912,
        "q4_group_size": 128,
        "q4_embeddings": True,
        "tie_embeddings": True,
        "default_optimizer": OptimizerKind.AdamW8Bit,
    },
    "4b": {
        "vocab_size": 32_000,
        "n_layers": 39,
        "d_model": 3072,
        "n_heads": 24,
        "n_kv_heads": 4,
        "head_dim": 128,
        "d_ffn": 8192,
        "q4_group_size": 128,
        "q4_embeddings": True,
        "tie_embeddings": True,
        "default_optimizer": OptimizerKind.AdamW4Bit,
    },
    "7b": {
        "vocab_size": 32_000,
        "n_layers": 32,
        "d_model": 4096,
        "n_heads": 32,
        "n_kv_heads": 8,
        "head_dim": 128,
        "d_ffn": 11008,
        "q4_group_size": 128,
        "q4_embeddings": True,
        "tie_embeddings": True,
        "default_optimizer": OptimizerKind.AdamW4BitCpuOffload,
    },
    "10b": {
        "vocab_size": 32_000,
        "n_layers": 56,
        "d_model": 4096,
        "n_heads": 32,
        "n_kv_heads": 8,
        "head_dim": 128,
        "d_ffn": 11008,
        "q4_group_size": 128,
        "q4_embeddings": True,
        "tie_embeddings": True,
        "default_optimizer": OptimizerKind.Adafactor,
    },
    "smollm3-3b": {
        "vocab_size": 128_256,
        "n_layers": 36,
        "d_model": 2048,
        "n_heads": 16,
        "n_kv_heads": 4,
        "head_dim": 128,
        "d_ffn": 11008,
        "q4_group_size": 32,
        "q4_embeddings": True,
        "tie_embeddings": True,
        "rope_theta": 5_000_000.0,
        "rms_eps": 1e-6,
        "no_rope_layer_interval": 4,
        "lm_head_vocab_tile": 32_768,
        "default_optimizer": OptimizerKind.AdamW4Bit,
    },
}


def as_contiguous_tokens(arr: np.ndarray, expected_shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Explicit convenience helper converting an integer array to C-contiguous `np.uint32`."""
    out = np.ascontiguousarray(arr, dtype=np.uint32)
    if expected_shape is not None and out.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {out.shape}")
    return out


class MemoryPlan:
    """Dry-run CPU memory estimate with live VRAM/RAM fit checks and readable summaries."""

    def __init__(self, stats: TransformerMemoryStats, config: Transformer4BitConfig) -> None:
        self.stats = stats
        self.config = config

    @property
    def vram(self) -> TransformerVramStats:
        return self.stats.vram

    @property
    def total_vram_bytes(self) -> int:
        return self.stats.vram.total_vram_bytes

    @property
    def total_vram_mib(self) -> float:
        return self.stats.total_vram_mib

    @property
    def host_opt_bytes(self) -> int:
        return self.stats.host_opt_bytes

    @property
    def host_staging_bytes(self) -> int:
        return self.stats.host_staging_bytes

    @property
    def total_host_bytes(self) -> int:
        return self.stats.total_host_bytes

    @property
    def total_host_mib(self) -> float:
        return self.stats.total_host_mib

    def param_count(self) -> Tuple[int, int, int]:
        return self.config.param_count()

    def fits(
        self,
        ctx: DeviceContext,
        vram_headroom: SizeLike = "400 MiB",
        ram_headroom: SizeLike = "1.5 GiB",
    ) -> bool:
        """Return `True` if this config fits within live free VRAM and host DDR4 headroom."""
        free_vram, _ = ctx.mem_info()
        if self.total_vram_bytes + parse_bytes(vram_headroom) > free_vram:
            return False
        if self.total_host_bytes > 0:
            avail_ram = host_mem_available_bytes()
            if avail_ram is not None and self.total_host_bytes + parse_bytes(ram_headroom) > avail_ram:
                return False
        return True

    def check_fits(
        self,
        ctx: DeviceContext,
        vram_headroom: SizeLike = "400 MiB",
        ram_headroom: SizeLike = "1.5 GiB",
    ) -> None:
        """Raise `XlaRuntimeError` with exact headroom details if this config would breach limits."""
        vram_pad = parse_bytes(vram_headroom)
        free_vram, _ = ctx.mem_info()
        if self.total_vram_bytes + vram_pad > free_vram:
            raise XlaRuntimeError(
                f"planned VRAM {self.total_vram_mib:.1f} MiB + headroom {vram_pad / MIB:.1f} MiB "
                f"exceeds live free VRAM {free_vram / MIB:.1f} MiB"
            )
        if self.total_host_bytes > 0:
            ram_pad = parse_bytes(ram_headroom)
            avail_ram = host_mem_available_bytes()
            if avail_ram is not None and self.total_host_bytes + ram_pad > avail_ram:
                raise XlaRuntimeError(
                    f"planned host RAM {self.total_host_mib:.1f} MiB + headroom {ram_pad / MIB:.1f} MiB "
                    f"exceeds live MemAvailable {avail_ram / MIB:.1f} MiB"
                )

    def summary(self) -> str:
        total_p, _, _ = self.config.param_count()
        if total_p >= 1_000_000_000:
            p_str = f"{total_p / 1e9:.2f}B"
        else:
            p_str = f"{total_p / 1e6:.1f}M"
        return f"{p_str} ({self.config.optimizer_kind}) | {self.stats.summary()}"

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return f"MemoryPlan({self.summary()})"


def plan_memory(cfg: Transformer4BitConfig) -> MemoryPlan:
    """Compute a pure-CPU `MemoryPlan` (VRAM + host DDR4 breakdown) without allocating GPU memory."""
    return MemoryPlan(plan_transformer_memory(cfg), cfg)


def llama_config(
    size: str = "100m",
    *,
    batch_size: int = 1,
    seq_len: int = 512,
    optimizer: Optional[OptimizerLike] = None,
    remat: Optional[RematLike] = "full",
    vram_budget: Optional[SizeLike] = None,
    q4_embeddings: Optional[bool] = None,
    tie_embeddings: Optional[bool] = None,
    streaming_optimizer: bool = True,
    f16_gate_up: bool = True,
    f16_residual: bool = True,
    q4_group_size: Optional[int] = None,
    max_host_ram: Optional[SizeLike] = None,
    lm_head_chunk_tokens: Optional[int] = None,
    lm_head_vocab_tile: Optional[int] = None,
    no_rope_layer_interval: Optional[int] = None,
    num_slots: int = 1,
    arch: Optional[ArchLike] = None,
    ctx: Optional[DeviceContext] = None,
    vocab_size: Optional[int] = None,
    inference_only: bool = False,
    skip_weight_init: bool = False,
) -> Transformer4BitConfig:
    """Build a verified Llama/SmolLM3-style `Transformer4BitConfig` from a preset (`'100m'`, `'1b'`, `'2.5b'`, `'smollm3-3b'`, `'4b'`, `'7b'`, `'10b'`)."""
    key = size.strip().lower()
    if key == "134m":
        key = "100m"
    if key not in LLAMA_PRESETS:
        valid = ", ".join(sorted(LLAMA_PRESETS))
        raise ValueError(f"unknown Llama preset {size!r}; expected one of: {valid}")
    p = LLAMA_PRESETS[key]

    resolved_arch = parse_arch(arch, ctx)
    resolved_opt = parse_optimizer(optimizer) if optimizer is not None else p["default_optimizer"]
    resolved_remat = parse_remat(remat, vram_budget=vram_budget)
    resolved_q4_emb = p["q4_embeddings"] if q4_embeddings is None else q4_embeddings
    resolved_tie_emb = p["tie_embeddings"] if tie_embeddings is None else tie_embeddings
    if resolved_tie_emb and not resolved_q4_emb:
        resolved_q4_emb = True
    resolved_group = p["q4_group_size"] if q4_group_size is None else q4_group_size
    resolved_chunk = (
        min(batch_size * seq_len, 2048 if key == "100m" else (256 if key == "smollm3-3b" else 512))
        if lm_head_chunk_tokens is None
        else lm_head_chunk_tokens
    )
    resolved_tile = (
        p.get("lm_head_vocab_tile", 0) if lm_head_vocab_tile is None else lm_head_vocab_tile
    )
    resolved_nope = (
        p.get("no_rope_layer_interval")
        if no_rope_layer_interval is None
        else no_rope_layer_interval
    )
    resolved_max_ram = parse_max_host_ram(max_host_ram)

    return Transformer4BitConfig(
        vocab_size=p["vocab_size"] if vocab_size is None else vocab_size,
        n_layers=p["n_layers"],
        d_model=p["d_model"],
        n_heads=p["n_heads"],
        n_kv_heads=p["n_kv_heads"],
        head_dim=p["head_dim"],
        d_ffn=p["d_ffn"],
        q4_group_size=resolved_group,
        batch_size=batch_size,
        seq_len=seq_len,
        rope_theta=p.get("rope_theta", 10000.0),
        rms_eps=p.get("rms_eps", 1e-5),
        checkpoint_layers=(resolved_remat is None),
        remat_policy=resolved_remat,
        streaming_optimizer=streaming_optimizer,
        f16_gate_up=f16_gate_up,
        f16_residual=f16_residual,
        lm_head_chunk_tokens=resolved_chunk,
        num_slots=num_slots,
        arch=resolved_arch,
        optimizer_kind=resolved_opt,
        q4_embeddings=resolved_q4_emb,
        tie_embeddings=resolved_tie_emb,
        max_host_ram_bytes=resolved_max_ram,
        no_rope_layer_interval=resolved_nope,
        lm_head_vocab_tile=resolved_tile,
        inference_only=inference_only,
        skip_weight_init=skip_weight_init,
    )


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
        policy: Optional[RematLike] = None,
        streaming_optimizer: bool = True,
        f16_gate_up: bool = True,
        f16_residual: bool = True,
        arch: Optional[ArchLike] = None,
        optimizer_kind: Optional[OptimizerLike] = None,
        q4_embeddings: bool = False,
        tie_embeddings: bool = False,
        max_host_ram_bytes: Optional[SizeLike] = None,
        *,
        optimizer: Optional[OptimizerLike] = None,
        remat: Optional[RematLike] = None,
        vram_budget: Optional[SizeLike] = None,
        max_host_ram: Optional[SizeLike] = None,
    ) -> "TransformerTrainer":
        resolved_arch = parse_arch(arch, ctx)
        raw_policy = policy if policy is not None else remat
        resolved_policy = parse_remat(raw_policy, vram_budget=vram_budget)
        if resolved_policy is None:
            cfg = Transformer4BitConfig.preset_100m(batch_size, seq_len, False, resolved_arch)
        else:
            cfg = Transformer4BitConfig.preset_100m_with_policy(
                batch_size, seq_len, resolved_policy, resolved_arch
            )
        cfg = (
            cfg.with_streaming_optimizer(streaming_optimizer)
            .with_f16_gate_up(f16_gate_up)
            .with_f16_residual(f16_residual)
        )
        raw_opt = optimizer if optimizer is not None else optimizer_kind
        if raw_opt is not None:
            cfg = cfg.with_optimizer_kind(parse_optimizer(raw_opt))
        if q4_embeddings or tie_embeddings:
            cfg = cfg.with_q4_embeddings(True)
        if tie_embeddings:
            cfg = cfg.with_tie_embeddings(True)
        raw_ram = max_host_ram if max_host_ram is not None else max_host_ram_bytes
        resolved_ram = parse_max_host_ram(raw_ram)
        if resolved_ram is not None:
            cfg = cfg.with_max_host_ram_bytes(resolved_ram)
        return cls(ctx, cfg)

    @classmethod
    def llama(
        cls,
        ctx: DeviceContext,
        size: str = "100m",
        *,
        batch_size: int = 1,
        seq_len: int = 512,
        optimizer: Optional[OptimizerLike] = None,
        remat: Optional[RematLike] = "full",
        vram_budget: Optional[SizeLike] = None,
        q4_embeddings: Optional[bool] = None,
        tie_embeddings: Optional[bool] = None,
        streaming_optimizer: bool = True,
        f16_gate_up: bool = True,
        f16_residual: bool = True,
        q4_group_size: Optional[int] = None,
        max_host_ram: Optional[SizeLike] = None,
        lm_head_chunk_tokens: Optional[int] = None,
        num_slots: int = 1,
        arch: Optional[ArchLike] = None,
        vocab_size: Optional[int] = None,
        check_fits: bool = False,
        vram_headroom: SizeLike = "400 MiB",
        ram_headroom: SizeLike = "1.5 GiB",
    ) -> "TransformerTrainer":
        cfg = llama_config(
            size=size,
            batch_size=batch_size,
            seq_len=seq_len,
            optimizer=optimizer,
            remat=remat,
            vram_budget=vram_budget,
            q4_embeddings=q4_embeddings,
            tie_embeddings=tie_embeddings,
            streaming_optimizer=streaming_optimizer,
            f16_gate_up=f16_gate_up,
            f16_residual=f16_residual,
            q4_group_size=q4_group_size,
            max_host_ram=max_host_ram,
            lm_head_chunk_tokens=lm_head_chunk_tokens,
            num_slots=num_slots,
            arch=arch,
            ctx=ctx,
            vocab_size=vocab_size,
        )
        if check_fits:
            plan_memory(cfg).check_fits(ctx, vram_headroom=vram_headroom, ram_headroom=ram_headroom)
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
        opt: Optional[AdamWParams] = None,
        *,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        grad_scale: float = 1.0,
    ) -> StepProfile:
        if opt is None:
            self.step += 1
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
        else:
            self.step = max(self.step, opt.step)
        return self.engine.train_step_profiled(tokens, targets, opt)

    def train_step_weighted(
        self,
        tokens: np.ndarray,
        targets: np.ndarray,
        token_weights: np.ndarray,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        grad_scale: float = 1.0,
        opt: Optional[AdamWParams] = None,
    ) -> WeightedStepResult:
        if opt is None:
            self.step += 1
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
        else:
            self.step = max(self.step, opt.step)
        return self.engine.train_step_weighted(tokens, targets, token_weights, opt)

    def zero_accumulated_grads(self) -> None:
        self.engine.zero_accumulated_grads()

    def export_raw_weights(self, stream: Optional[GpuStream] = None) -> bytes:
        return self.engine.export_raw_weights(stream=stream)

    def import_raw_weights(
        self,
        data: Union[bytes, bytearray, memoryview],
        stream: Optional[GpuStream] = None,
    ) -> None:
        self.engine.import_raw_weights(data, stream=stream)

    def eval_loss(self, tokens: np.ndarray, targets: np.ndarray) -> float:
        return self.engine.eval_loss(tokens, targets)

    def eval_loss_masked(self, tokens: np.ndarray, targets: np.ndarray) -> float:
        return self.engine.eval_loss_masked(tokens, targets)

    def eval_token_logprobs(self, tokens: np.ndarray, targets: np.ndarray) -> EvalLogprobsResult:
        return self.engine.eval_token_logprobs(tokens, targets)

    def init_host_grad_accum(self, max_host_bytes: Optional[SizeLike] = None) -> int:
        cap = parse_max_host_ram(max_host_bytes)
        return self.engine.init_host_grad_accum(cap)

    def drop_host_grad_accum(self) -> None:
        self.engine.drop_host_grad_accum()

    def accumulate_microbatch(
        self,
        tokens: np.ndarray,
        targets: np.ndarray,
        token_weights: Optional[np.ndarray] = None,
    ) -> WeightedStepResult:
        return self.engine.accumulate_microbatch(tokens, targets, token_weights)

    def apply_accumulated_grads(
        self,
        *,
        lr: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        grad_scale: float = 1.0,
        max_grad_norm: Optional[float] = 1.0,
        opt: Optional[AdamWParams] = None,
    ) -> ApplyGradsResult:
        self.step += 1
        if opt is None:
            opt = AdamWParams(
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                weight_decay=weight_decay,
                step=self.step,
                grad_scale=1.0,
                rng_seed=(self.step * 0x9E3779B9) & 0xFFFFFFFF,
            )
        return self.engine.apply_accumulated_grads(opt, grad_scale=grad_scale, max_grad_norm=max_grad_norm)

    def generate_batch(
        self,
        prompts: Sequence[Sequence[int]],
        config: Optional[GenerateConfig] = None,
        **kwargs: Any,
    ) -> GenerateBatchResult:
        return self.engine.generate_batch([list(p) for p in prompts], config=config, **kwargs)

    def import_safetensors_dir(
        self,
        directory: PathLike,
        permute_rope_from_hf: bool = True,
        stream: Optional[GpuStream] = None,
    ) -> int:
        return self.engine.import_safetensors_dir(
            directory, permute_rope_from_hf=permute_rope_from_hf, stream=stream
        )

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
        return self.engine.import_safetensors(
            path, permute_rope_from_hf=permute_rope_from_hf, stream=stream
        )


def train_llama(
    size: str = "100m",
    *,
    ctx: Optional[DeviceContext] = None,
    device: int = 0,
    batch_size: int = 1,
    seq_len: int = 512,
    optimizer: Optional[OptimizerLike] = None,
    remat: Optional[RematLike] = "full",
    vram_budget: Optional[SizeLike] = None,
    q4_embeddings: Optional[bool] = None,
    tie_embeddings: Optional[bool] = None,
    streaming_optimizer: bool = True,
    f16_gate_up: bool = True,
    f16_residual: bool = True,
    q4_group_size: Optional[int] = None,
    max_host_ram: Optional[SizeLike] = None,
    lm_head_chunk_tokens: Optional[int] = None,
    num_slots: int = 1,
    arch: Optional[ArchLike] = None,
    vocab_size: Optional[int] = None,
    check_fits: bool = False,
    vram_headroom: SizeLike = "400 MiB",
    ram_headroom: SizeLike = "1.5 GiB",
) -> TransformerTrainer:
    """One-line factory creating a `TransformerTrainer` from a Llama preset."""
    resolved_ctx = ctx if ctx is not None else DeviceContext(device)
    return TransformerTrainer.llama(
        resolved_ctx,
        size=size,
        batch_size=batch_size,
        seq_len=seq_len,
        optimizer=optimizer,
        remat=remat,
        vram_budget=vram_budget,
        q4_embeddings=q4_embeddings,
        tie_embeddings=tie_embeddings,
        streaming_optimizer=streaming_optimizer,
        f16_gate_up=f16_gate_up,
        f16_residual=f16_residual,
        q4_group_size=q4_group_size,
        max_host_ram=max_host_ram,
        lm_head_chunk_tokens=lm_head_chunk_tokens,
        num_slots=num_slots,
        arch=arch,
        vocab_size=vocab_size,
        check_fits=check_fits,
        vram_headroom=vram_headroom,
        ram_headroom=ram_headroom,
    )


def stream_generate(
    session: DecodeSession,
    engine: Transformer4BitEngine,
    ctx: DeviceContext,
    prompt_tokens: Sequence[int],
    sample_cfg: Optional[SampleConfig] = None,
    max_new_tokens: int = 256,
    chunk_size: Optional[int] = None,
    on_prefill: Optional[Callable[[PrefillStats], None]] = None,
) -> Iterator[DecodeStepOutput]:
    """Yield `DecodeStepOutput` token-by-token from a persistent `DecodeSession`.

    Prefills `prompt_tokens` (automatically reusing any cached prefix), invokes optional
    `on_prefill(stats)`, then executes `session.step(...)` lazily on each `next()` call until
    `max_new_tokens` is reached or `out.is_stop` is `True`.
    """
    cfg = sample_cfg if sample_cfg is not None else SampleConfig()
    cfg.validate()
    stats = session.prefill(engine, ctx, list(prompt_tokens), chunk_size=chunk_size)
    if on_prefill is not None:
        on_prefill(stats)
    for _ in range(max_new_tokens):
        out = session.step(engine, ctx, cfg)
        yield out
        if out.is_stop:
            break
