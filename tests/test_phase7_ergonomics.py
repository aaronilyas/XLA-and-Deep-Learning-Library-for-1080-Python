"""Tests for Phase 7 ergonomic Pythonic syntax, presets, DSL sugar, and curated submodules."""

from __future__ import annotations

import numpy as np
import pytest

import xla1080
from xla1080 import (
    LLAMA_PRESETS,
    AdamWQ4Config,
    CpuEvaluator,
    DeviceContext,
    DType,
    FlashAttnConfig,
    GemmF32Config,
    GemmQ4Config,
    OptimizerKind,
    PinnedBuffer,
    PinnedBufferPool,
    RematPolicy,
    TargetArch,
    TensorData,
    Transformer4BitConfig,
    TransformerTrainer,
    VramArena,
    XlaRuntimeError,
    gpu_timer,
    llama_config,
    load_state_dict,
    nn,
    parse_bytes,
    plan_memory,
    train_llama,
)
from xla1080.graph import GraphContext, current_graph


def test_parse_bytes_and_string_arch_configs_cpu() -> None:
    assert parse_bytes(1024) == 1024
    assert parse_bytes("400 MiB") == 400 * 1024**2
    assert parse_bytes("6.5 GiB") == int(round(6.5 * 1024**3))
    assert parse_bytes("16 KiB") == 16 * 1024
    assert parse_bytes("500 MB") == 500 * 1_000_000
    with pytest.raises(ValueError):
        parse_bytes("not-a-size")
    with pytest.raises(TypeError):
        parse_bytes(True)  # type: ignore[arg-type]

    # String arch accepted across all config classes
    g_f32 = GemmF32Config.baseline(False, True, target="sm_52")
    assert g_f32.target == TargetArch.Sm52
    g_q4 = GemmQ4Config.baseline(32, True, target="sm_61")
    assert g_q4.group_size == 32
    fa = FlashAttnConfig(head_dim=64, arch="sm_52")
    assert fa.head_dim == 64
    aq4 = AdamWQ4Config(group_size=128, arch="sm_61")
    assert aq4.group_size == 128

    tcfg = Transformer4BitConfig.preset_100m_with_policy(1, 128, RematPolicy.full(), "sm_52")
    assert tcfg.arch == TargetArch.Sm52
    assert tcfg.with_arch("sm_61").arch == TargetArch.Sm61


def test_llama_presets_and_memory_plan_cpu() -> None:
    expected_ranges = {
        "100m": (120e6, 150e6),
        "1b": (0.9e9, 1.4e9),
        "2.5b": (2.3e9, 2.7e9),
        "4b": (3.8e9, 4.3e9),
        "7b": (5.5e9, 7.2e9),
        "10b": (9.5e9, 10.6e9),
        "smollm3-3b": (2.9e9, 3.2e9),
    }
    assert set(LLAMA_PRESETS) == set(expected_ranges)

    for size, (lo, hi) in expected_ranges.items():
        cfg = llama_config(size, batch_size=1, seq_len=512, remat="full")
        total_p, _, _ = cfg.param_count()
        assert lo <= total_p <= hi, f"preset {size} param count {total_p} outside [{lo}, {hi}]"
        mp = plan_memory(cfg)
        assert mp.total_vram_bytes > 0
        assert mp.total_vram_mib == pytest.approx(mp.total_vram_bytes / 1024**2)
        s = mp.summary()
        assert "VRAM=" in s
        assert str(mp) == s

    # String shorthands for optimizer, remat, vram_budget, max_host_ram
    cfg_auto = llama_config(
        "100m",
        batch_size=4,
        seq_len=512,
        optimizer="adamw_8bit_offload",
        remat="auto",
        vram_budget="4 GiB",
        max_host_ram="auto",
    )
    assert cfg_auto.optimizer_kind == OptimizerKind.AdamW8BitCpuOffload
    mp_auto = plan_memory(cfg_auto)
    assert mp_auto.host_opt_bytes > 0
    assert "Host=" in mp_auto.summary()


def test_curated_submodules_exports_cpu() -> None:
    assert hasattr(xla1080.optim, "OptimizerKind")
    assert hasattr(xla1080.optim, "plan_memory")
    assert hasattr(xla1080.kernels, "GemmQ4Kernel")
    assert hasattr(xla1080.kernels, "AdamW8BitQ4Kernel")
    assert hasattr(xla1080.io, "CHECKPOINT_VERSION")
    assert hasattr(xla1080.io, "verify_checkpoint_file")
    assert hasattr(xla1080.ref, "adamw_8bit_f32_cpu_ref")
    assert hasattr(xla1080.timer, "gpu_timer")


def test_symtensor_dsl_sugar_and_ctx_free_modules_cpu() -> None:
    assert current_graph() is None
    with GraphContext() as gc:
        assert current_graph() is gc
        x = gc.input("x", [4, 6], "f32")
        # Slice, Ellipsis, .T, __pow__, relu, sqrt, dim/keepdim aliases
        sub = x[1:3, :4]  # [2, 4]
        assert sub.shape == [2, 4]
        ell = x[..., 2:6]  # [4, 4]
        assert ell.shape == [4, 4]
        t_x = sub.T  # [4, 2]
        assert t_x.shape == [4, 2]
        sq = (sub.relu() + 1.0) ** 2
        rt = sq.sqrt()
        reduced = rt.mean(dim=-1, keepdim=True).sum(dim=0, keepdim=False)
        g = gc.build(reduced)
    assert current_graph() is None

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((4, 6), dtype=np.float32)
    out = CpuEvaluator.eval(g, {x.node_id: TensorData.from_numpy(x_np)})[0].to_numpy()
    expected = np.sqrt((np.maximum(x_np[1:3, :4], 0.0) + 1.0) ** 2).mean(axis=-1, keepdims=True).sum(axis=0)
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)

    # Context-free nn.Module call: mod(x) works identically to mod(gc, x)
    with GraphContext() as gc1:
        x1 = gc1.input("x", [4, 16], DType.F32)
        blk = nn.Sequential(nn.RMSNorm(16, name="norm"), nn.MLP(16, 32, 16, name="mlp"))
        y1 = blk(x1)
        g1 = gc1.build(y1)

    with GraphContext() as gc2:
        x2 = gc2.input("x", [4, 16], DType.F32)
        blk2 = nn.Sequential(nn.RMSNorm(16, name="norm"), nn.MLP(16, 32, 16, name="mlp"))
        y2 = blk2(gc2, x2)
        g2 = gc2.build(y2)

    assert g1.num_nodes == g2.num_nodes


def test_gpu_ergonomics_arch_timer_buffers_and_state_dict(gpu_ctx: DeviceContext) -> None:
    assert gpu_ctx.target_arch in (TargetArch.Sm61, TargetArch.Sm52)
    assert gpu_ctx.target_arch.ptx_target == gpu_ctx.default_arch()

    # PinnedBuffer.as_numpy & PooledPinnedBuffer.as_numpy zero-copy writable views
    pb = PinnedBuffer(gpu_ctx, 16 * 4)
    view = pb.as_numpy(np.float32, shape=(4, 4))
    view[:] = np.arange(16, dtype=np.float32).reshape(4, 4)
    np.testing.assert_array_equal(np.frombuffer(pb.to_bytes(), dtype=np.float32), np.arange(16, dtype=np.float32))
    del view

    pool = PinnedBufferPool(gpu_ctx)
    with pool.acquire(8 * 4) as ppb:
        pv = ppb.as_numpy(np.float32, shape=(8,))
        pv[:] = 3.5
        del pv
        np.testing.assert_allclose(np.frombuffer(ppb.to_bytes(), dtype=np.float32), np.full(8, 3.5, dtype=np.float32))

    # VramArena.from_numpy + gpu_timer
    arena = VramArena(gpu_ctx, 4 * 1024 * 1024)
    arr = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    with gpu_timer(gpu_ctx) as t:
        d_buf = arena.from_numpy(arr)
    assert t.elapsed_ms >= 0.0
    np.testing.assert_array_equal(d_buf.to_numpy(), arr)

    # Module.compile_training with mode="qlora" + vram_budget string + load_state_dict auto-Q4
    lora = nn.LoRALinear(32, 32, rank=4, alpha=8.0, group_size=32, name="lora")
    step = lora.compile_training(
        gpu_ctx,
        [8, 32],
        mode="qlora",
        decouple="zero_bubble",
        vram_budget="64 MiB",
        num_activation_slots=2,
    )
    load_state_dict(
        step,
        {
            "lora.weight": np.ones((32, 32), dtype=np.float32) * 0.25,  # auto-quantized to Q4Block
            "lora.lora_a": np.zeros((4, 32), dtype=np.float32),
            "lora.lora_b": np.zeros((32, 4), dtype=np.float32),
        },
    )
    x_buf = step.upload_input_to_slot(0, "x", np.ones((8, 32), dtype=np.float32))
    step.zero_weight_grads()
    fwd = step.run_forward(0, {"x": x_buf})
    assert np.isfinite(float(fwd[0].to_numpy()))


def test_gpu_train_llama_and_memory_plan_fits(gpu_ctx: DeviceContext) -> None:
    cfg_small = llama_config(
        "100m",
        batch_size=1,
        seq_len=128,
        optimizer="adamw_8bit",
        remat="full",
        q4_embeddings=True,
        tie_embeddings=True,
        ctx=gpu_ctx,
    )
    mp = plan_memory(cfg_small)
    assert mp.fits(gpu_ctx, vram_headroom="400 MiB")

    # Unrealistic headroom must fail check_fits cleanly
    with pytest.raises(XlaRuntimeError):
        mp.check_fits(gpu_ctx, vram_headroom="100 GiB")

    with train_llama(
        "100m",
        ctx=gpu_ctx,
        batch_size=1,
        seq_len=128,
        optimizer="adamw_8bit",
        remat="full",
        q4_embeddings=True,
        tie_embeddings=True,
        check_fits=True,
    ) as trainer:
        tokens = np.arange(128, dtype=np.uint32).reshape(1, 128)
        targets = (tokens + 1) % 32_000
        prof = trainer.train_step_profiled(tokens, targets, lr=1e-3)
        assert np.isfinite(prof.loss)
        assert "total=" in prof.summary()
        assert "VRAM=" in trainer.memory_stats.summary()
        assert "regs=" in trainer.jit_kernel_stats()[0].jit_stats.summary()
