"""Phase 6 tests: high-capacity optimizers, Q4/tied embeddings, memory planner,
Checkpoint v2, free-threading safety, and stub coverage.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import xla1080
from xla1080 import (
    CHECKPOINT_VERSION,
    CHECKPOINT_VERSION_V1,
    Adafactor2DLayout,
    AdafactorF32MatrixKernel,
    AdafactorF32VectorKernel,
    AdafactorFactors2DKernel,
    AdafactorQ4Kernel,
    AdamW4BitF32Kernel,
    AdamW4BitQ4Kernel,
    AdamW8BitF32Kernel,
    AdamW8BitQ4Kernel,
    AdamWParams,
    AdamWQ4Config,
    CheckpointMode,
    DeviceContext,
    DType,
    EmbeddingFwdQ4F16Kernel,
    EmbeddingFwdQ4Kernel,
    EpilogueKind,
    GgufExportDType,
    GgufExportOptions,
    GgufTokenizerMeta,
    GraphBuilder,
    OptimizerKind,
    QuantStateLayout,
    RematPolicy,
    SafetensorsDType,
    SafetensorsExportOptions,
    TargetArch,
    TrainingCheckpointMeta,
    Transformer4BitConfig,
    Transformer4BitEngine,
    TransformerMemoryStats,
    TransformerTensorRole,
    TransformerTrainer,
    VramArena,
    XlaCodegenError,
    _core,
    adafactor_1d_f32_cpu_ref,
    adafactor_1d_state_bytes,
    adafactor_2d_f32_cpu_ref,
    adafactor_2d_layout,
    adafactor_2d_q4_expected_fp32_cpu_ref,
    adafactor_scratch_bytes,
    adamw_4bit_f32_cpu_ref,
    adamw_4bit_q4_expected_fp32_cpu_ref,
    adamw_8bit_f32_cpu_ref,
    adamw_8bit_q4_expected_fp32_cpu_ref,
    decode_q4_signed_host,
    decode_q4_unsigned_sqrt_host,
    decode_q8_signed_host,
    decode_q8_unsigned_sqrt_host,
    dequantize_q4_host,
    embedding_fwd_q4_cpu_ref,
    encode_q4_signed_host,
    encode_q4_unsigned_sqrt_host,
    encode_q8_signed_host,
    encode_q8_unsigned_sqrt_host,
    host_mem_available_bytes,
    plan_transformer_memory,
    process_vm_hwm_bytes,
    quant4_layout,
    quant8_layout,
    quantize_q4_host,
    read_checkpoint_header,
    read_gguf_info,
    read_safetensors_header,
    verify_checkpoint_file,
)


# ============================================================================
# Pure-CPU Tests (run everywhere without GPU)
# ============================================================================


def test_optimizer_kind_and_constants() -> None:
    assert CHECKPOINT_VERSION == 2
    assert CHECKPOINT_VERSION_V1 == 1

    cases = [
        (OptimizerKind.AdamWFp32, False, False, False, False, "adamw_fp32", "AdamWFp32"),
        (OptimizerKind.AdamW8Bit, False, True, False, False, "adamw_8bit", "AdamW8Bit"),
        (OptimizerKind.AdamW4Bit, False, False, True, False, "adamw_4bit", "AdamW4Bit"),
        (OptimizerKind.Adafactor, False, False, False, True, "adafactor", "Adafactor"),
        (
            OptimizerKind.AdamW8BitCpuOffload,
            True,
            True,
            False,
            False,
            "adamw_8bit_offload",
            "AdamW8BitCpuOffload",
        ),
        (
            OptimizerKind.AdamW4BitCpuOffload,
            True,
            False,
            True,
            False,
            "adamw_4bit_offload",
            "AdamW4BitCpuOffload",
        ),
    ]
    for kind, offload, is8, is4, is_ada, label, name in cases:
        assert kind.is_cpu_offloaded == offload
        assert kind.is_8bit == is8
        assert kind.is_4bit == is4
        assert kind.is_adafactor == is_ada
        assert kind.label == label
        assert kind.name == name
        assert str(kind) == label

    # New EpilogueKind.Accumulate variant
    assert EpilogueKind.Accumulate == EpilogueKind.ACCUMULATE
    assert EpilogueKind.Accumulate.output_dtype == DType.F32
    assert EpilogueKind.Accumulate.symbol_suffix == "accum"

    # New TransformerTensorRole variants
    for role, expected_name in [
        (TransformerTensorRole.Quant8M, "Quant8M"),
        (TransformerTensorRole.Quant8V, "Quant8V"),
        (TransformerTensorRole.Quant4M, "Quant4M"),
        (TransformerTensorRole.Quant4V, "Quant4V"),
        (TransformerTensorRole.AdafactorVr, "AdafactorVr"),
        (TransformerTensorRole.AdafactorVc, "AdafactorVc"),
        (TransformerTensorRole.AdafactorV, "AdafactorV"),
    ]:
        assert role.name == expected_name


def test_layout_helpers_and_host_mem_probes() -> None:
    l8 = quant8_layout(512)
    assert isinstance(l8, QuantStateLayout)
    assert l8.numel == 512
    assert l8.block_size == 256
    assert l8.data_bytes == 512
    assert l8.scales_offset % 16 == 0
    assert l8.num_blocks == 2
    assert l8.total_bytes == l8.scales_offset + 8

    l4 = quant4_layout(256)
    assert l4.numel == 256
    assert l4.block_size == 128
    assert l4.data_bytes == 128
    assert l4.scales_offset % 16 == 0
    assert l4.num_blocks == 2
    assert l4.total_bytes == l4.scales_offset + 8

    af = adafactor_2d_layout(128, 256)
    assert isinstance(af, Adafactor2DLayout)
    assert af.rows == 128 and af.cols == 256
    assert af.vr_bytes == 128 * 4
    assert af.vc_bytes == 256 * 4
    assert af.total_state_bytes == (128 + 256) * 4
    assert adafactor_1d_state_bytes(128) == 128 * 4
    assert adafactor_scratch_bytes(128, 256) >= (128 + 256 + 1) * 4

    if sys.platform.startswith("linux"):
        avail = host_mem_available_bytes()
        hwm = process_vm_hwm_bytes()
        assert avail is not None and avail > 0
        assert hwm is not None and hwm > 0


def test_plan_transformer_memory_134m_2_5b_5b_10b() -> None:
    gib = 1024**3

    # 134M preset
    cfg_134m = (
        Transformer4BitConfig.preset_100m_with_policy(1, 512, RematPolicy.full(), TargetArch.Sm61)
        .with_streaming_optimizer(True)
        .with_optimizer_kind(OptimizerKind.AdamW8Bit)
    )
    assert cfg_134m.optimizer_kind == OptimizerKind.AdamW8Bit
    assert not cfg_134m.q4_embeddings
    assert not cfg_134m.tie_embeddings
    assert cfg_134m.max_host_ram_bytes is None
    st_134m = plan_transformer_memory(cfg_134m)
    assert isinstance(st_134m, TransformerMemoryStats)
    assert st_134m.host_opt_bytes == 0
    assert st_134m.total_host_bytes == 0
    assert st_134m.vram.total_vram_bytes < 1 * gib

    # 2.5B (in-VRAM Adafactor + Q4 tied embeddings + g=128)
    cfg_2_5b = Transformer4BitConfig(
        vocab_size=32_000,
        n_layers=34,
        d_model=2560,
        n_heads=20,
        n_kv_heads=4,
        head_dim=128,
        d_ffn=6912,
        q4_group_size=128,
        batch_size=1,
        seq_len=256,
        remat_policy=RematPolicy.full(),
        streaming_optimizer=True,
        f16_gate_up=True,
        f16_residual=True,
        lm_head_chunk_tokens=256,
        arch=TargetArch.Sm61,
        optimizer_kind=OptimizerKind.Adafactor,
        q4_embeddings=True,
        tie_embeddings=True,
    )
    total_2_5b, _, _ = cfg_2_5b.param_count()
    assert 2.0e9 <= total_2_5b <= 3.0e9
    st_2_5b = plan_transformer_memory(cfg_2_5b)
    assert st_2_5b.vram.total_vram_bytes < 4 * gib
    assert st_2_5b.host_opt_bytes == 0

    # 5B (4-bit CPU offload + Q4 tied embeddings + g=128)
    cfg_5b = Transformer4BitConfig(
        vocab_size=32_000,
        n_layers=38,
        d_model=3584,
        n_heads=28,
        n_kv_heads=4,
        head_dim=128,
        d_ffn=9216,
        q4_group_size=128,
        batch_size=1,
        seq_len=256,
        remat_policy=RematPolicy.full(),
        streaming_optimizer=True,
        f16_gate_up=True,
        f16_residual=True,
        lm_head_chunk_tokens=256,
        arch=TargetArch.Sm61,
        optimizer_kind=OptimizerKind.AdamW4BitCpuOffload,
        q4_embeddings=True,
        tie_embeddings=True,
        max_host_ram_bytes=12 * gib,
    )
    assert cfg_5b.max_host_ram_bytes == 12 * gib
    total_5b, _, _ = cfg_5b.param_count()
    assert 4.5e9 <= total_5b <= 5.8e9
    st_5b = plan_transformer_memory(cfg_5b)
    assert st_5b.vram.total_vram_bytes < 6 * gib
    assert st_5b.host_opt_bytes > 4 * gib
    assert st_5b.total_host_bytes == st_5b.host_opt_bytes + st_5b.host_staging_bytes

    # 10B (in-VRAM Adafactor + Q4 tied embeddings + g=128 — fits GTX 1080 8 GiB!)
    cfg_10b = Transformer4BitConfig(
        vocab_size=32_000,
        n_layers=44,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ffn=14336,
        q4_group_size=128,
        batch_size=1,
        seq_len=128,
        remat_policy=RematPolicy.full(),
        streaming_optimizer=True,
        f16_gate_up=True,
        f16_residual=True,
        lm_head_chunk_tokens=128,
        arch=TargetArch.Sm61,
        optimizer_kind=OptimizerKind.Adafactor,
        q4_embeddings=True,
        tie_embeddings=True,
    )
    total_10b, _, _ = cfg_10b.param_count()
    assert 9.0e9 <= total_10b <= 11.5e9
    st_10b = plan_transformer_memory(cfg_10b)
    assert st_10b.vram.total_vram_bytes < 8 * gib
    assert st_10b.host_opt_bytes == 0

    # Validation checks: tie_embeddings without q4_embeddings rejected
    with pytest.raises(XlaCodegenError):
        Transformer4BitConfig(
            vocab_size=256,
            n_layers=1,
            d_model=128,
            n_heads=2,
            n_kv_heads=2,
            head_dim=64,
            d_ffn=256,
            q4_embeddings=False,
            tie_embeddings=True,
        )

    # Non-power-of-two q4_group_size rejected for 8-bit/4-bit AdamW
    with pytest.raises(XlaCodegenError):
        Transformer4BitConfig(
            vocab_size=256,
            n_layers=1,
            d_model=128,
            n_heads=2,
            n_kv_heads=2,
            head_dim=64,
            d_ffn=256,
            q4_group_size=6,
            optimizer_kind=OptimizerKind.AdamW8Bit,
        )


def test_cpu_reference_functions_and_quant_codecs() -> None:
    rng = np.random.default_rng(42)
    n = 512
    w = rng.normal(0.0, 0.5, size=n).astype(np.float32)
    g = rng.normal(0.0, 0.1, size=n).astype(np.float32)
    params = AdamWParams(lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, step=1)

    # Encode/decode Q8 & Q4 signed/unsigned-sqrt roundtrips
    v_pos = np.abs(g) ** 2
    q8_m = encode_q8_signed_host(g)
    q8_v = encode_q8_unsigned_sqrt_host(v_pos)
    np.testing.assert_allclose(decode_q8_signed_host(q8_m, n), g, atol=5e-3)
    np.testing.assert_allclose(decode_q8_unsigned_sqrt_host(q8_v, n), v_pos, atol=5e-3)

    q4_m = encode_q4_signed_host(g)
    q4_v = encode_q4_unsigned_sqrt_host(v_pos)
    assert decode_q4_signed_host(q4_m, n).shape == (n,)
    assert np.all(decode_q4_unsigned_sqrt_host(q4_v, n) >= 0.0)

    # 8-bit AdamW FP32 & Q4 CPU refs
    l8 = quant8_layout(n)
    m8_zero = bytes(l8.total_bytes)
    v8_zero = bytes(l8.total_bytes)
    w8_out, m8_out, v8_out = adamw_8bit_f32_cpu_ref(w, g, m8_zero, v8_zero, params)
    assert w8_out.shape == (n,) and np.all(np.isfinite(w8_out))
    assert len(m8_out) == l8.total_bytes and len(v8_out) == l8.total_bytes
    assert not np.allclose(w8_out, w)

    w_q4 = quantize_q4_host(w, 32)
    w_deq = dequantize_q4_host(w_q4, n, 32)
    assert w_deq.shape == (n,)
    w8q_fp32, w8q_scales, m8q_out, v8q_out = adamw_8bit_q4_expected_fp32_cpu_ref(
        w_q4, g, m8_zero, v8_zero, n, 32, params
    )
    assert w8q_fp32.shape == (n,) and w8q_scales.shape == (n // 32,)
    assert len(m8q_out) == l8.total_bytes and len(v8q_out) == l8.total_bytes

    # 4-bit AdamW FP32 & Q4 CPU refs
    l4 = quant4_layout(n)
    m4_zero = bytes(l4.total_bytes)
    v4_zero = bytes(l4.total_bytes)
    w4_out, m4_out, v4_out = adamw_4bit_f32_cpu_ref(w, g, m4_zero, v4_zero, params)
    assert w4_out.shape == (n,) and np.all(np.isfinite(w4_out))
    assert len(m4_out) == l4.total_bytes and len(v4_out) == l4.total_bytes

    w4q_fp32, w4q_scales, m4q_out, v4q_out = adamw_4bit_q4_expected_fp32_cpu_ref(
        w_q4, g, m4_zero, v4_zero, n, 32, params
    )
    assert w4q_fp32.shape == (n,) and w4q_scales.shape == (n // 32,)
    assert len(m4q_out) == l4.total_bytes and len(v4q_out) == l4.total_bytes

    # Adafactor 1D & 2D FP32 & Q4 CPU refs
    v1d = np.zeros(n, dtype=np.float32)
    w_af1, v_af1 = adafactor_1d_f32_cpu_ref(w, g, v1d, params)
    assert w_af1.shape == (n,) and np.all(v_af1 > 0.0)

    rows, cols = 16, 32
    w2d = w.reshape(rows, cols)
    g2d = g.reshape(rows, cols)
    vr = np.zeros(rows, dtype=np.float32)
    vc = np.zeros(cols, dtype=np.float32)
    w_af2, vr_out, vc_out = adafactor_2d_f32_cpu_ref(w2d, g2d, vr, vc, rows, cols, params)
    assert w_af2.shape == (rows, cols)
    assert vr_out.shape == (rows,) and np.all(vr_out > 0.0)
    assert vc_out.shape == (cols,) and np.all(vc_out > 0.0)

    waf_q4_fp32, waf_scales, vr_q4, vc_q4 = adafactor_2d_q4_expected_fp32_cpu_ref(
        w_q4, g2d, vr, vc, rows, cols, 32, params
    )
    assert waf_q4_fp32.shape == (rows, cols)
    assert waf_scales.shape == (n // 32,)
    assert vr_q4.shape == (rows,) and vc_q4.shape == (cols,)

    # Q4 Embedding lookup CPU ref
    vocab_size, d_model = 16, 32
    emb_f32 = rng.normal(0.0, 0.5, size=(vocab_size, d_model)).astype(np.float32)
    emb_q4 = quantize_q4_host(emb_f32, 32)
    emb_deq = dequantize_q4_host(emb_q4, vocab_size * d_model, 32).reshape(vocab_size, d_model)
    toks = np.array([0, 5, 15, 3], dtype=np.uint32)
    got_emb = embedding_fwd_q4_cpu_ref(emb_q4, toks, vocab_size, d_model, 32)
    assert got_emb.shape == (len(toks), d_model)
    np.testing.assert_array_equal(got_emb, emb_deq[toks])


def test_stub_and_dunder_all_completeness_and_free_threading() -> None:
    pyi_path = Path(xla1080.__file__).parent / "_core.pyi"
    assert pyi_path.exists()
    text = pyi_path.read_text()
    declared = set(re.findall(r"^(?:class|def)\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.M))
    declared |= set(re.findall(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:", text, re.M))
    public_core = {name for name in dir(_core) if not name.startswith("_")}
    missing_pyi = sorted(public_core - declared)
    assert not missing_pyi, f"Missing from _core.pyi: {missing_pyi}"

    exported = set(xla1080.__all__)
    missing_all = sorted(public_core - exported)
    assert not missing_all, f"Missing from xla1080.__all__: {missing_all}"

    # Verify concurrent GraphBuilder usage across threads does not raise borrow errors
    gb = GraphBuilder()
    errors: list[BaseException] = []

    def add_inputs(tid: int) -> None:
        try:
            for k in range(8):
                gb.input(f"t{tid}_x{k}", [4, 4], DType.F32)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=add_inputs, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors
    assert len(gb) == 32


# ============================================================================
# GPU Tests (marked @pytest.mark.gpu; skipped cleanly without CUDA GPU)
# ============================================================================


def _tiny_cfg(
    gpu_ctx: DeviceContext,
    optimizer_kind: OptimizerKind = OptimizerKind.AdamWFp32,
    q4_group_size: int = 32,
    q4_embeddings: bool = False,
    tie_embeddings: bool = False,
    streaming: bool = True,
    max_host_ram_bytes: int | None = None,
) -> Transformer4BitConfig:
    arch = TargetArch.Sm61 if gpu_ctx.default_arch() == "sm_61" else TargetArch.Sm52
    return Transformer4BitConfig(
        vocab_size=256,
        n_layers=2,
        d_model=128,
        n_heads=2,
        n_kv_heads=2,
        head_dim=64,
        d_ffn=256,
        q4_group_size=q4_group_size,
        batch_size=2,
        seq_len=32,
        streaming_optimizer=streaming,
        remat_policy=RematPolicy.none(),
        arch=arch,
        optimizer_kind=optimizer_kind,
        q4_embeddings=q4_embeddings,
        tie_embeddings=tie_embeddings,
        max_host_ram_bytes=max_host_ram_bytes,
    )


@pytest.mark.gpu
def test_gpu_mem_info(gpu_ctx: DeviceContext) -> None:
    free_b, total_b = gpu_ctx.mem_info()
    assert 0 < free_b <= total_b


@pytest.mark.gpu
def test_gpu_quantized_adamw_adafactor_and_q4_embedding_kernels(gpu_ctx: DeviceContext) -> None:
    arch = TargetArch.Sm61 if gpu_ctx.default_arch() == "sm_61" else TargetArch.Sm52
    arena = VramArena(gpu_ctx, 16 * 1024 * 1024)
    rng = np.random.default_rng(123)
    params = AdamWParams(lr=1e-2, step=1, rng_seed=77)

    # 8-bit & 4-bit FP32 kernels match CPU ref
    n = 512
    w_init = rng.normal(0.0, 0.5, size=n).astype(np.float32)
    g = rng.normal(0.0, 0.2, size=n).astype(np.float32)

    for bits, layout_fn, kern_cls, cpu_ref in [
        (8, quant8_layout, AdamW8BitF32Kernel, adamw_8bit_f32_cpu_ref),
        (4, quant4_layout, AdamW4BitF32Kernel, adamw_4bit_f32_cpu_ref),
    ]:
        arena.reset()
        lay = layout_fn(n)
        w_buf = arena.alloc_from_numpy(w_init)
        g_buf = arena.alloc_from_numpy(g)
        m_buf = arena.alloc_bytes(lay.total_bytes)
        v_buf = arena.alloc_bytes(lay.total_bytes)
        m_buf.zero_async()
        v_buf.zero_async()
        k = kern_cls.compile(gpu_ctx, arch)
        assert k.jit_stats.registers is not None
        k.launch(w_buf, g_buf, m_buf, v_buf, n, params)
        gpu_ctx.sync_all()
        w_ref, _, _ = cpu_ref(w_init, g, bytes(lay.total_bytes), bytes(lay.total_bytes), params)
        np.testing.assert_allclose(w_buf.to_numpy(), w_ref, atol=1e-4, rtol=1e-4)

        # Also exercise Q4 kernels compile + launch with elem_offset=0
        q4_k_cls = AdamW8BitQ4Kernel if bits == 8 else AdamW4BitQ4Kernel
        qk = q4_k_cls.compile(gpu_ctx, AdamWQ4Config(32, arch))
        w_q4_bytes = quantize_q4_host(w_init, 32)
        wq_buf = arena.alloc_bytes(len(w_q4_bytes))
        wq_buf.copy_from_bytes(w_q4_bytes)
        m_buf.zero_async()
        v_buf.zero_async()
        qk.launch(wq_buf, g_buf, m_buf, v_buf, n, params, elem_offset=0, w_total_numel=n)
        gpu_ctx.sync_all()
        assert np.all(np.isfinite(dequantize_q4_host(wq_buf.to_bytes(), n, 32)))

    # Adafactor 1D + 2D FP32 + 2D Q4 kernels
    arena.reset()
    v1_buf = arena.alloc_tensor([n], DType.F32)
    v1_buf.zero_async()
    w1_buf = arena.alloc_from_numpy(w_init)
    g1_buf = arena.alloc_from_numpy(g)
    af1 = AdafactorF32VectorKernel.compile(gpu_ctx, arch)
    af1.launch(w1_buf, g1_buf, v1_buf, n, params)
    gpu_ctx.sync_all()
    w1_ref, v1_ref = adafactor_1d_f32_cpu_ref(w_init, g, np.zeros(n, dtype=np.float32), params)
    np.testing.assert_allclose(w1_buf.to_numpy(), w1_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(v1_buf.to_numpy(), v1_ref, atol=1e-4, rtol=1e-4)

    rows, cols = 16, 32
    w2 = w_init.reshape(rows, cols)
    g2 = g.reshape(rows, cols)
    arena.reset()
    w2_buf = arena.alloc_from_numpy(w2)
    g2_buf = arena.alloc_from_numpy(g2)
    vr_buf = arena.alloc_tensor([rows], DType.F32)
    vc_buf = arena.alloc_tensor([cols], DType.F32)
    vr_buf.zero_async()
    vc_buf.zero_async()
    scratch = arena.alloc_bytes(adafactor_scratch_bytes(rows, cols))
    fac_k = AdafactorFactors2DKernel.compile(gpu_ctx, arch)
    mat_k = AdafactorF32MatrixKernel.compile(gpu_ctx, arch)
    fac_k.launch(g2_buf, vr_buf, vc_buf, scratch, rows, cols, params)
    mean_vr = AdafactorFactors2DKernel.mean_vr_slice(scratch, rows, cols)
    mat_k.launch(w2_buf, g2_buf, vr_buf, vc_buf, mean_vr, rows, cols, params)
    gpu_ctx.sync_all()
    w2_ref, vr_ref, vc_ref = adafactor_2d_f32_cpu_ref(
        w2, g2, np.zeros(rows, dtype=np.float32), np.zeros(cols, dtype=np.float32), rows, cols, params
    )
    np.testing.assert_allclose(w2_buf.to_numpy(), w2_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(vr_buf.to_numpy(), vr_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(vc_buf.to_numpy(), vc_ref, atol=1e-4, rtol=1e-4)

    af_q4_k = AdafactorQ4Kernel.compile(gpu_ctx, AdamWQ4Config(32, arch))
    w_q4_bytes = quantize_q4_host(w2, 32)
    wq_buf = arena.alloc_bytes(len(w_q4_bytes))
    wq_buf.copy_from_bytes(w_q4_bytes)
    af_q4_k.launch(wq_buf, g2_buf, vr_buf, vc_buf, mean_vr, rows, cols, params)
    gpu_ctx.sync_all()
    assert np.all(np.isfinite(dequantize_q4_host(wq_buf.to_bytes(), n, 32)))

    # Q4 Embedding kernels (F32 and F16)
    arena.reset()
    vocab_size, d_model = 32, 64
    emb_f32 = rng.normal(0.0, 0.5, size=(vocab_size, d_model)).astype(np.float32)
    emb_q4 = quantize_q4_host(emb_f32, 32)
    toks = np.array([0, 7, 31, 12], dtype=np.uint32)
    w_emb_buf = arena.alloc_bytes(len(emb_q4))
    w_emb_buf.copy_from_bytes(emb_q4)
    tok_buf = arena.alloc_from_numpy(toks)
    out_f32 = arena.alloc_tensor([len(toks), d_model], DType.F32)
    out_f16 = arena.alloc_tensor([len(toks), d_model], DType.F16)

    emb_k = EmbeddingFwdQ4Kernel.compile(gpu_ctx, 32, arch)
    emb_k16 = EmbeddingFwdQ4F16Kernel.compile(gpu_ctx, 32, arch)
    emb_k.launch(w_emb_buf, tok_buf, out_f32, len(toks), vocab_size, d_model)
    emb_k16.launch(w_emb_buf, tok_buf, out_f16, len(toks), vocab_size, d_model)
    gpu_ctx.sync_all()

    ref_emb = embedding_fwd_q4_cpu_ref(emb_q4, toks, vocab_size, d_model, 32)
    np.testing.assert_array_equal(out_f32.to_numpy(), ref_emb)
    np.testing.assert_allclose(out_f16.to_numpy().astype(np.float32), ref_emb, atol=2e-3, rtol=2e-3)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "opt_kind",
    [
        OptimizerKind.AdamW8Bit,
        OptimizerKind.AdamW4Bit,
        OptimizerKind.Adafactor,
        OptimizerKind.AdamW8BitCpuOffload,
        OptimizerKind.AdamW4BitCpuOffload,
    ],
)
def test_gpu_transformer_all_high_capacity_optimizers(
    gpu_ctx: DeviceContext, opt_kind: OptimizerKind
) -> None:
    cfg = _tiny_cfg(gpu_ctx, optimizer_kind=opt_kind)
    planned = plan_transformer_memory(cfg)
    eng = Transformer4BitEngine(gpu_ctx, cfg)
    assert eng.memory_stats.vram.total_vram_bytes == planned.vram.total_vram_bytes
    assert eng.memory_stats.host_opt_bytes == planned.host_opt_bytes

    tokens = np.tile(np.arange(cfg.seq_len, dtype=np.uint32) % 64, (cfg.batch_size, 1))
    targets = (tokens + 1) % 64
    losses = [
        eng.train_step(tokens, targets, AdamWParams(lr=2e-2, step=s, rng_seed=s))
        for s in range(1, 9)
    ]
    assert all(np.isfinite(x) for x in losses)
    assert losses[-1] < losses[0], f"{opt_kind.label} loss did not decrease: {losses}"

    # Optimizer state download/upload roundtrip for every OptimizerKind
    w_name = "layers.0.w_qkv"
    m_arr, v_arr = eng.download_optimizer_state_numpy(w_name)
    if opt_kind.is_adafactor:
        assert m_arr.dtype == np.float32 and v_arr.dtype == np.float32
    else:
        assert m_arr.dtype == np.uint8 and v_arr.dtype == np.uint8
    eng.upload_optimizer_state(w_name, m_arr, v_arr)
    m_rt, v_rt = eng.download_optimizer_state_numpy(w_name)
    assert np.array_equal(m_rt, m_arr)
    assert np.array_equal(v_rt, v_arr)


@pytest.mark.gpu
def test_gpu_q4_tied_embeddings_g128_and_interop(gpu_ctx: DeviceContext, tmp_path: Path) -> None:
    cfg = _tiny_cfg(
        gpu_ctx,
        optimizer_kind=OptimizerKind.Adafactor,
        q4_group_size=128,
        q4_embeddings=True,
        tie_embeddings=True,
    )
    with TransformerTrainer(gpu_ctx, cfg) as trainer:
        assert trainer.memory_stats.host_opt_bytes == 0
        tokens = np.tile(np.arange(cfg.seq_len, dtype=np.uint32) % 64, (cfg.batch_size, 1))
        targets = (tokens + 1) % 64
        losses = [trainer.train_step(tokens, targets, lr=2e-2) for _ in range(8)]
        assert losses[-1] < losses[0], f"tied q4 g=128 loss did not decrease: {losses}"

        hf_cfg = json.loads(trainer.engine.hf_config_json())
        assert hf_cfg["tie_word_embeddings"] is True

        base_loss = trainer.eval_loss(tokens, targets)

        # GGUF roundtrip with tied embeddings
        gguf_path = tmp_path / "tied_q4.gguf"
        tok = GgufTokenizerMeta.synthetic_for_vocab(cfg.vocab_size)
        trainer.export_gguf(gguf_path, weight_dtype=GgufExportDType.Q4_0, tokenizer=tok)
        info = read_gguf_info(gguf_path)
        assert info.get_tensor("token_embd.weight") is not None
        assert info.get_tensor("output.weight") is None

        eng_gguf = Transformer4BitEngine(gpu_ctx, cfg)
        eng_gguf.import_gguf(gguf_path)
        assert abs(eng_gguf.eval_loss(tokens, targets) - base_loss) < 0.08

        # Safetensors roundtrip with tied embeddings
        st_path = tmp_path / "tied_q4.safetensors"
        trainer.export_safetensors(st_path, dtype=SafetensorsDType.F32)
        st_hdr = read_safetensors_header(st_path)
        assert "model.embed_tokens.weight" in st_hdr.tensors
        assert "lm_head.weight" not in st_hdr.tensors

        eng_st = Transformer4BitEngine(gpu_ctx, cfg)
        eng_st.import_safetensors(st_path, permute_rope_from_hf=True)
        assert abs(eng_st.eval_loss(tokens, targets) - base_loss) < 0.05


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("src_opt", "dst_opt"),
    [
        (OptimizerKind.AdamW8BitCpuOffload, OptimizerKind.AdamW8Bit),
        (OptimizerKind.AdamW8Bit, OptimizerKind.AdamW8BitCpuOffload),
        (OptimizerKind.AdamW4BitCpuOffload, OptimizerKind.AdamW4Bit),
        (OptimizerKind.Adafactor, OptimizerKind.Adafactor),
    ],
)
def test_gpu_checkpoint_v2_and_cross_placement_resume(
    gpu_ctx: DeviceContext,
    tmp_path: Path,
    src_opt: OptimizerKind,
    dst_opt: OptimizerKind,
) -> None:
    cfg_a = _tiny_cfg(gpu_ctx, optimizer_kind=src_opt, q4_embeddings=True, tie_embeddings=True)
    eng_a = Transformer4BitEngine(gpu_ctx, cfg_a)
    tokens = np.tile(np.arange(cfg_a.seq_len, dtype=np.uint32) % 64, (cfg_a.batch_size, 1))
    targets = (tokens + 1) % 64
    for s in range(1, 4):
        last_loss = eng_a.train_step(tokens, targets, AdamWParams(lr=1e-2, step=s, rng_seed=s))

    ckpt_path = tmp_path / f"{src_opt.label}_to_{dst_opt.label}.xla1080"
    hdr = eng_a.save_checkpoint(
        ckpt_path, TrainingCheckpointMeta(step=3, rng_seed=3, last_loss=last_loss)
    )
    assert hdr.version == CHECKPOINT_VERSION
    assert hdr.mode == CheckpointMode.FullTraining
    assert hdr.arch.q4_embeddings is True
    assert hdr.arch.tie_embeddings is True
    assert hdr.arch.optimizer_kind == src_opt

    hdr_read = read_checkpoint_header(ckpt_path)
    assert hdr_read.version == 2
    assert hdr_read.arch.optimizer_kind == src_opt
    verify_checkpoint_file(ckpt_path)

    cfg_b = _tiny_cfg(gpu_ctx, optimizer_kind=dst_opt, q4_embeddings=True, tie_embeddings=True)
    eng_b = Transformer4BitEngine(gpu_ctx, cfg_b)
    loaded = eng_b.load_checkpoint(ckpt_path)
    assert loaded.loaded_optimizer_state

    # Weights and optimizer states must match bit-for-bit across offload <-> VRAM!
    for desc in eng_a.weight_descriptors():
        assert eng_a.download_weight_bytes(desc.name) == eng_b.download_weight_bytes(desc.name)
        assert eng_a.download_optimizer_state(desc.name) == eng_b.download_optimizer_state(
            desc.name
        )


@pytest.mark.gpu
def test_gpu_max_host_ram_bytes_rejection(gpu_ctx: DeviceContext) -> None:
    cfg = _tiny_cfg(
        gpu_ctx,
        optimizer_kind=OptimizerKind.AdamW8BitCpuOffload,
        max_host_ram_bytes=1,
    )
    with pytest.raises(XlaCodegenError):
        Transformer4BitEngine(gpu_ctx, cfg)
