"""Tests for Phase 8 inference_only mode, bulk raw weight transfer, and streaming DecodeSession."""

from __future__ import annotations

import gc
import sys
import sysconfig
from typing import List

import numpy as np
import pytest

import xla1080
from xla1080 import (
    AdamWParams,
    DecodeSession,
    DecodeStepOutput,
    DeviceContext,
    OptimizerKind,
    PrefillStats,
    RematPolicy,
    SampleConfig,
    TargetArch,
    Transformer4BitConfig,
    Transformer4BitEngine,
    TransformerTrainer,
    XlaCodegenError,
    llama_config,
    plan_memory,
    stream_generate,
)


def _tiny_cfg(
    *,
    seq_len: int = 16,
    f16_residual: bool = False,
    f16_gate_up: bool = False,
    inference_only: bool = False,
    skip_weight_init: bool = False,
    arch: TargetArch = TargetArch.Sm61,
) -> Transformer4BitConfig:
    return Transformer4BitConfig(
        vocab_size=128,
        n_layers=4,
        d_model=128,
        n_heads=2,
        n_kv_heads=1,
        head_dim=64,
        d_ffn=256,
        q4_group_size=32,
        batch_size=1,
        seq_len=seq_len,
        rope_theta=5_000_000.0,
        rms_eps=1e-6,
        remat_policy=RematPolicy.full(),
        streaming_optimizer=True,
        f16_gate_up=f16_gate_up,
        f16_residual=f16_residual,
        lm_head_chunk_tokens=seq_len,
        optimizer_kind=OptimizerKind.AdamW4Bit,
        q4_embeddings=True,
        tie_embeddings=True,
        no_rope_layer_interval=2,
        lm_head_vocab_tile=0,
        arch=arch,
        inference_only=inference_only,
        skip_weight_init=skip_weight_init,
    )


def test_inference_only_memory_plan_and_config_cpu() -> None:
    train_100m = llama_config("100m", batch_size=1, seq_len=512, remat="full")
    inf_100m = llama_config(
        "100m",
        batch_size=1,
        seq_len=512,
        remat="full",
        inference_only=True,
        skip_weight_init=True,
    )
    assert not train_100m.inference_only
    assert not train_100m.skip_weight_init
    assert inf_100m.inference_only
    assert inf_100m.skip_weight_init
    assert train_100m.with_inference_only(True).inference_only
    assert train_100m.with_skip_weight_init(True).skip_weight_init

    mp_train = plan_memory(train_100m)
    mp_inf = plan_memory(inf_100m)
    assert mp_inf.vram.region1_weights_bytes == mp_train.vram.region1_weights_bytes
    assert mp_inf.vram.region1_grad_bytes == 0
    assert mp_inf.vram.region1_opt_bytes == 0
    assert mp_inf.host_opt_bytes == 0
    assert mp_inf.host_staging_bytes == 0
    assert mp_inf.vram.region2_saved_bytes < mp_train.vram.region2_saved_bytes
    assert mp_inf.vram.region3_transient_bytes < mp_train.vram.region3_transient_bytes

    # SmolLM3-3B inference_only leaves >5 GiB headroom on an 8 GiB GTX 1080
    smol_train = llama_config("smollm3-3b", batch_size=1, seq_len=256)
    smol_inf = smol_train.with_inference_only(True)
    sm_t = plan_memory(smol_train)
    sm_i = plan_memory(smol_inf)
    assert sm_i.vram.region1_weights_bytes == sm_t.vram.region1_weights_bytes
    assert sm_i.vram.region1_grad_bytes == 0
    assert sm_i.vram.region1_opt_bytes == 0
    assert sm_i.vram.region2_saved_bytes < 4 * 1024 * 1024
    assert sm_i.total_vram_mib < 2400.0


def test_sample_config_and_free_threading_cpu() -> None:
    sc = SampleConfig()
    assert sc.temperature == pytest.approx(0.8)
    assert sc.top_k == 50
    assert sc.top_p == pytest.approx(0.95)
    assert sc.min_p == pytest.approx(0.0)
    assert sc.repetition_penalty == pytest.approx(1.0)
    assert sc.stop_token_ids == []
    assert sc.seed == 42
    sc.validate()
    assert "SampleConfig(" in repr(sc)

    greedy = SampleConfig.greedy()
    assert greedy.temperature == 0.0
    assert greedy.top_k == 0
    assert greedy.top_p == 1.0
    greedy.validate()

    with pytest.raises(XlaCodegenError):
        SampleConfig(temperature=-0.1).validate()
    with pytest.raises(XlaCodegenError):
        SampleConfig(top_p=0.0).validate()
    with pytest.raises(XlaCodegenError):
        SampleConfig(min_p=1.2).validate()
    with pytest.raises(XlaCodegenError):
        SampleConfig(repetition_penalty=0.0).validate()

    # Verify exports in top-level & transformer modules
    for name in ("SampleConfig", "PrefillStats", "DecodeStepOutput", "DecodeSession"):
        assert hasattr(xla1080, name)
        assert name in xla1080.__all__
        assert hasattr(xla1080.transformer, name)
    assert hasattr(xla1080, "stream_generate")
    assert "stream_generate" in xla1080.__all__

    # Verify free-threading (gil_used = false) on free-threaded builds such as cp315t
    if sysconfig.get_config_var("Py_GIL_DISABLED") == 1 and hasattr(sys, "_is_gil_enabled"):
        assert sys._is_gil_enabled() is False


@pytest.mark.gpu
def test_inference_only_engine_guards_and_zero_spills(gpu_ctx: DeviceContext) -> None:
    arch = gpu_ctx.target_arch
    train_cfg = _tiny_cfg(seq_len=16, f16_residual=True, f16_gate_up=True, arch=arch)
    inf_cfg = train_cfg.with_inference_only(True)

    train_eng = Transformer4BitEngine(gpu_ctx, train_cfg)
    inf_eng = Transformer4BitEngine(gpu_ctx, inf_cfg)

    assert not train_eng.is_inference_only
    assert inf_eng.is_inference_only

    st_inf = inf_eng.vram_stats()
    st_train = train_eng.vram_stats()
    assert st_inf.region1_weights_bytes == st_train.region1_weights_bytes
    assert inf_eng.region1_weights_bytes() == st_train.region1_weights_bytes
    assert st_inf.region1_grad_bytes == 0
    assert st_inf.region1_opt_bytes == 0
    assert st_inf.region2_saved_bytes < st_train.region2_saved_bytes
    assert st_inf.region3_transient_bytes < st_train.region3_transient_bytes
    assert not inf_eng.has_persistent_grads()

    # Zero register spills and zero local stack across all compiled inference kernels
    kstats = inf_eng.jit_kernel_stats()
    assert len(kstats) > 0
    for ks in kstats:
        assert ks.jit_stats.spill_stores_bytes == 0, f"spill_stores in {ks.name}"
        assert ks.jit_stats.spill_loads_bytes == 0, f"spill_loads in {ks.name}"
        assert ks.jit_stats.stack_frame_bytes == 0, f"stack_frame in {ks.name}"

    tokens = np.arange(16, dtype=np.uint32)
    targets = (tokens + 1) % 128
    weights = np.full(16, 1.0 / 16.0, dtype=np.float32)
    opt = AdamWParams(lr=1e-3, step=1, rng_seed=7)

    with pytest.raises(XlaCodegenError):
        inf_eng.train_step(tokens, targets, opt)
    with pytest.raises(XlaCodegenError):
        inf_eng.train_step_profiled(tokens, targets, opt)
    with pytest.raises(XlaCodegenError):
        inf_eng.train_step_weighted(tokens, targets, weights, opt)
    with pytest.raises(XlaCodegenError):
        inf_eng.forward_backward(tokens, targets)
    with pytest.raises(XlaCodegenError):
        inf_eng.init_host_grad_accum()

    # Inference eval_loss matches training engine identically
    assert inf_eng.eval_loss(tokens, targets) == pytest.approx(
        train_eng.eval_loss(tokens, targets), abs=1e-6
    )


@pytest.mark.gpu
def test_decode_session_parity_lcp_chunked_stream_and_compaction(gpu_ctx: DeviceContext) -> None:
    arch = gpu_ctx.target_arch
    cfg = _tiny_cfg(seq_len=16, f16_residual=False, f16_gate_up=False, inference_only=True, arch=arch)
    engine = Transformer4BitEngine(gpu_ctx, cfg)

    prompt = [3, 17, 42, 99, 5, 11, 23, 64, 7, 19, 88, 12]
    greedy = SampleConfig.greedy()

    # 1. Greedy token & logprob parity vs generate_batch
    batch_res = engine.generate_batch(
        [prompt],
        max_new_tokens=6,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        seed=42,
        max_kv_len=32,
    )

    session = DecodeSession(gpu_ctx, engine, max_kv_len=32)
    assert session.max_kv_len == 32
    assert session.kv_len == 0
    assert session.kv_cache_bytes > 0
    assert session.pinned_prefix_len == 0
    assert session.cached_tokens == []
    assert not session.has_last_logits
    assert "DecodeSession(" in repr(session)

    pf_full = session.prefill(engine, gpu_ctx, prompt)
    assert isinstance(pf_full, PrefillStats)
    assert "PrefillStats(" in repr(pf_full)
    assert pf_full.prompt_tokens == len(prompt)
    assert pf_full.reused_tokens == 0
    assert pf_full.prefilled_tokens == len(prompt)
    assert pf_full.kv_len == len(prompt)
    assert session.has_last_logits
    assert session.cached_tokens == prompt

    step_outs: List[DecodeStepOutput] = []
    for _ in range(6):
        out = session.step(engine, gpu_ctx, greedy)
        assert isinstance(out, DecodeStepOutput)
        assert "DecodeStepOutput(" in repr(out)
        assert np.isfinite(out.logprob)
        assert np.isfinite(out.entropy) and out.entropy >= 0.0
        step_outs.append(out)

    assert [o.token_id for o in step_outs] == batch_res.sequences[0]
    for o, ref_lp in zip(step_outs, batch_res.token_logprobs[0]):
        assert o.logprob == pytest.approx(ref_lp, abs=5e-3)

    # 2. Multi-turn LCP prefix cache hit (reused_tokens > 0)
    turn2_prompt = prompt + [o.token_id for o in step_outs[:3]] + [2, 4, 6]
    pf_lcp = session.prefill(engine, gpu_ctx, turn2_prompt)
    assert pf_lcp.reused_tokens == len(prompt) + 3
    assert pf_lcp.prefilled_tokens == 3
    assert pf_lcp.kv_len == len(turn2_prompt)

    # Exact 100% cache hit
    pf_hit = session.prefill(engine, gpu_ctx, turn2_prompt)
    assert pf_hit.reused_tokens == len(turn2_prompt)
    assert pf_hit.prefilled_tokens == 0

    # 3. Chunked prefill parity (chunk_size=3 matches full prefill token-for-token)
    session.reset()
    assert session.kv_len == 0
    assert not session.has_last_logits
    pf_chunk = session.prefill(engine, gpu_ctx, prompt, chunk_size=3)
    assert pf_chunk.reused_tokens == 0
    assert pf_chunk.prefilled_tokens == len(prompt)
    chunk_toks = [session.step(engine, gpu_ctx, greedy).token_id for _ in range(6)]
    assert chunk_toks == batch_res.sequences[0]

    # 4. generate_stream with cancellation callback returning explicit False
    session.reset()
    seen: List[int] = []

    def cancel_after_3(out: DecodeStepOutput) -> bool | None:
        seen.append(out.token_id)
        if len(seen) >= 3:
            return False
        return None

    pf_s, outs_s = session.generate_stream(
        engine,
        gpu_ctx,
        prompt,
        sample_cfg=greedy,
        max_new_tokens=6,
        on_token=cancel_after_3,
    )
    assert pf_s.prompt_tokens == len(prompt)
    assert len(outs_s) == 3
    assert seen == batch_res.sequences[0][:3]
    assert [o.token_id for o in outs_s] == batch_res.sequences[0][:3]

    # Python generator wrapper stream_generate
    prefill_seen: List[PrefillStats] = []
    gen_outs = list(
        stream_generate(
            session,
            engine,
            gpu_ctx,
            prompt,
            sample_cfg=greedy,
            max_new_tokens=6,
            on_prefill=prefill_seen.append,
        )
    )
    assert len(prefill_seen) == 1
    assert prefill_seen[0].reused_tokens > 0
    assert [o.token_id for o in gen_outs] == batch_res.sequences[0]

    # 5. Pinned prefix + truncate + compact_suffix
    session.reset()
    session.prefill(engine, gpu_ctx, prompt)
    pinned_len = 6
    session.set_pinned_prefix_len(pinned_len)
    assert session.pinned_prefix_len == pinned_len

    # Truncating below pinned_prefix_len must error
    with pytest.raises(XlaCodegenError):
        session.truncate(pinned_len - 1)

    # Truncating to >= pinned_prefix_len succeeds
    session.truncate(pinned_len + 2)
    assert session.kv_len == pinned_len + 2
    assert not session.has_last_logits

    new_suffix = [10, 20, 30, 40]
    pf_compact = session.compact_suffix(engine, gpu_ctx, new_suffix, chunk_size=2)
    assert pf_compact.reused_tokens == pinned_len
    assert pf_compact.prefilled_tokens == len(new_suffix)
    assert session.cached_tokens == prompt[:pinned_len] + new_suffix
    compacted_next = [session.step(engine, gpu_ctx, greedy).token_id for _ in range(4)]

    # Verify compacted continuation matches a clean from-scratch prefill of pinned + new_suffix
    session.reset()
    session.prefill(engine, gpu_ctx, prompt[:pinned_len] + new_suffix)
    fresh_next = [session.step(engine, gpu_ctx, greedy).token_id for _ in range(4)]
    assert compacted_next == fresh_next

    # 6. reset_seed determinism for stochastic sampling
    stoch = SampleConfig(temperature=0.9, top_k=20, top_p=0.9, min_p=0.05, seed=1234)
    session.reset()
    session.prefill(engine, gpu_ctx, prompt)
    session.reset_seed(777)
    seq_a = [session.step(engine, gpu_ctx, stoch).token_id for _ in range(5)]

    session.reset()
    session.prefill(engine, gpu_ctx, prompt)
    session.reset_seed(777)
    seq_b = [session.step(engine, gpu_ctx, stoch).token_id for _ in range(5)]
    assert seq_a == seq_b


@pytest.mark.gpu
def test_inference_training_weight_swap_zero_vram_leak(gpu_ctx: DeviceContext) -> None:
    arch = gpu_ctx.target_arch
    train_cfg = _tiny_cfg(seq_len=16, f16_residual=True, f16_gate_up=True, arch=arch)
    inf_cfg = train_cfg.with_inference_only(True).with_skip_weight_init(True)
    train_fast_cfg = train_cfg.with_skip_weight_init(True)

    tokens = np.arange(16, dtype=np.uint32)
    targets = (tokens + 1) % 128
    weights = np.full(16, 1.0 / 16.0, dtype=np.float32)

    # Warm up CUDA context/driver caches across both training and inference paths before
    # measuring the VRAM baseline.
    trainer = TransformerTrainer(gpu_ctx, train_cfg)
    raw = trainer.export_raw_weights()
    assert len(raw) == trainer.engine.region1_weights_bytes()
    del trainer
    gc.collect()
    inf_warm = Transformer4BitEngine(gpu_ctx, inf_cfg)
    inf_warm.import_raw_weights(raw)
    sess_warm = DecodeSession(gpu_ctx, inf_warm, max_kv_len=32)
    sess_warm.prefill(inf_warm, gpu_ctx, [1, 2, 3, 4])
    _ = sess_warm.step(inf_warm, gpu_ctx, SampleConfig.greedy())
    del sess_warm
    del inf_warm
    gc.collect()
    gpu_ctx.sync_all()
    free_baseline, _ = gpu_ctx.mem_info()

    # Repeated inference <-> training swap cycles verifying bit-exact parity and 0 MiB VRAM leak
    for cycle in range(3):
        # 1. Inference engine + DecodeSession
        inf_eng = Transformer4BitEngine(gpu_ctx, inf_cfg)
        inf_eng.import_raw_weights(raw)
        inf_loss = inf_eng.eval_loss(tokens, targets)

        sess = DecodeSession(gpu_ctx, inf_eng, max_kv_len=32)
        sess.prefill(inf_eng, gpu_ctx, [1, 2, 3, 4])
        _ = sess.step(inf_eng, gpu_ctx, SampleConfig.greedy())
        del sess
        del inf_eng
        gc.collect()
        gpu_ctx.sync_all()

        # 2. Training engine via TransformerTrainer: verify exact loss parity, run weighted step
        trainer = TransformerTrainer(gpu_ctx, train_fast_cfg)
        trainer.import_raw_weights(raw)
        assert trainer.eval_loss(tokens, targets) == pytest.approx(inf_loss, abs=1e-6)

        w_res = trainer.train_step_weighted(tokens, targets, weights, lr=2e-3)
        assert np.isfinite(w_res.loss)
        trainer.init_host_grad_accum(32 * 1024 * 1024)
        trainer.accumulate_microbatch(tokens, targets, weights)
        trainer.zero_accumulated_grads()
        assert trainer.engine.accumulated_microbatches() == 0
        trainer.drop_host_grad_accum()

        # Export updated weights for next cycle
        raw = trainer.export_raw_weights()
        del trainer
        gc.collect()
        gpu_ctx.sync_all()

        free_after, _ = gpu_ctx.mem_info()
        leaked_bytes = max(0, free_baseline - free_after)
        assert leaked_bytes < 1024 * 1024, (
            f"VRAM leak detected after swap cycle {cycle}: "
            f"baseline_free={free_baseline}, after_free={free_after}, delta={leaked_bytes} B"
        )
