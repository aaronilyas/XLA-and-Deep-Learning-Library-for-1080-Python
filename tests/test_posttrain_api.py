"""GPU verification tests for post-training, SmolLM3 NoPE/BF16, host grad accum, and KV decode APIs."""

from __future__ import annotations

import numpy as np
import pytest

import xla1080


def _tiny_smollm3_cfg(seq_len: int = 16, chunk_t: int = 8, vocab_tile: int = 64) -> xla1080.Transformer4BitConfig:
    return xla1080.Transformer4BitConfig(
        vocab_size=256,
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
        remat_policy=xla1080.RematPolicy.full(),
        streaming_optimizer=True,
        f16_gate_up=False,
        f16_residual=False,
        lm_head_chunk_tokens=chunk_t,
        optimizer_kind=xla1080.OptimizerKind.AdamW4Bit,
        q4_embeddings=True,
        tie_embeddings=True,
        no_rope_layer_interval=2,
        lm_head_vocab_tile=vocab_tile,
    )


def test_smollm3_preset_and_cpu_plan() -> None:
    cfg = xla1080.Transformer4BitConfig.preset_smollm3_3b(1, 1024)
    assert cfg.vocab_size == 128_256
    assert cfg.n_layers == 36
    assert cfg.no_rope_layer_interval == 4
    assert cfg.lm_head_vocab_tile == 32_768
    assert cfg.is_nope_layer(3)
    assert not cfg.is_nope_layer(0)

    plan = xla1080.plan_memory(cfg)
    assert plan.total_vram_bytes < 5_800_000_000
    assert xla1080.IGNORE_TARGET_ID == 0xFFFFFFFF

    cfg2 = xla1080.llama_config("smollm3-3b", batch_size=1, seq_len=1024)
    assert cfg2.no_rope_layer_interval == 4
    assert cfg2.lm_head_vocab_tile == 32_768


@pytest.mark.gpu
def test_masked_sft_host_accum_rl_weights_and_kv_decode(gpu_ctx: xla1080.DeviceContext) -> None:
    cfg = _tiny_smollm3_cfg(seq_len=16, chunk_t=8, vocab_tile=64)
    eng = xla1080.Transformer4BitEngine(gpu_ctx, cfg)

    toks = np.arange(16, dtype=np.uint32)
    tgts = np.arange(1, 17, dtype=np.uint32)
    tgts_masked = tgts.copy()
    tgts_masked[:8] = xla1080.IGNORE_TARGET_ID

    ev = eng.eval_token_logprobs(toks, tgts_masked)
    assert ev.valid_tokens == 8
    assert np.all(ev.logprobs[:8] == 0.0)
    assert np.all(ev.entropies[:8] == 0.0)
    assert abs(ev.mean_loss - eng.eval_loss_masked(toks, tgts_masked)) < 1e-5

    # Host FP16 gradient accumulation + global norm clipping + tiled w_lm
    host_bytes = eng.init_host_grad_accum(64 * 1024 * 1024)
    assert host_bytes > 0 and eng.has_host_grad_accum()

    init_loss = eng.eval_loss_masked(toks, tgts_masked)
    for step in range(1, 15):
        r1 = eng.accumulate_microbatch(toks, tgts_masked)
        r2 = eng.accumulate_microbatch(toks, tgts_masked)
        assert eng.accumulated_microbatches() == 2
        assert np.isfinite(r1.loss) and np.isfinite(r2.loss)
        opt = xla1080.AdamWParams(lr=3e-3, weight_decay=0.0, step=step, rng_seed=step * 997)
        res = eng.apply_accumulated_grads(opt, grad_scale=0.5, max_grad_norm=1.0)
        assert res.microbatches == 2
        assert eng.accumulated_microbatches() == 0
        assert res.raw_grad_norm > 0.0
    final_loss = eng.eval_loss_masked(toks, tgts_masked)
    assert final_loss < init_loss - 0.3

    eng.drop_host_grad_accum()
    assert not eng.has_host_grad_accum()

    # Batched KV-cache decode parity vs eval_token_logprobs on RoPE + NoPE layers
    p0 = [1, 17, 42, 99, 5]
    p1 = [3, 8, 12, 77, 100, 14, 65]
    gen = eng.generate_batch([p0, p1], max_new_tokens=6, temperature=0.0, top_k=0, top_p=1.0)
    assert len(gen) == 2
    assert len(gen[0]) == 6 and len(gen[1]) == 6
    for b, prompt in enumerate([p0, p1]):
        full = prompt + gen.sequences[b]
        t_in = np.zeros(16, dtype=np.uint32)
        y_in = np.full(16, xla1080.IGNORE_TARGET_ID, dtype=np.uint32)
        t_in[: len(full) - 1] = full[:-1]
        y_in[: len(full) - 1] = full[1:]
        ev_full = eng.eval_token_logprobs(t_in, y_in)
        for k, lp in enumerate(gen.token_logprobs[b]):
            pos = len(prompt) - 1 + k
            assert abs(lp - float(ev_full.logprobs[pos])) < 5e-3


@pytest.mark.gpu
def test_bf16_safetensors_dir_and_bpe_gguf_export(
    gpu_ctx: xla1080.DeviceContext, tmp_path
) -> None:
    cfg = _tiny_smollm3_cfg(seq_len=8, chunk_t=8, vocab_tile=0)
    eng = xla1080.Transformer4BitEngine(gpu_ctx, cfg)
    toks = np.arange(8, dtype=np.uint32)
    tgts = np.arange(1, 9, dtype=np.uint32)
    orig_loss = eng.eval_loss(toks, tgts)

    st_dir = tmp_path / "bf16_model"
    st_dir.mkdir()
    eng.export_safetensors(
        st_dir / "model.safetensors",
        xla1080.SafetensorsExportOptions(dtype=xla1080.SafetensorsDType.BF16),
    )
    eng2 = xla1080.Transformer4BitEngine(gpu_ctx, cfg)
    n_loaded = eng2.import_safetensors_dir(st_dir, permute_rope_from_hf=True)
    assert n_loaded > 0
    assert abs(eng2.eval_loss(toks, tgts) - orig_loss) < 0.05

    bpe_tok = xla1080.GgufTokenizerMeta.from_bpe(
        tokens=[f"tok_{i}" for i in range(256)],
        merges=["a b"],
        token_types=[1] * 256,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        pre="llama-bpe",
        chat_template=None,
    )
    gguf_path = tmp_path / "smol.gguf"
    eng.export_gguf(
        gguf_path,
        xla1080.GgufExportOptions(weight_dtype=xla1080.GgufExportDType.Q4_0, tokenizer=bpe_tok),
    )
    meta = xla1080.read_gguf_info(gguf_path).metadata_dict()
    assert meta["general.architecture"] == "smollm3"
    assert meta["smollm3.rope.no_rope_layer_step"] == 2
    assert meta["tokenizer.ggml.model"] == "gpt2"
