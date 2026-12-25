import json
from pathlib import Path

import numpy as np
import pytest

from xla1080 import (
    AdamWParams,
    CheckpointMode,
    DeviceContext,
    GgufExportDType,
    GgufExportOptions,
    GgufTokenizerMeta,
    RematPolicy,
    SafetensorsDType,
    SafetensorsExportOptions,
    TargetArch,
    TrainingCheckpointMeta,
    Transformer4BitConfig,
    Transformer4BitEngine,
    TransformerTrainer,
    XlaCheckpointError,
    permute_rope_hf_to_interleaved,
    permute_rope_interleaved_to_hf,
    read_checkpoint_header,
    read_gguf_info,
    read_safetensors_header,
    repack_gguf_q4_0_to_q4,
    repack_q4_to_gguf_q4_0,
    verify_checkpoint_file,
)


def _tiny_cfg(
    gpu_ctx: DeviceContext,
    batch_size: int = 2,
    seq_len: int = 32,
    streaming: bool = True,
    policy: RematPolicy | None = None,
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
        q4_group_size=32,
        batch_size=batch_size,
        seq_len=seq_len,
        streaming_optimizer=streaming,
        remat_policy=policy or RematPolicy.none(),
        arch=arch,
    )


def test_tiny_transformer_loss_decrease_and_zero_spills(gpu_ctx: DeviceContext) -> None:
    cfg = _tiny_cfg(gpu_ctx)
    eng = Transformer4BitEngine(gpu_ctx, cfg)
    for ks in eng.jit_kernel_stats():
        assert (ks.jit_stats.spill_stores_bytes or 0) == 0, ks.name
        assert (ks.jit_stats.spill_loads_bytes or 0) == 0, ks.name
        assert (ks.jit_stats.stack_frame_bytes or 0) == 0, ks.name

    assert eng.vram_stats().region1_grad_bytes == 0
    tokens_2d = np.tile(np.arange(cfg.seq_len, dtype=np.uint32) % 64, (cfg.batch_size, 1))
    targets_2d = (tokens_2d + 1) % 64
    tokens_1d = tokens_2d.ravel()
    targets_1d = targets_2d.ravel()

    # Non-contiguous and wrong dtype rejected.
    with pytest.raises(ValueError):
        eng.train_step(tokens_2d[:, ::2], targets_2d[:, ::2], AdamWParams())
    with pytest.raises(TypeError):
        eng.train_step(tokens_2d.astype(np.int32), targets_2d, AdamWParams())

    losses = []
    for step in range(1, 11):
        opt = AdamWParams(lr=2e-2, step=step, rng_seed=step)
        t_in = tokens_2d if step % 2 == 0 else tokens_1d
        tg_in = targets_2d if step % 2 == 0 else targets_1d
        losses.append(eng.train_step(t_in, tg_in, opt))
    assert losses[-1] < losses[0], f"loss did not decrease: {losses}"

    prof = eng.train_step_profiled(tokens_2d, targets_2d, AdamWParams(lr=1e-2, step=11, rng_seed=11))
    assert np.isfinite(prof.loss) and prof.total_ms > 0.0

    # Also test ergonomic TransformerTrainer context manager.
    with TransformerTrainer(gpu_ctx, cfg) as trainer:
        l0 = trainer.train_step(tokens_2d, targets_2d, lr=1e-2)
        assert np.isfinite(l0)


def test_checkpoint_bit_exact_cross_config_and_corruption(
    gpu_ctx: DeviceContext, tmp_path: Path
) -> None:
    cfg_a = _tiny_cfg(gpu_ctx, batch_size=2, seq_len=32, streaming=False, policy=RematPolicy.none())
    eng_a = Transformer4BitEngine(gpu_ctx, cfg_a)
    tokens = np.tile(np.arange(32, dtype=np.uint32) % 64, (2, 1))
    targets = (tokens + 1) % 64
    for s in range(1, 4):
        last_loss = eng_a.train_step(tokens, targets, AdamWParams(lr=1e-2, step=s, rng_seed=s))

    ckpt_path = tmp_path / "step3.xla1080"
    meta = TrainingCheckpointMeta(step=3, rng_seed=3, last_loss=last_loss, include_grads=True)
    hdr = eng_a.save_checkpoint(ckpt_path, meta)
    assert hdr.mode == CheckpointMode.FullTraining
    assert read_checkpoint_header(ckpt_path).meta.step == 3
    verify_checkpoint_file(ckpt_path)

    # Cross-config resume (different batch_size, streaming=True, RematPolicy.full()).
    cfg_b = _tiny_cfg(gpu_ctx, batch_size=1, seq_len=32, streaming=True, policy=RematPolicy.full())
    eng_b = Transformer4BitEngine(gpu_ctx, cfg_b)
    loaded = eng_b.load_checkpoint(ckpt_path)
    assert loaded.loaded_optimizer_state
    assert not loaded.loaded_grads  # streaming=True skips persistent grads cleanly

    # Weight bytes must be bit-exact.
    for desc in eng_a.weight_descriptors():
        assert eng_a.download_weight_bytes(desc.name) == eng_b.download_weight_bytes(desc.name)

    # Corrupt one byte and verify atomic rejection raises XlaCheckpointError.
    corrupt_path = tmp_path / "corrupt.xla1080"
    raw = bytearray(ckpt_path.read_bytes())
    raw[-1] ^= 0xFF
    corrupt_path.write_bytes(raw)
    with pytest.raises(XlaCheckpointError):
        verify_checkpoint_file(corrupt_path)
    with pytest.raises(XlaCheckpointError):
        eng_b.load_checkpoint(corrupt_path)


def test_gguf_and_safetensors_roundtrips(gpu_ctx: DeviceContext, tmp_path: Path) -> None:
    cfg = _tiny_cfg(gpu_ctx, batch_size=1, seq_len=32)
    eng = Transformer4BitEngine(gpu_ctx, cfg)
    tokens = np.arange(32, dtype=np.uint32).reshape(1, 32)
    targets = (tokens + 1) % 64
    base_loss = eng.eval_loss(tokens, targets)

    # Direct repack Q4Block <-> Q4_0 check.
    w_q4 = eng.download_weight_bytes("layers.0.w_qkv")
    numel = eng.weight_descriptor("layers.0.w_qkv").numel
    q4_0 = repack_q4_to_gguf_q4_0(w_q4, numel, 32)
    w_back = repack_gguf_q4_0_to_q4(q4_0, numel, 32)
    assert len(w_back) == len(w_q4)

    # GGUF Q4_0 / F16 / F32 export & import + tokenizer transplant.
    for dt in (GgufExportDType.Q4_0, GgufExportDType.F16, GgufExportDType.F32):
        path = tmp_path / f"model_{dt.name.lower()}.gguf"
        tok = GgufTokenizerMeta.synthetic_for_vocab(cfg.vocab_size)
        opts = GgufExportOptions(weight_dtype=dt, model_name="test-xla1080", tokenizer=tok)
        eng.export_gguf(path, opts)
        info = read_gguf_info(path)
        assert info.version == 3
        meta_dict = info.metadata_dict()
        assert meta_dict["general.architecture"] == "llama"
        tok_back = GgufTokenizerMeta.from_gguf(path)
        assert len(tok_back.tokens) == cfg.vocab_size

        eng2 = Transformer4BitEngine(gpu_ctx, cfg)
        eng2.import_gguf(path)
        loss2 = eng2.eval_loss(tokens, targets)
        tol = 0.05 if dt == GgufExportDType.Q4_0 else 0.02
        assert abs(loss2 - base_loss) < tol, (dt, base_loss, loss2)

    # Safetensors F32/F16 + RoPE permutation + config.json check.
    w_dummy = np.arange(2 * 64 * 128, dtype=np.float32).reshape(2 * 64, 128)
    assert np.array_equal(
        permute_rope_hf_to_interleaved(permute_rope_interleaved_to_hf(w_dummy, 2, 64, 128), 2, 64, 128),
        w_dummy,
    )
    hf_cfg = json.loads(eng.hf_config_json())
    assert hf_cfg["model_type"] == "llama"
    assert hf_cfg["num_hidden_layers"] == cfg.n_layers

    for dt in (SafetensorsDType.F32, SafetensorsDType.F16):
        st_path = tmp_path / f"model_{dt.name.lower()}.safetensors"
        eng.export_safetensors(st_path, SafetensorsExportOptions(dtype=dt))
        hdr = read_safetensors_header(st_path)
        assert hdr.metadata["xla1080.rope_layout"] == "half_split"
        eng3 = Transformer4BitEngine(gpu_ctx, cfg)
        eng3.import_safetensors(st_path, permute_rope_from_hf=True)
        loss3 = eng3.eval_loss(tokens, targets)
        assert abs(loss3 - base_loss) < 0.02, (dt, base_loss, loss3)


def test_forward_backward_and_tensor_accessors(gpu_ctx: DeviceContext) -> None:
    cfg = _tiny_cfg(gpu_ctx, batch_size=2, seq_len=32, streaming=False)
    eng = Transformer4BitEngine(gpu_ctx, cfg)
    assert eng.has_persistent_grads()

    tokens = np.tile(np.arange(32, dtype=np.uint32) % 64, (2, 1))
    targets = (tokens + 1) % 64
    loss = eng.forward_backward(tokens, targets)
    assert np.isfinite(loss)

    w_name = "layers.0.w_qkv"
    w_bytes = eng.download_weight_bytes(w_name)
    eng.upload_weight_bytes(w_name, w_bytes)
    assert eng.download_weight_bytes(w_name) == w_bytes

    g_arr = eng.download_grad_numpy(w_name)
    assert g_arr is not None and np.all(np.isfinite(g_arr))
    g_bytes = eng.download_grad_bytes(w_name)
    assert g_bytes is not None
    eng.upload_grad_bytes(w_name, g_bytes)
    assert eng.download_grad_bytes(w_name) == g_bytes
    assert np.array_equal(eng.download_grad_numpy(w_name), g_arr)

    m_arr, v_arr = eng.download_optimizer_state_numpy(w_name)
    assert m_arr.dtype == np.float32 and v_arr.dtype == np.float32
    m_new = np.full_like(m_arr, 0.25)
    v_new = np.full_like(v_arr, 0.5)
    eng.upload_optimizer_state(w_name, m_new, v_new)
    m_rt, v_rt = eng.download_optimizer_state_numpy(w_name)
    assert np.array_equal(m_rt, m_new)
    assert np.array_equal(v_rt, v_new)

    eng.zero_grads()
    eng.zero_optimizer_states()
    assert np.all(eng.download_grad_numpy(w_name) == 0.0)
    m_zero, v_zero = eng.download_optimizer_state_numpy(w_name)
    assert np.all(m_zero == 0.0) and np.all(v_zero == 0.0)
