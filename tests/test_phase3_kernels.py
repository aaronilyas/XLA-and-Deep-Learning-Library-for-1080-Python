import numpy as np
import pytest

from xla1080 import (
    AdamWF32Kernel,
    AdamWParams,
    AdamWQ4Config,
    AdamWQ4StochasticKernel,
    DeviceContext,
    EpilogueKind,
    FlashAttnBwdKernel,
    FlashAttnConfig,
    FlashAttnFwdKernel,
    FlashAttnLayout,
    GemmF32Config,
    GemmF32Kernel,
    GemmQ4Config,
    GemmQ4Kernel,
    GemmQ4Variant,
    TargetArch,
    VramArena,
    XlaRuntimeError,
    adamw_f32_cpu_ref,
    adamw_q4_expected_fp32_cpu_ref,
    allclose_f32,
    compare_f32,
    dequantize_q4_bytes,
    flash_attn_bwd_cpu_ref,
    flash_attn_fwd_cpu_ref,
    flash_attn_lse_bytes,
    flash_attn_workspace_bytes,
    quantize_q4_bytes,
)


def _det_f32(shape: tuple[int, ...], seed: int, scale: float = 0.5) -> np.ndarray:
    n = int(np.prod(shape))
    idx = np.arange(n, dtype=np.int64)
    return ((((idx * 41 + seed * 97) % 1009).astype(np.float32) / 504.0 - 1.0) * scale).reshape(shape)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _assert_zero_spills(jit_stats, label: str) -> None:
    assert (jit_stats.spill_stores_bytes or 0) == 0, f"{label} spill stores: {jit_stats}"
    assert (jit_stats.spill_loads_bytes or 0) == 0, f"{label} spill loads: {jit_stats}"
    assert (jit_stats.stack_frame_bytes or 0) == 0, f"{label} stack bytes: {jit_stats}"


def _assert_close(
    got: np.ndarray,
    ref: np.ndarray,
    rtol: float,
    atol: float,
    max_abs: float,
    label: str = "",
) -> None:
    got_1d = got.ravel().astype(np.float32, copy=False)
    ref_1d = ref.ravel().astype(np.float32, copy=False)
    stats = compare_f32(got_1d, ref_1d)
    assert not stats.has_nan_or_inf_mismatch, f"{label}: NaN/Inf mismatch: {stats}"
    assert allclose_f32(got_1d, ref_1d, rtol, atol), f"{label}: not allclose (rtol={rtol}, atol={atol}): {stats}"
    assert stats.max_abs_err <= max_abs, f"{label}: max_abs_err {stats.max_abs_err} > {max_abs}: {stats}"


def test_gemm_f32_transposes_and_epilogues(gpu_ctx: DeviceContext) -> None:
    arch = TargetArch.Sm61 if gpu_ctx.default_arch() == "sm_61" else TargetArch.Sm52
    arena = VramArena(gpu_ctx, 32 * 1024 * 1024)
    m, n, k = 37, 53, 29

    for t_lhs, t_rhs in ((False, False), (False, True), (True, False), (True, True)):
        a = _det_f32((k, m) if t_lhs else (m, k), 1 + int(t_lhs), 0.7)
        b = _det_f32((n, k) if t_rhs else (k, n), 5 + int(t_rhs), 0.7)
        a_ref = a.T if t_lhs else a
        b_ref = b.T if t_rhs else b
        ref = a_ref @ b_ref

        kern = GemmF32Kernel.compile(gpu_ctx, GemmF32Config.baseline(t_lhs, t_rhs, EpilogueKind.NONE, arch))
        _assert_zero_spills(kern.jit_stats, f"gemm_f32_{t_lhs}_{t_rhs}")
        arena.reset()
        a_d = arena.alloc_from_numpy(a)
        b_d = arena.alloc_from_numpy(b)
        c_d = arena.alloc_tensor([m, n], np.float32)
        kern.launch(a_d, b_d, c_d, m, n, k)
        gpu_ctx.compute_stream().synchronize()
        assert compare_f32(c_d.to_numpy().ravel(), ref.ravel()).within_tol(1e-4, 1e-4)

    # All 8 epilogues on NT.
    a = _det_f32((m, k), 11, 1.0)
    b = _det_f32((n, k), 13, 1.0)
    bias = _det_f32((n,), 17, 1.5)
    base = a @ b.T
    for ep in (
        EpilogueKind.NONE,
        EpilogueKind.BIAS,
        EpilogueKind.SILU,
        EpilogueKind.BIAS_SILU,
        EpilogueKind.CAST_F16,
        EpilogueKind.CAST_I8,
        EpilogueKind.BIAS_CAST_F16,
        EpilogueKind.BIAS_CAST_I8,
    ):
        kern = GemmF32Kernel.compile(gpu_ctx, GemmF32Config.baseline(False, True, ep, arch))
        _assert_zero_spills(kern.jit_stats, f"gemm_f32_{ep}")
        arena.reset()
        a_d = arena.alloc_from_numpy(a)
        b_d = arena.alloc_from_numpy(b)
        bias_d = arena.alloc_from_numpy(bias) if ep.has_bias else None
        out_dt = np.float32 if ep.output_elem_bytes == 4 else (np.float16 if ep.output_elem_bytes == 2 else np.int8)
        c_d = arena.alloc_tensor([m, n], out_dt)
        kern.launch(a_d, b_d, c_d, m, n, k, bias=bias_d)
        gpu_ctx.compute_stream().synchronize()
        got = c_d.to_numpy().astype(np.float32)
        exp = base + (bias[None, :] if ep.has_bias else 0.0)
        if ep.has_silu:
            exp = _silu(exp)
        if out_dt is np.float32:
            assert compare_f32(got.ravel(), exp.ravel()).within_tol(1e-4, 2e-4), ep
        elif out_dt is np.float16:
            assert compare_f32(got.ravel(), exp.ravel()).within_tol(2e-2, 3e-3), ep
        else:
            exp_i8 = np.clip(np.round(exp), -128.0, 127.0)
            assert np.max(np.abs(got - exp_i8)) <= 1.0, ep


def test_gemm_q4_decode_and_epilogues(gpu_ctx: DeviceContext) -> None:
    arch = TargetArch.Sm61 if gpu_ctx.default_arch() == "sm_61" else TargetArch.Sm52
    arena = VramArena(gpu_ctx, 32 * 1024 * 1024)

    # M=1 decode (Gemv) + larger tile
    kern_nt = GemmQ4Kernel.compile(gpu_ctx, GemmQ4Config.baseline(32, True, EpilogueKind.NONE, arch))
    _assert_zero_spills(kern_nt.jit_stats, "gemm_q4_nt")
    for m, n, k in ((1, 256, 256), (37, 53, 64)):
        a = _det_f32((m, k), 3, 0.7)
        b_raw = _det_f32((n, k), 9, 0.7)
        b_q4 = quantize_q4_bytes(b_raw, 32)
        b_deq = dequantize_q4_bytes(b_q4, n * k, 32).reshape(n, k)
        ref = a @ b_deq.T
        arena.reset()
        a_d = arena.alloc_from_numpy(a)
        b_d = arena.alloc_bytes(len(b_q4))
        b_d.copy_from_bytes(b_q4)
        c_d = arena.alloc_tensor([m, n], np.float32)
        if m == 1:
            assert kern_nt.select_variant(m, n, k) == GemmQ4Variant.Gemv
        kern_nt.launch(a_d, b_d, c_d, m, n, k)
        gpu_ctx.compute_stream().synchronize()
        _assert_close(c_d.to_numpy(), ref, rtol=1e-4, atol=1e-4, max_abs=1e-4, label=f"q4_nt_{m}x{n}x{k}")

    # All 8 epilogues on Q4 NT
    m, n, k = 35, 43, 64
    a = _det_f32((m, k), 21, 0.8)
    b_raw = _det_f32((n, k), 23, 0.8)
    bias = _det_f32((n,), 25, 1.0)
    b_q4 = quantize_q4_bytes(b_raw, 32)
    base = a @ dequantize_q4_bytes(b_q4, n * k, 32).reshape(n, k).T
    for ep in (
        EpilogueKind.NONE,
        EpilogueKind.BIAS,
        EpilogueKind.SILU,
        EpilogueKind.BIAS_SILU,
        EpilogueKind.CAST_F16,
        EpilogueKind.CAST_I8,
        EpilogueKind.BIAS_CAST_F16,
        EpilogueKind.BIAS_CAST_I8,
    ):
        kern = GemmQ4Kernel.compile(gpu_ctx, GemmQ4Config.baseline(32, True, ep, arch))
        _assert_zero_spills(kern.jit_stats, f"gemm_q4_{ep}")
        arena.reset()
        a_d = arena.alloc_from_numpy(a)
        b_d = arena.alloc_bytes(len(b_q4))
        b_d.copy_from_bytes(b_q4)
        bias_d = arena.alloc_from_numpy(bias) if ep.has_bias else None
        out_dt = np.float32 if ep.output_elem_bytes == 4 else (np.float16 if ep.output_elem_bytes == 2 else np.int8)
        c_d = arena.alloc_tensor([m, n], out_dt)
        kern.launch(a_d, b_d, c_d, m, n, k, bias=bias_d)
        gpu_ctx.compute_stream().synchronize()
        got = c_d.to_numpy().astype(np.float32)
        exp = base + (bias[None, :] if ep.has_bias else 0.0)
        if ep.has_silu:
            exp = _silu(exp)
        if out_dt is np.float32:
            _assert_close(got, exp, rtol=1e-4, atol=1e-4, max_abs=1e-4, label=f"q4_{ep}")
        elif out_dt is np.float16:
            _assert_close(got, exp, rtol=3e-3, atol=2e-2, max_abs=2e-2, label=f"q4_{ep}")
        else:
            assert np.max(np.abs(got - np.clip(np.round(exp), -128.0, 127.0))) <= 1.0, ep


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("gqa", [False, True])
def test_flash_attention_fwd_bwd_parity(gpu_ctx: DeviceContext, head_dim: int, gqa: bool) -> None:
    arch = TargetArch.Sm61 if gpu_ctx.default_arch() == "sm_61" else TargetArch.Sm52
    b, hq, hkv, n = 2, 4, (2 if gqa else 4), 64
    layout = FlashAttnLayout.Bnhd
    cfg = FlashAttnConfig(head_dim=head_dim, causal=True, apply_rope=True, layout=layout, arch=arch)
    fwd = FlashAttnFwdKernel.compile(gpu_ctx, cfg)
    bwd = FlashAttnBwdKernel.compile(gpu_ctx, cfg)
    _assert_zero_spills(fwd.jit_stats, f"flash_fwd_d{head_dim}")
    _assert_zero_spills(bwd.jit_stats, f"flash_bwd_d{head_dim}")

    q = _det_f32((b, n, hq, head_dim), 1, 0.5)
    k = _det_f32((b, n, hkv, head_dim), 2, 0.5)
    v = _det_f32((b, n, hkv, head_dim), 3, 0.5)
    do = _det_f32((b, n, hq, head_dim), 4, 0.5)

    o_ref, lse_ref = flash_attn_fwd_cpu_ref(q, k, v, b, hq, hkv, n, head_dim, causal=True, apply_rope=True, layout=layout)
    dq_ref, dk_ref, dv_ref = flash_attn_bwd_cpu_ref(
        q, k, v, o_ref, do, lse_ref, b, hq, hkv, n, head_dim, causal=True, apply_rope=True, layout=layout
    )

    arena = VramArena(gpu_ctx, 32 * 1024 * 1024)
    q_d = arena.alloc_from_numpy(q)
    k_d = arena.alloc_from_numpy(k)
    v_d = arena.alloc_from_numpy(v)
    o_d = arena.alloc_tensor([b, n, hq, head_dim], np.float32)
    do_d = arena.alloc_from_numpy(do)
    lse_d = arena.alloc_bytes(flash_attn_lse_bytes(b, hq, n)).reshape([b, hq, n], np.float32)
    dvec_d = arena.alloc_bytes(flash_attn_workspace_bytes(b, hq, n)).reshape([b, hq, n], np.float32)
    dq_d = arena.alloc_tensor([b, n, hq, head_dim], np.float32)
    dk_d = arena.alloc_tensor([b, n, hkv, head_dim], np.float32)
    dv_d = arena.alloc_tensor([b, n, hkv, head_dim], np.float32)

    fwd.launch(q_d, k_d, v_d, o_d, lse_d, b, hq, hkv, n)
    bwd.launch(q_d, k_d, v_d, o_d, do_d, lse_d, dvec_d, dq_d, dk_d, dv_d, b, hq, hkv, n)
    gpu_ctx.compute_stream().synchronize()

    _assert_close(o_d.to_numpy(), o_ref, rtol=2e-3, atol=2e-4, max_abs=2e-4, label=f"fa_o_d{head_dim}_gqa{gqa}")
    _assert_close(lse_d.to_numpy(), lse_ref, rtol=2e-3, atol=2e-4, max_abs=2e-4, label=f"fa_lse_d{head_dim}_gqa{gqa}")
    _assert_close(dq_d.to_numpy(), dq_ref, rtol=5e-3, atol=5e-4, max_abs=5e-4, label=f"fa_dq_d{head_dim}_gqa{gqa}")
    _assert_close(dk_d.to_numpy(), dk_ref, rtol=5e-3, atol=5e-4, max_abs=5e-4, label=f"fa_dk_d{head_dim}_gqa{gqa}")
    _assert_close(dv_d.to_numpy(), dv_ref, rtol=5e-3, atol=5e-4, max_abs=5e-4, label=f"fa_dv_d{head_dim}_gqa{gqa}")


def test_adamw_f32_and_q4_stochastic(gpu_ctx: DeviceContext) -> None:
    arch = TargetArch.Sm61 if gpu_ctx.default_arch() == "sm_61" else TargetArch.Sm52
    n = 1024
    params = AdamWParams(lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, step=1, rng_seed=123)
    w = _det_f32((n,), 1, 0.5)
    g = _det_f32((n,), 2, 0.2)
    m = np.zeros((n,), dtype=np.float32)
    v = np.zeros((n,), dtype=np.float32)

    w_ref, m_ref, v_ref = adamw_f32_cpu_ref(w, g, m, v, params)
    k_f32 = AdamWF32Kernel.compile(gpu_ctx, arch)
    _assert_zero_spills(k_f32.jit_stats, "adamw_f32")

    arena = VramArena(gpu_ctx, 4 * 1024 * 1024)
    w_d = arena.alloc_from_numpy(w)
    g_d = arena.alloc_from_numpy(g)
    m_d = arena.alloc_from_numpy(m)
    v_d = arena.alloc_from_numpy(v)
    k_f32.launch(w_d, g_d, m_d, v_d, n, params)
    gpu_ctx.compute_stream().synchronize()
    assert compare_f32(w_d.to_numpy(), w_ref).within_tol(1e-5, 1e-5)
    assert compare_f32(m_d.to_numpy(), m_ref).within_tol(1e-6, 1e-6)
    assert compare_f32(v_d.to_numpy(), v_ref).within_tol(1e-6, 1e-6)

    # Q4 stochastic AdamW: verify unbiased expectation over 64 independent seeds.
    k_q4 = AdamWQ4StochasticKernel.compile(gpu_ctx, AdamWQ4Config(group_size=32, arch=arch))
    _assert_zero_spills(k_q4.jit_stats, "adamw_q4")
    w_q4 = quantize_q4_bytes(w, 32)
    exp_w, _exp_scales, m_qref, v_qref = adamw_q4_expected_fp32_cpu_ref(w_q4, g, m, v, n, 32, params)

    acc = np.zeros((n,), dtype=np.float64)
    trials = 64
    for t in range(trials):
        arena.reset()
        wq_d = arena.alloc_bytes(len(w_q4))
        wq_d.copy_from_bytes(w_q4)
        g_d = arena.alloc_from_numpy(g)
        m_d = arena.alloc_from_numpy(m)
        v_d = arena.alloc_from_numpy(v)
        p_t = AdamWParams(lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, step=1, rng_seed=t + 1)
        k_q4.launch(wq_d, g_d, m_d, v_d, n, p_t)
        gpu_ctx.compute_stream().synchronize()
        if t == 0:
            assert compare_f32(m_d.to_numpy(), m_qref).within_tol(1e-6, 1e-6)
            assert compare_f32(v_d.to_numpy(), v_qref).within_tol(1e-6, 1e-6)
        acc += dequantize_q4_bytes(wq_d.to_bytes(), n, 32)
    mean_w = (acc / trials).astype(np.float32)
    assert np.mean(np.abs(mean_w - exp_w)) < 0.03


def test_cross_arena_provenance_rejected(gpu_ctx: DeviceContext) -> None:
    arch = TargetArch.Sm61 if gpu_ctx.default_arch() == "sm_61" else TargetArch.Sm52
    arena_a = VramArena(gpu_ctx, 1024 * 1024)
    arena_b = VramArena(gpu_ctx, 1024 * 1024)
    kern = GemmF32Kernel.compile(gpu_ctx, GemmF32Config.baseline(False, False, EpilogueKind.NONE, arch))

    a_d = arena_a.alloc_from_numpy(_det_f32((16, 16), 1))
    b_d = arena_b.alloc_from_numpy(_det_f32((16, 16), 2))
    c_d = arena_a.alloc_tensor([16, 16], np.float32)
    with pytest.raises(XlaRuntimeError):
        kern.launch(a_d, b_d, c_d, 16, 16, 16)
