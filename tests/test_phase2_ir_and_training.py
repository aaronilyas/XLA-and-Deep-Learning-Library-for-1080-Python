from pathlib import Path

import numpy as np
import pytest

from xla1080 import (
    AutogradConfig,
    CompiledGraph,
    CpuEvaluator,
    DType,
    DecoupleStrategy,
    DeviceContext,
    PlannedTrainingStep,
    RematConfig,
    TensorData,
    TrainingPlanConfig,
    VramArena,
    compare_f32,
    dequantize_q4_bytes,
    differentiate,
    f16_to_f32,
    f32_to_f16,
    nn,
    q4_layout,
    quantize_q4_bytes,
    rematerialize_to_budget,
)
from xla1080.graph import GraphContext


def _det_f32(shape: tuple[int, ...], seed: int, scale: float = 0.5) -> np.ndarray:
    n = int(np.prod(shape))
    idx = np.arange(n, dtype=np.int64)
    vals = (((idx * 37 + seed * 101) % 1009).astype(np.float32) / 504.0 - 1.0) * scale
    return vals.reshape(shape)


def test_cpu_only_ir_q4_f16_and_remat() -> None:
    layout = q4_layout(33, 32)
    assert layout.nibble_bytes == 17
    assert layout.scales_offset == 32
    assert layout.num_blocks == 2
    assert layout.total_bytes == 40

    assert f16_to_f32(f32_to_f16(1.5)) == 1.5
    vals = _det_f32((64,), 7, 2.0)
    qbytes = quantize_q4_bytes(vals, 32)
    deq = dequantize_q4_bytes(qbytes, 64, 32)
    assert np.max(np.abs(deq - vals)) < 0.25

    gc = GraphContext()
    x = gc.input("x", [16, 32], DType.F32)
    h = nn.RMSNorm(32, name="norm")(gc, x)
    h = nn.MLP(32, 64, 32, name="mlp")(gc, h)
    loss = h.sum([0, 1])
    g = gc.build([loss])
    ag = differentiate(g, AutogradConfig.qlora(loss.node_id))
    assert len(ag.weight_grads) >= 3

    # Test rematerialization to a tighter budget.
    from xla1080 import estimate_training_vram

    init = estimate_training_vram(g, ag, num_activation_slots=8)
    target = init.total_peak_bytes - 4 * 4096
    res = rematerialize_to_budget(g, ag, RematConfig(target, num_activation_slots=8))
    assert res.final_vram.total_peak_bytes <= target
    assert len(res.decisions) > 0

    # Length mismatch in compare_f32 must raise ValueError cleanly (never panic).
    with pytest.raises(ValueError):
        compare_f32(np.zeros(4, dtype=np.float32), np.zeros(5, dtype=np.float32))


def test_compiled_graph_matches_cpu_eval(gpu_ctx: DeviceContext) -> None:
    gc = GraphContext()
    x = gc.input("x", [8, 32], DType.F32)
    norm = nn.RMSNorm(32, name="norm")
    swiglu = nn.SwiGLU(32, 64, use_q4=False, name="ffn")
    y = swiglu(gc, norm(gc, x))
    g = gc.build([y])

    x_np = _det_f32((8, 32), 1)
    gamma_np = np.ones((32,), dtype=np.float32) + 0.1 * _det_f32((32,), 2)
    wg_np = _det_f32((64, 32), 3)
    wu_np = _det_f32((64, 32), 4)
    wd_np = _det_f32((32, 64), 5)

    cpu_feeds = {
        "x": x_np,
        "norm.weight": gamma_np,
        "ffn.gate.weight": wg_np,
        "ffn.up.weight": wu_np,
        "ffn.down.weight": wd_np,
    }
    expected = CpuEvaluator.eval_by_name(g, cpu_feeds)[0].to_f32_numpy()

    cg = CompiledGraph.compile(gpu_ctx, g)
    assert cg.num_kernels >= 1
    mem_plan = cg.plan_memory()
    mem_plan.verify()

    arena = VramArena(gpu_ctx, 16 * 1024 * 1024)
    gpu_feeds = {name: arena.alloc_from_numpy(arr) for name, arr in cpu_feeds.items()}
    scratch = arena.alloc_bytes(max(mem_plan.transient_bytes, 256))
    mark = arena.used

    for _ in range(3):
        outs = cg.execute_planned(scratch, mem_plan, gpu_feeds)
        out_buf = outs[g.outputs()[0]]
        assert arena.used == mark  # Zero bump growth!
    actual = out_buf.to_numpy()
    stats = compare_f32(actual.ravel(), expected.ravel())
    assert stats.within_tol(1e-4, 1e-4), stats


def test_planned_training_qlora_matches_cpu_ref(gpu_ctx: DeviceContext, tmp_path: Path) -> None:
    gc = GraphContext()
    x = gc.input("x", [8, 32], DType.F32)
    lora = nn.LoRALinear(32, 32, rank=4, alpha=8.0, group_size=32, name="lora")
    y = lora(gc, x)
    loss = y.sum([0, 1])
    g = gc.build([loss])

    ag_cfg = AutogradConfig.qlora(loss.node_id).with_decouple(DecoupleStrategy.ZeroBubbleBridged)
    plan_cfg = TrainingPlanConfig(
        autograd=ag_cfg,
        vram_budget_bytes=64 * 1024 * 1024,
        arch=gpu_ctx.default_arch(),
        num_activation_slots=2,
        include_adamw_states=True,
    )
    step = PlannedTrainingStep.compile(gpu_ctx, g, plan_cfg)
    assert step.stats.total_vram_bytes <= 64 * 1024 * 1024

    x_np = _det_f32((8, 32), 11, 0.4)
    w_base_f32 = _det_f32((32, 32), 12, 0.4)
    w_base_q4 = quantize_q4_bytes(w_base_f32, 32)
    lora_a = _det_f32((4, 32), 13, 0.3)
    lora_b = _det_f32((32, 4), 14, 0.3)

    step.upload_parameter("lora.weight", w_base_q4)
    step.upload_parameter("lora.lora_a", lora_a)
    step.upload_parameter("lora.lora_b", lora_b)

    # Save & reload parameter roundtrip.
    pfile = tmp_path / "qlora_params.xla1080p"
    step.save_parameters(pfile)
    step.upload_parameter("lora.lora_a", np.zeros_like(lora_a))
    step.load_parameters(pfile)
    assert np.allclose(step.download_parameter("lora.lora_a"), lora_a)

    # Run GPU forward + dX + dW twice to confirm repeatability and zero allocation.
    # Note: stage outputs live in Region 3 (transient scratchpad) which is reused by the
    # subsequent stage, so read each stage's outputs before launching the next stage.
    x_buf = step.upload_input_to_slot(0, "x", x_np)
    for _ in range(2):
        step.zero_weight_grads()
        fwd_out = step.run_forward(0, {"x": x_buf})
        gpu_loss = fwd_out[0].to_numpy()
        dx_out = step.run_backward_input(0)
        gpu_dxs = [b.to_numpy() for b in dx_out]
        dw_out = step.run_backward_weight(0)
        gpu_dws = [b.to_numpy() for b in dw_out]
    gpu_ctx.compute_stream().synchronize()

    # CPU reference via autograd graphs.
    ag = step.autograd
    cpu_feeds = {
        "x": TensorData.from_numpy(x_np),
        "lora.weight": TensorData.quantize_q4([32, 32], w_base_f32, 32),
        "lora.lora_a": TensorData.from_numpy(lora_a),
        "lora.lora_b": TensorData.from_numpy(lora_b),
    }
    fwd_saved = ag.forward_with_saved_outputs(g)
    fwd_vals = CpuEvaluator.eval_by_name(fwd_saved, cpu_feeds)
    cpu_loss = fwd_vals[0].to_f32_numpy()
    assert compare_f32(gpu_loss.ravel(), cpu_loss.ravel()).within_tol(1e-4, 1e-4)

    for idx, sspec in enumerate(ag.saved_tensors):
        cpu_feeds[sspec.backward_name] = fwd_vals[len(g.outputs()) + idx]
    dx_vals = CpuEvaluator.eval_by_name(ag.backward_input, cpu_feeds)
    for idx, ig in enumerate(ag.input_grads):
        gpu_dx = gpu_dxs[idx]
        cpu_dx = dx_vals[ig.output_idx].to_f32_numpy()
        assert compare_f32(gpu_dx.ravel(), cpu_dx.ravel()).within_tol(1e-4, 1e-4)
    for bspec in ag.bridge_grads:
        cpu_feeds[bspec.bridge_name] = dx_vals[bspec.dx_output_idx]
    dw_vals = CpuEvaluator.eval_by_name(ag.backward_weight, cpu_feeds)
    for idx, wg in enumerate(ag.weight_grads):
        gpu_dw = gpu_dws[idx]
        cpu_dw = dw_vals[wg.output_idx].to_f32_numpy()
        assert compare_f32(gpu_dw.ravel(), cpu_dw.ravel()).within_tol(1e-4, 1e-4)


def test_planned_training_q4_ste_matches_cpu_ref(gpu_ctx: DeviceContext) -> None:
    gc = GraphContext()
    x = gc.input("x", [8, 32], DType.F32)
    qlinear = nn.Q4Linear(32, 32, group_size=32, trainable=True, name="q4")
    loss = qlinear(gc, x).sum([0, 1])
    g = gc.build([loss])

    ag_cfg = AutogradConfig.pretrain_q4_ste(loss.node_id)
    plan_cfg = TrainingPlanConfig(
        autograd=ag_cfg,
        vram_budget_bytes=64 * 1024 * 1024,
        arch=gpu_ctx.default_arch(),
    )
    step = PlannedTrainingStep.compile(gpu_ctx, g, plan_cfg)
    assert any(wg.target_name == "q4.weight" for wg in step.autograd.weight_grads)

    x_np = _det_f32((8, 32), 21, 0.5)
    w_f32 = _det_f32((32, 32), 22, 0.5)
    step.upload_parameter("q4.weight", quantize_q4_bytes(w_f32, 32))
    x_buf = step.upload_input_to_slot(0, "x", x_np)

    step.zero_weight_grads()
    fwd_out = step.run_forward(0, {"x": x_buf})
    gpu_loss = fwd_out[0].to_numpy()
    dx_out = step.run_backward_input(0)
    gpu_dx = dx_out[0].to_numpy()
    dw_out = step.run_backward_weight(0)
    gpu_dw = dw_out[0].to_numpy()
    gpu_ctx.compute_stream().synchronize()

    ag = step.autograd
    cpu_feeds = {
        "x": TensorData.from_numpy(x_np),
        "q4.weight": TensorData.quantize_q4([32, 32], w_f32, 32),
    }
    fwd_saved = ag.forward_with_saved_outputs(g)
    fwd_vals = CpuEvaluator.eval_by_name(fwd_saved, cpu_feeds)
    assert compare_f32(gpu_loss.ravel(), fwd_vals[0].to_f32_numpy().ravel()).within_tol(1e-4, 1e-4)
    for idx, sspec in enumerate(ag.saved_tensors):
        cpu_feeds[sspec.backward_name] = fwd_vals[len(g.outputs()) + idx]
    dx_vals = CpuEvaluator.eval_by_name(ag.backward_input, cpu_feeds)
    assert compare_f32(gpu_dx.ravel(), dx_vals[0].to_f32_numpy().ravel()).within_tol(1e-4, 1e-4)
    for bspec in ag.bridge_grads:
        cpu_feeds[bspec.bridge_name] = dx_vals[bspec.dx_output_idx]
    dw_vals = CpuEvaluator.eval_by_name(ag.backward_weight, cpu_feeds)
    assert compare_f32(gpu_dw.ravel(), dw_vals[0].to_f32_numpy().ravel()).within_tol(1e-4, 1e-4)
