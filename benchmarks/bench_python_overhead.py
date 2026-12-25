"""FFI microbenchmarks and 134.1M 4-bit Transformer throughput/VRAM benchmark."""

from __future__ import annotations

import gc
import time

import numpy as np

from xla1080 import (
    AdamWParams,
    DeviceContext,
    RematPolicy,
    TargetArch,
    TimingEvent,
    Transformer4BitConfig,
    Transformer4BitEngine,
    VramArena,
)


def make_batch(batch: int, seq_len: int, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    t = batch * seq_len
    tokens = ((np.arange(t, dtype=np.uint64) * 2654435761) % vocab_size).astype(np.uint32)
    targets = ((tokens.astype(np.uint64) + 1) % vocab_size).astype(np.uint32)
    return tokens.reshape(batch, seq_len), targets.reshape(batch, seq_len)


def bench_ffi(ctx: DeviceContext) -> None:
    n = 10_000
    t0 = time.perf_counter()
    for _ in range(n):
        _ = ctx.props.sm_count
    props_us = (time.perf_counter() - t0) * 1e6 / n

    arena = VramArena(ctx, 16 * 1024)
    t0 = time.perf_counter()
    for _ in range(n):
        _ = arena.used
    used_us = (time.perf_counter() - t0) * 1e6 / n

    ev = ctx.create_timing_event()
    st = ctx.compute_stream()
    t0 = time.perf_counter()
    for _ in range(1000):
        ev.record(st)
    st.synchronize()
    ev_us = (time.perf_counter() - t0) * 1e6 / 1000

    print("=== FFI Microbenchmarks ===")
    print(f"  ctx.props.sm_count : {props_us:.3f} us/call")
    print(f"  arena.used         : {used_us:.3f} us/call")
    print(f"  TimingEvent.record : {ev_us:.3f} us/call")


def bench_134m(ctx: DeviceContext) -> None:
    arch = TargetArch.Sm61 if ctx.default_arch() == "sm_61" else TargetArch.Sm52
    st = ctx.compute_stream()
    start_ev = TimingEvent(ctx)
    end_ev = TimingEvent(ctx)

    configs = [
        ("134M_B16_N512_auto", 16, 512, RematPolicy.auto_budget((68 * 1024**3) // 10)),
        ("134M_B16_N512_none", 16, 512, RematPolicy.none()),
        ("134M_B4_N1024_ckpt", 4, 1024, RematPolicy.full()),
    ]
    print("\n=== 134.1M 4-Bit Llama (Python xla1080._core) ===")
    for name, batch, seq_len, policy in configs:
        cfg = Transformer4BitConfig.preset_100m_with_policy(
            batch, seq_len, policy, arch
        ).with_streaming_optimizer(True)
        eng = Transformer4BitEngine(ctx, cfg)
        vram = eng.vram_stats()
        max_regs = 0
        total_spills = 0
        max_stack = 0
        for ks in eng.jit_kernel_stats():
            js = ks.jit_stats
            max_regs = max(max_regs, js.registers or 0)
            total_spills += (js.spill_stores_bytes or 0) + (js.spill_loads_bytes or 0)
            max_stack = max(max_stack, js.stack_frame_bytes or 0)

        tokens, targets = make_batch(batch, seq_len, cfg.vocab_size)
        for s in range(1, 3):
            eng.train_step(tokens, targets, AdamWParams(lr=1e-3, step=s, rng_seed=s * 0x9E3779B9 & 0xFFFFFFFF))
        st.synchronize()

        gpu_samples = []
        wall_samples = []
        for s in range(3, 8):
            opt = AdamWParams(lr=1e-3, step=s, rng_seed=(s * 0x9E3779B9) & 0xFFFFFFFF)
            t0 = time.perf_counter()
            start_ev.record(st)
            loss = eng.train_step(tokens, targets, opt)
            end_ev.record(st)
            end_ev.synchronize()
            wall_samples.append((time.perf_counter() - t0) * 1e3)
            gpu_samples.append(TimingEvent.elapsed_ms(start_ev, end_ev))
            assert np.isfinite(loss)

        gpu_ms = float(np.median(gpu_samples))
        wall_ms = float(np.median(wall_samples))
        tok_s = (batch * seq_len) / (gpu_ms * 1e-3)
        tflops = cfg.estimated_flops_per_step() / (gpu_ms * 1e9)
        print(
            f"  {name:20s}: {tok_s:8.1f} tok/s | {tflops:5.2f} TF | "
            f"gpu={gpu_ms:6.2f} ms wall={wall_ms:6.2f} ms | "
            f"VRAM={vram.total_vram_bytes / (1024**2):7.2f} MiB ({vram.total_vram_bytes} B) | "
            f"regs<={max_regs} spills={total_spills} stack={max_stack}"
        )
        del eng
        gc.collect()


def main() -> None:
    ctx = DeviceContext(0)
    print(f"Device: {ctx.props.name} ({ctx.props.target_arch}), SMs={ctx.props.sm_count}")
    bench_ffi(ctx)
    bench_134m(ctx)


if __name__ == "__main__":
    main()
