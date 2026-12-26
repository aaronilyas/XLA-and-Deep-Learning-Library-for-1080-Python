# xla1080

High-performance Python bindings for [`XLA-and-Deep-Learning-Library-for-1080`](https://github.com/aaronilyas/XLA-and-Deep-Learning-Library-for-1080), statically linking `xla-runtime`, `xla-ir`, `xla-cpu-ref`, and `xla-codegen` directly in-process via **PyO3 + Maturin**.

- **Zero CUDA Toolkit Required:** `xla-runtime` dynamically loads only `libcuda.so.1` via `cudarc`. Building and running the wheel does **not** require `nvcc`, CUDA Toolkit, cuBLAS, cuDNN, or NVRTC.
- **High-Capacity 4-Bit Training (`2.5B–10.1B` live on 8 GiB GTX 1080):** Full Python exposure of `OptimizerKind` (`AdamWFp32`, `AdamW8Bit`, `AdamW4Bit`, `Adafactor`, `AdamW8BitCpuOffload`, `AdamW4BitCpuOffload`), `q4_embeddings`, `tie_embeddings`, `q4_group_size=128`, `plan_transformer_memory`, `TransformerMemoryStats`, `max_host_ram_bytes`, Checkpoint v2 (with VRAM ↔ CPU-offload cross-placement resume), standalone quantized/Adafactor/Q4-embedding kernels, CPU reference functions, and live VRAM/host RAM probes (`DeviceContext.mem_info()`, `host_mem_available_bytes()`, `process_vm_hwm_bytes()`).
- **Native Throughput, Free-Threaded Python (`cp315t`) & VRAM Parity:** Release extension built with `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, releasing the GIL (`py.detach(...)`) across GPU execution, stream sync, PTX JIT, and I/O. Audited `Send + Sync` across all `#[pyclass]` types with PyO3 0.30 **`#[pymodule(gil_used = false)]`** free-threaded support (`3.58x` multi-threaded host tokenization/collation throughput on `cp315t` with `0.00 MiB` VRAM overhead and `+12.1 MiB` RSS).
- **Zero-Allocation Arena Semantics:** Preserves `ThreeRegionArena` / `VramArena` bump-arena guarantees (zero `cudaMalloc`/`cudaFree` during training or inference).
- **Zero-Copy Interop & 100% Typing:** Borrows contiguous NumPy/Python buffers directly (no intermediate `Vec` copies), exposes CPython's Buffer Protocol on `PinnedBuffer` / `PooledPinnedBuffer`, exposes `__cuda_array_interface__` v3 and DLPack (`__dlpack__`, `__dlpack_device__`) with `Arc` keep-alive capsules on `DeviceBuffer`, and maintains 100% `python/xla1080/_core.pyi` stub coverage (`py.typed`).

---

## Installation

### From source (editable development install)

```bash
pip install maturin numpy pytest
maturin develop --release
```

### Build a release wheel

```bash
maturin build --release
pip install target/wheels/xla1080-*.whl
```

### Local upstream Rust checkout override (optional)

`Cargo.toml` pulls `xla-runtime`, `xla-ir`, `xla-cpu-ref`, and `xla-codegen` from GitHub (`branch = "main"`). For local development against a sibling checkout, copy `.cargo/config.toml.example` to `.cargo/config.toml` (gitignored):

```bash
cp .cargo/config.toml.example .cargo/config.toml
```

---

## Benchmarks (NVIDIA GeForce GTX 1080, `sm_61`, 20 SMs, 8 GiB VRAM)

Measured sequentially on the same GPU (`warmup=2`, `iters=5`, 134.1M-parameter 4-bit Llama `preset_100m`, 12L, D=768, H_ffn=2048, 12Hx64D, V=32000, Q4 g32, `streaming_optimizer=True`). Eliminating Region 3's duplicate `dw_lm_chunk` saves **`93.75 MiB`** on chunked 134M runs (and `500 MiB` at `D=4096, V=32k`).

| Config | Engine | Step (ms) | Wall (ms) | Throughput (tok/s) | Delta vs Rust | Achieved TF | VRAM (MiB / exact B) | Regs / Spills / Stack |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `134M_B16_N512_auto` (6.8 GiB budget) | Native Rust (`xla-bench`) | 899.33 | — | 9109.0 | — | 6.29 TF | 5417.34 MiB | ≤128 / 0 / 0 |
| `134M_B16_N512_auto` (6.8 GiB budget) | Python (`xla1080._core`) | 899.75 | 899.77 | 9104.8 | **-0.05%** | 6.28 TF | 5417.34 MiB (`5680489728 B`) | ≤128 / 0 / 0 |
| `134M_B16_N512_none` (chunk=2048) | Python (`xla1080._core`) | 905.68 | 905.69 | 9045.1 | — | 6.24 TF | 5167.34 MiB (`5418345728 B`) | ≤128 / 0 / 0 |
| `134M_B4_N1024_ckpt` (`RematPolicy.full()`) | Native Rust (`xla-bench`) | 588.69 | — | 6957.9 | — | 5.03 TF | 1640.04 MiB | ≤128 / 0 / 0 |
| `134M_B4_N1024_ckpt` (`RematPolicy.full()`) | Python (`xla1080._core`) | 591.71 | 591.72 | 6922.3 | **-0.51%** | 5.01 TF | 1640.04 MiB (`1719706880 B`) | ≤128 / 0 / 0 |

### FFI Microbenchmarks

| Call | Latency |
|---|---:|
| `arena.used` | `0.056 µs/call` |
| `ctx.props.sm_count` | `0.126 µs/call` |
| `TimingEvent.record` | `1.007 µs/call` |

Wall time vs GPU event time delta on `train_step` is **~10–20 µs** on a 591–900 ms step (`< 0.003%` host overhead).

### Python Runtime & Free-Threading (`cp314` vs `cp315` vs `cp315t`)

Benchmarked across CPython builds on 134.1M `AdamW8Bit` + `AdamW8BitCpuOffload` with 4-thread pure-Python batch tokenization/collation overlapped with GPU `train_step` (`python-interpreter-experiment/analysis/bench_xla1080_runtimes.py`):

| Runtime | GIL | 4-Thread Host Tokenization | Wall-GPU Δ | CUDA VRAM Δ vs `cp314` | Peak `VmHWM` Δ |
|---|---:|---:|---:|---:|---:|
| `cp314` (baseline) | ON | `62.46 batches/s` (`16.0 ms/b`) | `7.1 µs` | `0.00 MiB` | `+0.0 MiB` (`702.0 MiB`) |
| `cp315-jit` (`PYTHON_JIT=1`) | ON | `73.56 batches/s` (`+17.8%`) | `7.8 µs` | `+0.00 MiB` | `+0.8 MiB` (`702.8 MiB`) |
| **`cp315t` (free-threaded)** | **OFF** | **`223.90 batches/s` (`+258.4%` / `3.58x`)** | `8.3 µs` | **`+0.00 MiB`** | **`+12.1 MiB`** (`714.2 MiB`) |

`cp315t` is recommended for host-bound data-loading/collation pipelines overlapped with GPU training; `cp315-jit` is recommended when GIL-only third-party C extensions are required.

### High-Capacity Optimizer Modes (`Transformer4BitConfig.optimizer_kind`)

| Optimizer | State Footprint | Live Desktop Verified (8 GiB GTX 1080) | Headless Projected (`7.57 GiB` VRAM / `14 GiB` RAM) |
|---|---:|---:|---:|
| `OptimizerKind.AdamWFp32` | `8.00 B/param` VRAM | `~0.75B` | `0.82B` |
| `OptimizerKind.AdamW8Bit` | `~2.03 B/param` VRAM | **`2.49B`** (`6,567 MiB` VRAM) | **`2.77B`** |
| `OptimizerKind.AdamW4Bit` | `~1.06 B/param` VRAM | **`4.02B`** (`6,693 MiB` VRAM) | **`4.43B`** |
| `OptimizerKind.AdamW8BitCpuOffload` | `~2.03 B/param` DDR4 | **`4.56B`** (`3,067 MiB` VRAM / `8.97 GiB` RAM) | **`6.51B`** |
| `OptimizerKind.AdamW4BitCpuOffload` | `~1.06 B/param` DDR4 | **`9.52B`** (`5,663 MiB` VRAM / `9.72 GiB` RAM) | **`12.54B`** |
| `OptimizerKind.Adafactor` | `~0.02 B/param` VRAM | **`10.06B`** (`5,925 MiB` VRAM) | **`12.71B`** |

---

## Quickstarts

### 1. End-to-End 4-Bit Transformer (`TransformerTrainer` / `Transformer4BitEngine`)

```python
import numpy as np
from xla1080 import (
    DeviceContext,
    GgufExportDType,
    GgufTokenizerMeta,
    RematPolicy,
    SafetensorsDType,
    TransformerTrainer,
)

ctx = DeviceContext(0)
batch, seq_len = 4, 1024

with TransformerTrainer.preset_100m(
    ctx,
    batch_size=batch,
    seq_len=seq_len,
    policy=RematPolicy.full(),
    streaming_optimizer=True,
) as trainer:
    tokens = np.zeros((batch, seq_len), dtype=np.uint32)
    targets = np.ones((batch, seq_len), dtype=np.uint32)

    loss = trainer.train_step(tokens, targets, lr=1e-3)
    print(f"loss={loss:.4f}, VRAM={trainer.vram_stats.total_vram_bytes / 1024**2:.2f} MiB")

    # Native bit-exact checkpoint (CRC32-verified)
    trainer.save_checkpoint("step1.xla1080", last_loss=loss)
    trainer.load_checkpoint("step1.xla1080")

    # Export GGUF v3 for Ollama / llama.cpp (supports transplanting real tokenizers via GgufTokenizerMeta.from_gguf)
    tok = GgufTokenizerMeta.synthetic_for_vocab(trainer.config.vocab_size)
    trainer.export_gguf(
        "model-q4_0.gguf",
        weight_dtype=GgufExportDType.Q4_0,
        model_name="xla1080-134m",
        tokenizer=tok,
    )

    # Export HuggingFace Safetensors (with RoPE layout conversion)
    trainer.export_safetensors("model.safetensors", dtype=SafetensorsDType.F16)
```

> **Note:** `tokens` and `targets` must be C-contiguous `np.uint32` arrays (1D or 2D `(B, N)`). Use `xla1080.transformer.as_contiguous_tokens(arr)` if you need an explicit conversion helper.

### 1b. High-Capacity Optimizers, Q4 Tied Embeddings & Memory Planning

```python
import numpy as np
from xla1080 import (
    DeviceContext,
    OptimizerKind,
    RematPolicy,
    TargetArch,
    Transformer4BitConfig,
    TransformerTrainer,
    host_mem_available_bytes,
    plan_transformer_memory,
)

ctx = DeviceContext(0)
arch = TargetArch.Sm61 if ctx.default_arch() == "sm_61" else TargetArch.Sm52
free_vram, _ = ctx.mem_info()
avail_ram = host_mem_available_bytes() or 0

# Plan VRAM + host DDR4 budget on CPU before allocating GPU memory
cfg = (
    Transformer4BitConfig.preset_100m_with_policy(4, 512, RematPolicy.full(), arch)
    .with_streaming_optimizer(True)
    .with_optimizer_kind(OptimizerKind.AdamW8BitCpuOffload)  # or AdamW8Bit / AdamW4Bit / Adafactor / AdamW4BitCpuOffload
    .with_q4_embeddings(True)
    .with_tie_embeddings(True)
    .with_max_host_ram_bytes(max(0, avail_ram - 1536 * 1024 * 1024))
)
est = plan_transformer_memory(cfg)
assert est.vram.total_vram_bytes + 400 * 1024 * 1024 <= free_vram

with TransformerTrainer(ctx, cfg) as trainer:
    mem = trainer.memory_stats
    print(
        f"VRAM={mem.vram.total_vram_bytes / 1024**2:.1f} MiB, "
        f"HostOpt={mem.host_opt_bytes / 1024**2:.1f} MiB, "
        f"HostStage={mem.host_staging_bytes / 1024**2:.1f} MiB"
    )
    tokens = np.zeros((4, 512), dtype=np.uint32)
    targets = np.ones((4, 512), dtype=np.uint32)
    loss = trainer.train_step(tokens, targets, lr=1e-3)
    # Checkpoint v2 saves canonical quantized states and supports VRAM <-> CPU-offload cross-placement resume
    trainer.save_checkpoint("ckpt_v2_8bit.xla1080", last_loss=loss)
```

### 2. Symbolic Graphs & Composable Modules (`xla1080.nn` + `PlannedTrainingStep`)

```python
import numpy as np
from xla1080 import (
    AutogradConfig,
    DType,
    DecoupleStrategy,
    DeviceContext,
    PlannedTrainingStep,
    TrainingPlanConfig,
    nn,
    quantize_q4_bytes,
)
from xla1080.graph import GraphContext

ctx = DeviceContext(0)
gc = GraphContext()
x = gc.input("x", [8, 32], DType.F32)
lora = nn.LoRALinear(32, 32, rank=4, alpha=8.0, group_size=32, name="lora")
loss = lora(gc, x).sum([0, 1])
graph = gc.build([loss])

plan_cfg = TrainingPlanConfig(
    autograd=AutogradConfig.qlora(loss.node_id).with_decouple(DecoupleStrategy.ZeroBubbleBridged),
    vram_budget_bytes=64 * 1024 * 1024,
    arch=ctx.default_arch(),
    num_activation_slots=2,
    include_adamw_states=True,
)
step = PlannedTrainingStep.compile(ctx, graph, plan_cfg)
step.upload_parameter("lora.weight", quantize_q4_bytes(np.ones((32, 32), dtype=np.float32) * 0.1, 32))
step.upload_parameter("lora.lora_a", np.zeros((4, 32), dtype=np.float32))
step.upload_parameter("lora.lora_b", np.zeros((32, 4), dtype=np.float32))

x_buf = step.upload_input_to_slot(0, "x", np.ones((8, 32), dtype=np.float32))
step.zero_weight_grads()
fwd_out = step.run_forward(0, {"x": x_buf})
gpu_loss = float(fwd_out[0].to_numpy())  # Read before next stage reuses Region 3 scratchpad
dx_out = step.run_backward_input(0)
gpu_dx = dx_out[0].to_numpy()
dw_out = step.run_backward_weight(0)
gpu_dws = [b.to_numpy() for b in dw_out]
```

> **Note:** Outputs returned by `run_forward`, `run_backward_input`, and `run_backward_weight` reside in Region 3 (the shared transient scratchpad). Copy or consume a stage's output buffers before launching the next stage.

### 3. Standalone PTX Kernels, `VramArena`, & Zero-Copy `PinnedBuffer`

```python
import numpy as np
from xla1080 import (
    DeviceContext,
    EpilogueKind,
    GemmQ4Config,
    GemmQ4Kernel,
    PinnedBuffer,
    TargetArch,
    VramArena,
    quantize_q4_bytes,
)

ctx = DeviceContext(0)
arch = TargetArch.Sm61 if ctx.default_arch() == "sm_61" else TargetArch.Sm52
arena = VramArena(ctx, 16 * 1024 * 1024)

# Zero-copy writable NumPy view over CUDA page-locked host memory
pinned = PinnedBuffer(ctx, 64 * 4)
host_view = np.asarray(pinned).view(np.float32)
host_view[:] = np.linspace(-1.0, 1.0, 64, dtype=np.float32)

# Quantized Q4 GEMV decode (M=1)
m, n, k = 1, 256, 64
kern = GemmQ4Kernel.compile(ctx, GemmQ4Config.baseline(32, True, EpilogueKind.NONE, arch))
a_d = arena.alloc_tensor([m, k], np.float32)
tx = a_d.copy_from_pinned_async(pinned)
tx.wait()

b_q4 = quantize_q4_bytes(np.random.randn(n, k).astype(np.float32), 32)
b_d = arena.alloc_bytes(len(b_q4))
b_d.copy_from_bytes(b_q4)
c_d = arena.alloc_tensor([m, n], np.float32)

kern.launch(a_d, b_d, c_d, m, n, k)
ctx.compute_stream().synchronize()
out = c_d.to_numpy()
```

### 4. Zero-Copy PyTorch / CuPy Interop (Optional Dependencies)

```python
from xla1080 import DeviceContext, VramArena
from xla1080.interop import from_cupy, from_torch, to_cupy, to_torch

ctx = DeviceContext(0)
arena = VramArena(ctx, 4 * 1024 * 1024)
buf = arena.alloc_tensor([64, 64], "float32")

# Zero-copy DLPack export to PyTorch (holds Arc arena + DeviceContext keep-alive)
# t = to_torch(buf)
# from_torch(t, buf)

# Zero-copy __cuda_array_interface__ v3 export to CuPy
# cp_arr = to_cupy(buf)
# from_cupy(cp_arr, buf)
```

---

## Development & Verification

```bash
# Lint Rust bindings
cargo clippy --all-targets -- -D warnings

# Run tests (auto-skips GPU tests when no CUDA driver is present; pass --require-gpu for strict mode)
pytest -v --require-gpu

# Run FFI + 134.1M end-to-end overhead benchmark
python benchmarks/bench_python_overhead.py
```

### Repository Layout

- `src/` — PyO3 native extension (`xla1080._core`): `runtime.rs`, `buffers.rs`, `ir.rs`, `cpu_ref.rs`, `codegen.rs`, `kernels.rs`, `transformer.rs`, `interop.rs`, `error.rs`, `lib.rs`
- `python/xla1080/` — thin Pythonic layer (`graph.py`, `nn.py`, `transformer.py`, `interop.py`, `__init__.py`, `_core.pyi`, `py.typed`)
- `tests/` — Phase 1–6 pytest suite (`43` tests: runtime/DMA/DLPack, IR/autograd/remat, standalone kernels, 4-bit Transformer & GGUF/Safetensors/checkpoints, GIL release & `.pyi` stub coverage, and `test_phase6_high_capacity.py` covering `OptimizerKind`, quantized/Adafactor/Q4-embedding kernels, Checkpoint v2 cross-placement resume, memory planner, and free-threading safety)
- `benchmarks/` — `bench_python_overhead.py`
