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

### 1b. High-Capacity Optimizers, Presets, Q4 Tied Embeddings & Memory Planning

```python
import numpy as np
import xla1080

ctx = xla1080.DeviceContext(0)

# Build a preset ("100m", "1b", "2.5b", "4b", "7b", "10b") with string shorthands
cfg = xla1080.llama_config(
    "100m",
    batch_size=4,
    seq_len=512,
    optimizer="adamw_8bit_offload",  # or "adamw_8bit" / "adamw_4bit" / "adafactor" / "adamw_4bit_offload"
    remat="full",                    # or "none" / "cheap" / "auto" (with vram_budget="6.5 GiB") / "every_k:2"
    q4_embeddings=True,
    tie_embeddings=True,
    max_host_ram="auto",             # automatically reserves 1.5 GiB DDR4 headroom
    ctx=ctx,
)

# Dry-run pure-CPU memory estimate + live VRAM/RAM headroom check before allocation
plan = xla1080.plan_memory(cfg)
print(plan.summary())
plan.check_fits(ctx, vram_headroom="400 MiB", ram_headroom="1.5 GiB")

with xla1080.TransformerTrainer(ctx, cfg) as trainer:
    tokens = np.zeros((4, 512), dtype=np.uint32)
    targets = np.ones((4, 512), dtype=np.uint32)
    prof = trainer.train_step_profiled(tokens, targets, lr=1e-3)
    print(prof.summary())
    # Checkpoint v2 saves canonical quantized states and supports VRAM <-> CPU-offload cross-placement resume
    trainer.save_checkpoint("ckpt_v2_8bit.xla1080", last_loss=prof.loss)
```

Or in one line with `train_llama(...)`:

```python
with xla1080.train_llama("2.5b", batch_size=1, seq_len=512, optimizer="adamw_8bit", check_fits=True) as trainer:
    loss = trainer.train_step(tokens, targets, lr=1e-3)
```

### 2. Symbolic Graphs & Composable Modules (`xla1080.nn` + `PlannedTrainingStep`)

```python
import numpy as np
import xla1080
from xla1080 import DeviceContext, load_state_dict, nn
from xla1080.graph import GraphContext

ctx = DeviceContext(0)
lora = nn.LoRALinear(32, 32, rank=4, alpha=8.0, group_size=32, name="lora")

# Or compose freely inside `with GraphContext() as gc:` using PyTorch-style `mod(x)` and slicing:
#   y = lora(x[:, :32]).relu() ** 2

step = lora.compile_training(
    ctx,
    [8, 32],
    mode="qlora",           # or "ste"
    decouple="zero_bubble", # or "standalone"
    vram_budget="64 MiB",
    num_activation_slots=2,
    include_adamw_states=True,
)
# Auto-quantizes float32 arrays to Q4Block when uploading into Q4 parameters
load_state_dict(step, {
    "lora.weight": np.ones((32, 32), dtype=np.float32) * 0.1,
    "lora.lora_a": np.zeros((4, 32), dtype=np.float32),
    "lora.lora_b": np.zeros((32, 4), dtype=np.float32),
})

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

### 3. Standalone PTX Kernels, `VramArena`, `gpu_timer`, & Zero-Copy `PinnedBuffer`

```python
import numpy as np
from xla1080 import (
    DeviceContext,
    EpilogueKind,
    GemmQ4Config,
    GemmQ4Kernel,
    PinnedBuffer,
    VramArena,
    gpu_timer,
    quantize_q4_bytes,
)

ctx = DeviceContext(0)
arena = VramArena(ctx, 16 * 1024 * 1024)

# Zero-copy writable NumPy view over CUDA page-locked host memory
pinned = PinnedBuffer(ctx, 64 * 4)
host_view = pinned.as_numpy(np.float32, shape=(64,))
host_view[:] = np.linspace(-1.0, 1.0, 64, dtype=np.float32)

# Quantized Q4 GEMV decode (M=1)
m, n, k = 1, 256, 64
kern = GemmQ4Kernel.compile(ctx, GemmQ4Config.baseline(32, True, EpilogueKind.NONE, ctx.target_arch))
a_d = arena.alloc_tensor([m, k], np.float32)
a_d.copy_from_pinned_async(pinned).wait()

b_q4 = quantize_q4_bytes(np.random.randn(n, k).astype(np.float32), 32)
b_d = arena.from_numpy(np.frombuffer(b_q4, dtype=np.uint8))
c_d = arena.alloc_tensor([m, n], np.float32)

with gpu_timer(ctx) as t:
    kern.launch(a_d, b_d, c_d, m, n, k)
print(f"GEMV time: {t.elapsed_ms:.4f} ms")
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
- `python/xla1080/` — thin Pythonic layer (`graph.py`, `nn.py`, `transformer.py`, `timer.py`, `interop.py`, `_parsing.py`, curated submodules `optim.py` / `kernels.py` / `io.py` / `ref.py`, `__init__.py`, `_core.pyi`, `py.typed`)
- `tests/` — Phase 1–7 pytest suite (runtime/DMA/DLPack, IR/autograd/remat, standalone kernels, 4-bit Transformer & GGUF/Safetensors/checkpoints, GIL release & `.pyi` stub coverage, high-capacity optimizers & free-threading safety, and `test_phase7_ergonomics.py` covering presets, string shorthands, DSL sugar, `load_state_dict`, `gpu_timer`, and curated submodules)
- `benchmarks/` — `bench_python_overhead.py`
