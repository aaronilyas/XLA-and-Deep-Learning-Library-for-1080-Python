# xla1080

High-performance Python bindings for [`XLA-and-Deep-Learning-Library-for-1080`](https://github.com/aaronilyas/XLA-and-Deep-Learning-Library-for-1080), statically linking `xla-runtime`, `xla-ir`, `xla-cpu-ref`, and `xla-codegen` directly in-process via **PyO3 + Maturin**.

- **Zero CUDA Toolkit Required:** `xla-runtime` dynamically loads only `libcuda.so.1` via `cudarc`. Building and running the wheel does **not** require `nvcc`, CUDA Toolkit, cuBLAS, cuDNN, or NVRTC.
- **Native Throughput & VRAM Parity:** Release extension built with `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, releasing the Python GIL (`py.detach(...)`) across GPU execution, stream sync, PTX JIT compilation, and checkpoint/GGUF/Safetensors I/O.
- **Zero-Allocation Arena Semantics:** Preserves `ThreeRegionArena` / `VramArena` bump-arena guarantees (zero `cudaMalloc`/`cudaFree` during training or inference).
- **Zero-Copy Interop:** Borrows contiguous NumPy/Python buffers directly (no intermediate `Vec` copies), exposes CPython's Buffer Protocol on `PinnedBuffer` / `PooledPinnedBuffer`, and exposes `__cuda_array_interface__` v3 and DLPack (`__dlpack__`, `__dlpack_device__`) with `Arc` keep-alive capsules on `DeviceBuffer`.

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

Measured sequentially on the same GPU (`warmup=2`, `iters=5`, 134.1M-parameter 4-bit Llama `preset_100m`, 12L, D=768, H_ffn=2048, 12Hx64D, V=32000, Q4 g32, `streaming_optimizer=True`).

| Config | Engine | Step (ms) | Wall (ms) | Throughput (tok/s) | Delta vs Rust | Achieved TF | VRAM (MiB / exact B) | Regs / Spills / Stack |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `134M_B16_N512_auto` (6.8 GiB budget) | Native Rust (`xla-bench`) | 896.39 | — | 9138.9 | — | 6.31 TF | 5511.09 MiB | ≤128 / 0 / 0 |
| `134M_B16_N512_auto` (6.8 GiB budget) | Python (`xla1080._core`) | 899.28 | 899.29 | 9109.6 | **-0.32%** | 6.29 TF | 5511.09 MiB (`5778793728 B`) | ≤128 / 0 / 0 |
| `134M_B16_N512_none` (chunk=2048) | Python (`xla1080._core`) | 902.20 | 902.21 | 9080.0 | — | 6.27 TF | 5261.09 MiB (`5516649728 B`) | ≤128 / 0 / 0 |
| `134M_B4_N1024_ckpt` (`RematPolicy.full()`) | Native Rust (`xla-bench`) | 586.66 | — | 6981.9 | — | 5.05 TF | 1733.79 MiB | ≤128 / 0 / 0 |
| `134M_B4_N1024_ckpt` (`RematPolicy.full()`) | Python (`xla1080._core`) | 586.99 | 587.00 | 6977.9 | **-0.06%** | 5.05 TF | 1733.79 MiB (`1818010880 B`) | ≤128 / 0 / 0 |

### FFI Microbenchmarks

| Call | Latency |
|---|---:|
| `arena.used` | `0.060 µs/call` |
| `ctx.props.sm_count` | `0.134 µs/call` |
| `TimingEvent.record` | `1.002 µs/call` |

Wall time vs GPU event time delta on `train_step` is **~10 µs** on a 587–899 ms step (`< 0.002%` host overhead).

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
- `tests/` — Phase 1–5 pytest suite (runtime/DMA/DLPack, IR/autograd/remat, standalone kernels, 4-bit Transformer & GGUF/Safetensors/checkpoints, GIL release & `.pyi` stub coverage)
- `benchmarks/` — `bench_python_overhead.py`
