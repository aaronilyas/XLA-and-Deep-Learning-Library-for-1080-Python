"""Test suite verifying GIL release under concurrent Python threads and typing coverage."""

import re
import threading
import time
from pathlib import Path

import numpy as np

import xla1080
from xla1080 import (
    AdamWParams,
    DeviceContext,
    RematPolicy,
    TargetArch,
    Transformer4BitConfig,
    Transformer4BitEngine,
    XlaCheckpointError,
    XlaCodegenError,
    XlaError,
    XlaIrError,
    XlaRuntimeError,
    _core,
)


def test_exception_hierarchy_and_pyi_coverage() -> None:
    assert issubclass(XlaError, Exception)
    for sub in (XlaRuntimeError, XlaIrError, XlaCodegenError, XlaCheckpointError):
        assert issubclass(sub, XlaError)

    pyi_path = Path(xla1080.__file__).parent / "_core.pyi"
    assert pyi_path.exists()
    text = pyi_path.read_text()
    declared = set(re.findall(r"^(?:class|def)\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.M))
    declared |= set(re.findall(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:", text, re.M))
    public_core = {name for name in dir(_core) if not name.startswith("_")}
    missing = sorted(public_core - declared)
    assert not missing, f"Missing from _core.pyi: {missing}"


def test_gil_released_during_train_step(gpu_ctx: DeviceContext) -> None:
    arch = TargetArch.Sm61 if gpu_ctx.default_arch() == "sm_61" else TargetArch.Sm52
    cfg = Transformer4BitConfig.preset_100m_with_policy(
        4, 512, RematPolicy.full(), arch
    ).with_streaming_optimizer(True)
    eng = Transformer4BitEngine(gpu_ctx, cfg)
    tokens = np.tile(np.arange(512, dtype=np.uint32) % 1000, (4, 1))
    targets = (tokens + 1) % 1000

    # Warmup JIT & GPU clocks.
    eng.train_step(tokens, targets, AdamWParams(lr=1e-3, step=1, rng_seed=1))

    stop = threading.Event()
    counter = [0]

    def worker() -> None:
        x = 0
        while not stop.is_set():
            x = (x + 1) & 0xFFFF
            counter[0] += 1

    t = threading.Thread(target=worker)
    t.start()
    try:
        t0 = time.perf_counter()
        before = counter[0]
        for s in range(2, 5):
            loss = eng.train_step(tokens, targets, AdamWParams(lr=1e-3, step=s, rng_seed=s))
            assert np.isfinite(loss)
        after = counter[0]
        elapsed = time.perf_counter() - t0
    finally:
        stop.set()
        t.join(timeout=5.0)

    assert elapsed >= 0.05
    delta = after - before
    assert delta > 10_000, f"Expected substantial Python progress during GIL-released train_step, got {delta}"
