"""Internal setup-time argument parsers (zero hot-path overhead)."""

from __future__ import annotations

import re
from typing import Optional, Tuple, Union

from xla1080._core import (
    DeviceContext,
    OptimizerKind,
    RematPolicy,
    TargetArch,
    host_mem_available_bytes,
)

SizeLike = Union[int, str]
ArchLike = Union[TargetArch, str]
OptimizerLike = Union[OptimizerKind, str]
RematLike = Union[RematPolicy, str, Tuple[str, int]]

_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1000,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1000**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1000**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1000**4,
    "tib": 1024**4,
}


def parse_bytes(value: SizeLike) -> int:
    """Parse an integer byte count or human-readable string like `'6.5 GiB'`, `'400 MiB'`, `'512 MB'`."""
    if isinstance(value, bool):
        raise TypeError("byte size must be int or str, not bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"byte size must be non-negative, got {value}")
        return value
    if not isinstance(value, str):
        raise TypeError(f"expected int or str for byte size, got {type(value).__name__}")
    m = _SIZE_RE.match(value)
    if m is None:
        raise ValueError(f"cannot parse byte size {value!r} (examples: '6.5 GiB', '400 MiB', '256 MB')")
    num = float(m.group(1))
    unit = m.group(2).lower()
    if unit not in _SIZE_UNITS:
        raise ValueError(f"unknown byte unit {m.group(2)!r} in {value!r}")
    return int(round(num * _SIZE_UNITS[unit]))


def parse_arch(
    arch: Optional[ArchLike],
    ctx: Optional[DeviceContext] = None,
) -> TargetArch:
    """Resolve `TargetArch`, `'sm_61'`/`'sm_52'` string, or `None` (from `ctx` or default `Sm61`)."""
    if arch is None:
        if ctx is not None:
            return ctx.target_arch
        return TargetArch.Sm61
    if isinstance(arch, TargetArch):
        return arch
    if isinstance(arch, str):
        s = arch.strip().lower()
        if s in ("sm_61", "sm61", "pascal"):
            return TargetArch.Sm61
        if s in ("sm_52", "sm52", "maxwell"):
            return TargetArch.Sm52
        raise ValueError(f"unsupported TargetArch {arch!r}; expected 'sm_61' or 'sm_52'")
    raise TypeError(f"expected TargetArch, str, or None; got {type(arch).__name__}")


_OPTIMIZER_ALIASES = {
    "fp32": OptimizerKind.AdamWFp32,
    "adamw": OptimizerKind.AdamWFp32,
    "adamw_fp32": OptimizerKind.AdamWFp32,
    "8bit": OptimizerKind.AdamW8Bit,
    "adamw_8bit": OptimizerKind.AdamW8Bit,
    "4bit": OptimizerKind.AdamW4Bit,
    "adamw_4bit": OptimizerKind.AdamW4Bit,
    "adafactor": OptimizerKind.Adafactor,
    "8bit_offload": OptimizerKind.AdamW8BitCpuOffload,
    "adamw_8bit_offload": OptimizerKind.AdamW8BitCpuOffload,
    "adamw_8bit_cpu_offload": OptimizerKind.AdamW8BitCpuOffload,
    "4bit_offload": OptimizerKind.AdamW4BitCpuOffload,
    "adamw_4bit_offload": OptimizerKind.AdamW4BitCpuOffload,
    "adamw_4bit_cpu_offload": OptimizerKind.AdamW4BitCpuOffload,
}


def parse_optimizer(opt: OptimizerLike) -> OptimizerKind:
    """Resolve an `OptimizerKind` or string shorthand like `'adamw_8bit'`, `'adafactor'`, `'adamw_8bit_offload'`."""
    if isinstance(opt, OptimizerKind):
        return opt
    if isinstance(opt, str):
        key = opt.strip().lower().replace("-", "_")
        if key in _OPTIMIZER_ALIASES:
            return _OPTIMIZER_ALIASES[key]
        valid = ", ".join(sorted({"adamw_fp32", "adamw_8bit", "adamw_4bit", "adafactor", "adamw_8bit_offload", "adamw_4bit_offload"}))
        raise ValueError(f"unsupported optimizer {opt!r}; expected one of: {valid}")
    raise TypeError(f"expected OptimizerKind or str; got {type(opt).__name__}")


def parse_remat(
    policy: Optional[RematLike],
    vram_budget: Optional[SizeLike] = None,
) -> Optional[RematPolicy]:
    """Resolve `RematPolicy`, string shorthand (`'none'`, `'cheap'`, `'full'`, `'auto'`, `'every_k:2'`), or tuple."""
    if policy is None:
        if vram_budget is not None:
            return RematPolicy.auto_budget(parse_bytes(vram_budget))
        return None
    if isinstance(policy, RematPolicy):
        return policy
    if isinstance(policy, tuple) and len(policy) == 2 and isinstance(policy[0], str):
        name = policy[0].strip().lower().replace("-", "_")
        if name in ("every_k", "everyk"):
            return RematPolicy.every_k(int(policy[1]))
        if name in ("auto", "auto_budget"):
            return RematPolicy.auto_budget(parse_bytes(policy[1]))  # type: ignore[arg-type]
        raise ValueError(f"unsupported remat tuple {policy!r}")
    if isinstance(policy, str):
        s = policy.strip().lower().replace("-", "_")
        if s == "none":
            return RematPolicy.none()
        if s in ("cheap", "cheap_remat"):
            return RematPolicy.cheap_remat()
        if s == "full":
            return RematPolicy.full()
        if s in ("auto", "auto_budget"):
            if vram_budget is None:
                raise ValueError("remat='auto' requires vram_budget (e.g. vram_budget='6.5 GiB')")
            return RematPolicy.auto_budget(parse_bytes(vram_budget))
        if s.startswith("every_k:") or s.startswith("every_k="):
            k = int(s.split(":", 1)[1] if ":" in s else s.split("=", 1)[1])
            return RematPolicy.every_k(k)
        raise ValueError(
            f"unsupported remat policy {policy!r}; expected 'none', 'cheap', 'full', 'auto', or 'every_k:K'"
        )
    raise TypeError(f"expected RematPolicy, str, tuple, or None; got {type(policy).__name__}")


def parse_max_host_ram(
    value: Optional[SizeLike],
    headroom: SizeLike = "1.5 GiB",
) -> Optional[int]:
    """Resolve `None`, byte count, size string (`'10 GiB'`), or `'auto'` (available RAM minus headroom)."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "auto":
        avail = host_mem_available_bytes()
        if avail is None:
            return None
        return max(0, avail - parse_bytes(headroom))
    return parse_bytes(value)
