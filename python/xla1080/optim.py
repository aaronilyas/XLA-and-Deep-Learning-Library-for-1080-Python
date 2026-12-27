"""Curated optimizer, memory planning, and high-capacity configuration namespace."""

from xla1080._core import (
    Adafactor2DLayout,
    AdamWParams,
    AdamWQ4Config,
    OptimizerKind,
    QuantStateLayout,
    RematPolicy,
    TransformerMemoryStats,
    TransformerVramStats,
    adafactor_1d_state_bytes,
    adafactor_2d_layout,
    adafactor_scratch_bytes,
    host_mem_available_bytes,
    plan_transformer_memory,
    process_vm_hwm_bytes,
    quant4_layout,
    quant8_layout,
)
from xla1080.transformer import MemoryPlan, plan_memory

__all__ = [
    "OptimizerKind",
    "AdamWParams",
    "AdamWQ4Config",
    "RematPolicy",
    "TransformerVramStats",
    "TransformerMemoryStats",
    "MemoryPlan",
    "plan_transformer_memory",
    "plan_memory",
    "QuantStateLayout",
    "quant8_layout",
    "quant4_layout",
    "Adafactor2DLayout",
    "adafactor_2d_layout",
    "adafactor_1d_state_bytes",
    "adafactor_scratch_bytes",
    "host_mem_available_bytes",
    "process_vm_hwm_bytes",
]
