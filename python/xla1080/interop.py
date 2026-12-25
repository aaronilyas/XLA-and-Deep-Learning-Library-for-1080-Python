"""Optional zero-copy PyTorch / CuPy / JAX interop helpers (no hard deps)."""

from __future__ import annotations

from typing import Any, Optional

from xla1080._core import DeviceBuffer, GpuStream


def to_torch(buf: DeviceBuffer, stream: Optional[GpuStream] = None) -> Any:
    """Wrap a `DeviceBuffer` as a zero-copy CUDA `torch.Tensor` via DLPack."""
    import torch  # type: ignore[import-not-found]

    capsule = buf.__dlpack__(stream=stream)
    return torch.from_dlpack(capsule)


def from_torch(tensor: Any, dst: DeviceBuffer, stream: Optional[GpuStream] = None) -> None:
    """Copy a contiguous CUDA `torch.Tensor` into `dst` device-to-device (zero host copy)."""
    if not tensor.is_cuda:
        raise ValueError("expected a CUDA torch.Tensor")
    if not tensor.is_contiguous():
        raise ValueError("expected a contiguous torch.Tensor")
    dst.copy_from_cuda_array(tensor, stream=stream)


def to_cupy(buf: DeviceBuffer) -> Any:
    """Wrap a `DeviceBuffer` as a zero-copy `cupy.ndarray` via `__cuda_array_interface__`."""
    import cupy  # type: ignore[import-not-found]

    return cupy.asarray(buf)


def from_cupy(arr: Any, dst: DeviceBuffer, stream: Optional[GpuStream] = None) -> None:
    """Copy a contiguous `cupy.ndarray` into `dst` device-to-device (zero host copy)."""
    if not arr.flags.c_contiguous:
        raise ValueError("expected a C-contiguous cupy.ndarray")
    dst.copy_from_cuda_array(arr, stream=stream)
