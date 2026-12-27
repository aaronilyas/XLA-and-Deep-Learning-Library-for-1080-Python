"""Context-managed GPU hardware timing built on `TimingEvent`."""

from __future__ import annotations

from typing import Optional

from xla1080._core import DeviceContext, GpuStream, TimingEvent


class GpuTimer:
    """Context manager measuring elapsed GPU milliseconds via `TimingEvent`.

    Example::

        with xla1080.gpu_timer(ctx) as t:
            kern.launch(a_d, b_d, c_d, m, n, k)
        print(f"{t.elapsed_ms:.3f} ms")
    """

    def __init__(
        self,
        ctx: DeviceContext,
        stream: Optional[GpuStream] = None,
        sync: bool = True,
    ) -> None:
        self._ctx = ctx
        self._stream = stream if stream is not None else ctx.compute_stream()
        self._sync = sync
        self._start = TimingEvent(ctx)
        self._end = TimingEvent(ctx)
        self._elapsed_ms: Optional[float] = None

    def __enter__(self) -> "GpuTimer":
        self._elapsed_ms = None
        self._start.record(self._stream)
        return self

    def __exit__(self, exc_type, _exc_val, _exc_tb) -> bool:
        if exc_type is None:
            self._end.record(self._stream)
            if self._sync:
                self._end.synchronize()
                self._elapsed_ms = TimingEvent.elapsed_ms(self._start, self._end)
        return False

    @property
    def elapsed_ms(self) -> float:
        """Elapsed GPU time in milliseconds (synchronizes end event on first read if needed)."""
        if self._elapsed_ms is None:
            self._end.synchronize()
            self._elapsed_ms = TimingEvent.elapsed_ms(self._start, self._end)
        return self._elapsed_ms

    def __repr__(self) -> str:
        if self._elapsed_ms is None:
            return "GpuTimer(pending)"
        return f"GpuTimer(elapsed_ms={self._elapsed_ms:.4f})"


def gpu_timer(
    ctx: DeviceContext,
    stream: Optional[GpuStream] = None,
    sync: bool = True,
) -> GpuTimer:
    """Create a `GpuTimer` context manager on `stream` (default: `ctx.compute_stream()`)."""
    return GpuTimer(ctx, stream=stream, sync=sync)
