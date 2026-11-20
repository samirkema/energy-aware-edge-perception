"""Device-aware per-frame timing.

On CUDA the frame is bracketed by CUDA events (as in the proposal) and the wall-clock
time is recorded too. On MPS/CPU only wall-clock time is available; the device queue is
drained before stopping the clock so asynchronous kernels are not missed.
"""

from __future__ import annotations

import time

import torch


class FrameTimer:
    def __init__(self, device: str):
        self.kind = "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else "cpu")
        if self.kind == "cuda":
            self._start = torch.cuda.Event(enable_timing=True)
            self._end = torch.cuda.Event(enable_timing=True)

    def sync(self) -> None:
        if self.kind == "cuda":
            torch.cuda.synchronize()
        elif self.kind == "mps":
            torch.mps.synchronize()

    def measure(self, fn, *args):
        """Run fn(*args); return (result, wall_ms, cuda_event_ms or None)."""
        self.sync()
        t0 = time.perf_counter()
        if self.kind == "cuda":
            self._start.record()
            out = fn(*args)
            self._end.record()
            self._end.synchronize()
            wall = (time.perf_counter() - t0) * 1e3
            return out, wall, self._start.elapsed_time(self._end)
        out = fn(*args)
        self.sync()
        return out, (time.perf_counter() - t0) * 1e3, None
