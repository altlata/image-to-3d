"""Stage timing and GPU memory telemetry.

On CUDA, each stage boundary calls torch.cuda.synchronize() so wall time includes the
asynchronous GPU work launched inside the stage (otherwise inference looks ~instant and
the cost shows up in whatever stage happens to synchronize next).
Works without torch: timings are CPU wall clock and memory fields stay None.
"""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


class Telemetry:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.timings_ms: dict[str, float] = {}
        torch = _torch()
        self._cuda = bool(torch and device.startswith("cuda") and torch.cuda.is_available())

    @property
    def cuda(self) -> bool:
        return self._cuda

    def _sync(self) -> None:
        if self._cuda:
            _torch().cuda.synchronize()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a stage. Re-entering the same name accumulates (e.g. per-chunk work)."""
        self._sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            elapsed = (time.perf_counter() - start) * 1000.0
            self.timings_ms[name] = round(self.timings_ms.get(name, 0.0) + elapsed, 3)

    def reset_peak_memory(self) -> None:
        if self._cuda:
            _torch().cuda.reset_peak_memory_stats()

    def peak_memory_mb(self) -> tuple[float | None, float | None]:
        """(max allocated, max reserved) since the last reset, in MiB."""
        if not self._cuda:
            return None, None
        torch = _torch()
        mib = 1024 * 1024
        return (
            round(torch.cuda.max_memory_allocated() / mib, 1),
            round(torch.cuda.max_memory_reserved() / mib, 1),
        )

    def reset_timings(self) -> None:
        self.timings_ms = {}


def environment_info(device: str = "cpu") -> dict[str, Any]:
    """GPU / runtime identity recorded with every benchmark row."""
    info: dict[str, Any] = {"gpu_name": "cpu", "vram_gb": None, "cuda_version": None,
                            "torch_version": None}
    torch = _torch()
    if torch is None:
        return info
    info["torch_version"] = torch.__version__
    info["cuda_version"] = torch.version.cuda
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = torch.device(device).index or 0
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / 1024**3, 1)
    return info
