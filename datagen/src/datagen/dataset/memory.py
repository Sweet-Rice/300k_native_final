"""Runtime memory checks for the dataset builder.

``measure(pool)`` reads, from /proc, the parent's resident memory plus each pool worker's private
memory (pages it does not share with the parent through the fork), and the machine's
MemAvailable. ``MemoryGuard.check`` runs at most every ``interval`` seconds from the build loop
and raises ``MemoryLimitExceeded`` when the total is above the limit or the machine has less
than ``reserve`` available, so the build stops itself before the kernel's OOM killer acts.
"""
from __future__ import annotations

import time
from typing import Any

from .common import MemoryLimitExceeded, log

GIB = 1 << 30
RESERVE_BYTES = int(1.0 * GIB)   # stop when the machine has less than this available


def _status_kib(pid: int | str, field: str) -> int:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def _private_kib(pid: int) -> int:
    """Private_Clean + Private_Dirty + SwapPss of a process (smaps_rollup), 0 if it is gone."""
    total = 0
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                if line.startswith(("Private_Clean:", "Private_Dirty:", "SwapPss:")):
                    total += int(line.split()[1])
    except OSError:
        return 0
    return total


def available_bytes() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 1 << 62


def measure(pool: Any = None) -> dict[str, int]:
    parent = _status_kib("self", "VmRSS") * 1024
    workers = 0
    if pool is not None:
        for p in list(getattr(pool, "_pool", [])):
            if p.pid is not None:
                workers += _private_kib(p.pid) * 1024
    return {"parent": parent, "workers": workers, "total": parent + workers, "available": available_bytes()}


class MemoryGuard:
    def __init__(self, limit_gb: float, interval: float = 5.0, reserve: int = RESERVE_BYTES) -> None:
        self.limit = int(limit_gb * GIB) if limit_gb > 0 else 0
        self.interval, self.reserve = interval, reserve
        self.last = 0.0
        self.peak: dict[str, int] = {"parent": 0, "workers": 0, "total": 0}

    def check(self, pool: Any = None, where: str = "build", force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last < self.interval:
            return
        self.last = now
        m = measure(pool)
        if m["total"] > self.peak["total"]:
            self.peak = {k: m[k] for k in ("parent", "workers", "total")}
        if self.limit and m["total"] > self.limit:
            raise MemoryLimitExceeded(
                f"{where}: measured {m['total'] / GIB:.1f} GB (parent {m['parent'] / GIB:.1f}, workers "
                f"{m['workers'] / GIB:.1f}) > --memory-limit-gb {self.limit / GIB:.1f}")
        if self.limit and m["available"] < self.reserve:
            raise MemoryLimitExceeded(
                f"{where}: the machine has {m['available'] / GIB:.2f} GB available (< {self.reserve / GIB:.1f} GB); "
                f"this build uses {m['total'] / GIB:.1f} GB")

    def summary(self) -> str:
        p = self.peak
        return (f"peak measured memory {p['total'] / GIB:.1f} GB (parent {p['parent'] / GIB:.1f}, "
                f"workers {p['workers'] / GIB:.1f})")


def log_peak(guard: MemoryGuard) -> None:
    log(guard.summary())
