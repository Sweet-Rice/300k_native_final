"""Runtime memory check of a build: the parent's resident memory plus each pool worker's
private memory (from /proc). ``MemoryGuard.check`` raises ``MemoryLimitExceeded`` (exit 5) when
the total is over the limit or the machine has under RESERVE_BYTES available, so the build stops
itself before the OOM killer acts; segment.py then rebuilds with fewer workers or in two halves."""
from __future__ import annotations

import time
from typing import Any

from .common import MemoryLimitExceeded

GIB = 1 << 30
RESERVE_BYTES = GIB


def _proc_kib(path: str, fields: tuple[str, ...]) -> int:
    """Sum of the named ``Field: N kB`` lines of a /proc file; 0 when it is gone."""
    try:
        with open(path) as f:
            return sum(int(line.split()[1]) for line in f if line.split(":", 1)[0] in fields)
    except OSError:
        return 0


def measure(pool: Any = None) -> dict[str, int]:
    parent = _proc_kib("/proc/self/status", ("VmRSS",)) * 1024
    workers = sum(_proc_kib(f"/proc/{p.pid}/smaps_rollup", ("Private_Clean", "Private_Dirty", "SwapPss"))
                  for p in list(getattr(pool, "_pool", [])) if p.pid is not None) * 1024
    available = _proc_kib("/proc/meminfo", ("MemAvailable",)) * 1024 or 1 << 62
    return {"parent": parent, "workers": workers, "total": parent + workers, "available": available}


class MemoryGuard:
    def __init__(self, limit_gb: float, interval: float = 5.0) -> None:
        self.limit = int(limit_gb * GIB) if limit_gb > 0 else 0
        self.interval, self.last = interval, 0.0
        self.peak = {"parent": 0, "workers": 0, "total": 0}

    def check(self, pool: Any = None, where: str = "build", force: bool = False) -> None:
        """Measure at most every ``interval`` seconds (always when ``force``)."""
        if not force and time.monotonic() - self.last < self.interval:
            return
        self.last = time.monotonic()
        m = measure(pool)
        if m["total"] > self.peak["total"]:
            self.peak = {k: m[k] for k in ("parent", "workers", "total")}
        if self.limit and m["total"] > self.limit:
            raise MemoryLimitExceeded(
                f"{where}: measured {m['total'] / GIB:.1f} GB (parent {m['parent'] / GIB:.1f}, workers "
                f"{m['workers'] / GIB:.1f}) > --memory-limit-gb {self.limit / GIB:.1f}")
        if self.limit and m["available"] < RESERVE_BYTES:
            raise MemoryLimitExceeded(
                f"{where}: the machine has {m['available'] / GIB:.2f} GB available (< {RESERVE_BYTES / GIB:.1f} GB); "
                f"this build uses {m['total'] / GIB:.1f} GB")

    def summary(self) -> str:
        p = self.peak
        return (f"peak measured memory {p['total'] / GIB:.1f} GB (parent {p['parent'] / GIB:.1f}, "
                f"workers {p['workers'] / GIB:.1f})")
