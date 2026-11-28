"""Level mix (fixed shares or a step curriculum) and the shuffled per-level batch sampler."""
from __future__ import annotations

import math
import numpy as np

from . import LEVELS


def parse_mix(text: str) -> tuple[tuple[int, tuple[float, ...]], ...]:
    """"10,10,10,35,35" (fixed) or "0:50,50,0,0,0;2000:10,40,50,0,0;..." (from each absolute step on)
    -> ((first step, shares), ...); staged shares are normalised per entry, as --curriculum did."""
    if ":" not in text:
        return ((0, _shares(text)),)
    out = []
    for entry in filter(None, (e.strip() for e in text.split(";"))):
        head, _, rest = entry.partition(":")
        shares = _shares(rest)
        out.append((int(head), tuple(v / sum(shares) for v in shares)))
    if out[0][0] != 0 or any(a[0] >= b[0] for a, b in zip(out, out[1:])):
        raise ValueError("steps must start at 0 and increase")
    return tuple(out)


def _shares(text: str) -> tuple[float, ...]:
    v = tuple(float(x) for x in text.split(","))
    if len(v) != LEVELS or not all(math.isfinite(x) and x >= 0 for x in v) or sum(v) <= 0:
        raise ValueError(f"need {LEVELS} non-negative shares with a positive sum: {text!r}")
    return v


def mix_at(mix, step: int) -> tuple[float, ...]:
    return [shares for first, shares in mix if first <= step][-1]


class LevelSampler:
    """Batch s: levels drawn from the mix at s by (seed, s), then the next windows of each level's
    seeded shuffled passes. It depends only on (seed, s, batch, mix), so a resume draws the same batches."""

    def __init__(self, levels: np.ndarray, seed: int, batch_size: int, mix, warn=None):
        lv = np.asarray(levels).astype(np.int64)
        self.by_level = [np.flatnonzero(lv == k) for k in range(LEVELS)]
        self.seed, self.batch_size, self.mix, self.warn = int(seed), int(batch_size), mix, warn
        self._before = [np.zeros(LEVELS, dtype=np.int64)]   # draws per level in steps < s
        self._perms: dict[tuple[int, int], np.ndarray] = {}

    def _levels(self, step: int) -> np.ndarray:
        p = np.asarray(mix_at(self.mix, step), dtype=np.float64)
        p = p / p.sum()
        empty = [f"L{k}" for k in range(LEVELS) if p[k] > 0 and not len(self.by_level[k])]
        if empty:
            raise ValueError(f"levels {empty} have a positive share but no windows")
        return np.random.default_rng([self.seed, int(step)]).choice(LEVELS, size=self.batch_size, p=p)

    def _perm(self, k: int, n: int) -> np.ndarray:
        if (k, n) not in self._perms:
            if n == 1 and self.warn is not None:
                self.warn(f"level L{k}: all {len(self.by_level[k]):,} windows drawn; drawing them again")
            self._perms = {key: v for key, v in self._perms.items() if key[0] != k or key[1] >= n - 1}
            pool = self.by_level[k]
            self._perms[k, n] = pool[np.random.default_rng([self.seed, 1_000_003, k, n]).permutation(len(pool))]
        return self._perms[k, n]

    def indices(self, step: int) -> np.ndarray:
        while len(self._before) <= step:
            s = len(self._before) - 1
            self._before.append(self._before[-1] + np.bincount(self._levels(s), minlength=LEVELS))
        levels = self._levels(step)
        out = np.empty(self.batch_size, dtype=np.int64)
        for k in np.unique(levels).tolist():
            where = np.flatnonzero(levels == k)
            size = len(self.by_level[k])
            for i, pos in zip(where, self._before[step][k] + np.arange(len(where))):
                out[i] = self._perm(k, int(pos) // size)[int(pos) % size]
        return out
