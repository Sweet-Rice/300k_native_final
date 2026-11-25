"""Level samplers (with replacement, or shuffled per level) and MultiSplit (several datasets as one)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from .batches import batch_arrays, to_torch
from .common import LEVELS
from .compact import CompactSplit
from .curriculum import shares_at
from .loading import WindowSet


def _normalized(shares: Sequence[float]) -> np.ndarray:
    p = np.asarray(shares, dtype=np.float64)
    if p.shape != (LEVELS,) or (p < 0).any() or p.sum() <= 0:
        raise ValueError(f"shares must be {LEVELS} non-negative numbers with a positive sum: {shares}")
    return p / p.sum()


class LevelSampler:
    """Draws window indices whose levels follow a share table in expectation.

    Each window's level is drawn from the shares, then a uniformly random window of that level.
    Batch ``step`` depends only on (seed, step, batch size, shares) and the pool, so a resumed run
    draws the same batches. Levels with zero share are never drawn; a positive share on a level
    with no windows is an error. ``join`` grows the pool (windows of a dataset added to a running
    run); batches from then on draw from the grown pool.
    """

    def __init__(self, levels: np.ndarray | WindowSet, seed: int):
        if isinstance(levels, WindowSet):
            levels = levels.level
        lv = np.asarray(levels).astype(np.int64)
        self.by_level = [np.flatnonzero(lv == k) for k in range(LEVELS)]
        self.seed = int(seed)

    @staticmethod
    def _split_levels(levels: np.ndarray, offset: int) -> list[np.ndarray]:
        lv = np.asarray(levels).astype(np.int64)
        return [np.flatnonzero(lv == k) + int(offset) for k in range(LEVELS)]

    def join(self, step: int, levels: np.ndarray, offset: int) -> None:
        """Add windows (levels ``levels``, global indices ``offset + i``) from 0-based ``step`` on."""
        for k, new in enumerate(self._split_levels(levels, offset)):
            if len(new):
                self.by_level[k] = np.concatenate([self.by_level[k], new])

    def indices(self, step: int, batch_size: int, shares: Sequence[float]) -> np.ndarray:
        p = _normalized(shares)
        empty = [k for k in range(LEVELS) if p[k] > 0 and not len(self.by_level[k])]
        if empty:
            raise ValueError(f"levels {['L%d' % k for k in empty]} have a positive share but no windows")
        rng = np.random.default_rng([self.seed, int(step)])
        levels = rng.choice(LEVELS, size=batch_size, p=p)
        out = np.empty(batch_size, dtype=np.int64)
        for k in np.unique(levels):
            where = levels == k
            pool = self.by_level[k]
            out[where] = pool[rng.integers(len(pool), size=int(where.sum()))]
        return out


class ShuffleLevelSampler(LevelSampler):
    """``LevelSampler`` whose windows within a level are drawn without replacement.

    Levels are drawn exactly as in ``LevelSampler`` (same generator, same first call), so the
    per-step level counts and shares are identical. Within a level, windows come from a seeded
    permutation of the level consumed in order; when the level runs out a new permutation
    (the next "pass") starts, with a warning (``warn``) the first time per level. The position of
    step ``s`` in a level's stream is the number of draws of that level in steps ``0 .. s-1``,
    computed from ``shares_at`` (step -> shares), so batch ``s`` depends only on (seed, s, batch
    size, the share schedule, the join history): a resumed run that replays the same joins at
    the same steps draws the same batches.

    ``join(step, levels, offset)`` adds windows: in each level, the not-yet-drawn rest of the
    current pass and the new windows are shuffled together (seed, level, step) and drawn next;
    later passes permute the whole grown level. Joins must be given in step order, before any
    batch of a later step is used.
    """

    def __init__(self, levels: np.ndarray | WindowSet, seed: int, batch_size: int,
                 shares_at: Callable[[int], Sequence[float]],
                 warn: Callable[[str], None] | None = None):
        super().__init__(levels, seed)
        self.batch_size = int(batch_size)
        self.shares_at = shares_at
        self.warn = warn
        self._before = [np.zeros(LEVELS, dtype=np.int64)]  # _before[s][k]: level-k draws in steps < s
        # Per level: passes as (start position, global indices), contiguous from position 0
        # (older ones pruned); _passes[k] passes created, _end[k] the stream position after them.
        self._segs: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(LEVELS)]
        self._passes = [0] * LEVELS
        self._end = [0] * LEVELS
        self._warned: set[int] = set()

    def _levels(self, step: int, shares: Sequence[float]) -> np.ndarray:
        p = _normalized(shares)
        empty = [k for k in range(LEVELS) if p[k] > 0 and not len(self.by_level[k])]
        if empty:
            raise ValueError(f"levels {['L%d' % k for k in empty]} have a positive share but no windows")
        return np.random.default_rng([self.seed, int(step)]).choice(LEVELS, size=self.batch_size, p=p)

    def draws_before(self, step: int) -> np.ndarray:
        """Draws per level over steps ``0 .. step-1``."""
        while len(self._before) <= step:
            s = len(self._before) - 1
            counts = np.bincount(self._levels(s, self.shares_at(s)), minlength=LEVELS)
            self._before.append(self._before[-1] + counts)
        return self._before[step]

    def _new_pass(self, k: int) -> None:
        e = self._passes[k]
        pool = self.by_level[k]
        if e >= 1 and k not in self._warned:
            self._warned.add(k)
            if self.warn is not None:
                self.warn(f"level L{k}: all {len(pool):,} windows drawn; drawing them again in a "
                          "new shuffled pass (no new data has joined yet)")
        rng = np.random.default_rng([self.seed, 1_000_003, k, e])
        self._segs[k].append((self._end[k], pool[rng.permutation(len(pool))]))
        self._end[k] += len(pool)
        self._passes[k] += 1

    def _cover(self, k: int, pos: int) -> None:
        """Create passes until stream position ``pos`` of level k exists."""
        while self._end[k] <= pos:
            if not len(self.by_level[k]):
                raise ValueError(f"level L{k} has no windows")
            self._new_pass(k)

    def join(self, step: int, levels: np.ndarray, offset: int) -> None:
        before = self.draws_before(step)
        for k, new in enumerate(self._split_levels(levels, offset)):
            if not len(new):
                continue
            pos = int(before[k])
            segs = self._segs[k]
            # Passes that start at or after pos were made only by look-ahead (a batch of step
            # >= ``step`` computed before the join); drop them, they are rebuilt from the grown pool.
            while segs and segs[-1][0] >= pos:
                start, _ = segs.pop()
                self._end[k] = start
                self._passes[k] -= 1
            if pos > 0:
                self._cover(k, pos - 1)
            self.by_level[k] = np.concatenate([self.by_level[k], new])
            if self._end[k] > pos:
                start, arr = segs[-1]
                cut = pos - start
                rest = np.concatenate([arr[cut:], new])
                rng = np.random.default_rng([self.seed, 2_000_003, k, int(step)])
                segs[-1] = (start, np.concatenate([arr[:cut], rest[rng.permutation(len(rest))]]))
                self._end[k] += len(new)

    def indices(self, step: int, batch_size: int, shares: Sequence[float]) -> np.ndarray:
        if batch_size != self.batch_size:
            raise ValueError(f"batch size {batch_size} differs from the sampler's {self.batch_size}")
        levels = self._levels(step, shares)
        before = self.draws_before(step)
        out = np.empty(batch_size, dtype=np.int64)
        for k in np.unique(levels):
            k = int(k)
            where = levels == k
            pos = int(before[k]) + np.arange(int(where.sum()))
            self._cover(k, int(pos[-1]))
            segs = self._segs[k]
            # Prune passes wholly drawn before this step (kept: everything a later step needs).
            while len(segs) > 1 and segs[0][0] + len(segs[0][1]) <= before[k]:
                segs.pop(0)
            starts = np.array([s for s, _ in segs])
            which = np.searchsorted(starts, pos, side="right") - 1
            out[where] = [segs[i][1][p - segs[i][0]] for i, p in zip(which, pos)]
        return out


class MultiSplit:
    """Several CompactSplits (one per dataset, all of one record format) as one split.

    Global window index = the part's offset + its index there, parts in the order added, so a
    dataset joining later gets indices after every earlier one. ``level`` is the concatenation.
    """

    def __init__(self, parts: Sequence[CompactSplit] = ()):
        self.parts: list[CompactSplit] = []
        self.offsets: list[int] = []
        self.level = np.zeros(0, dtype=np.uint8)
        for part in parts:
            self.add(part)

    def add(self, part: CompactSplit) -> int:
        """Append a part; returns its offset (the global index of its first window)."""
        offset = len(self.level)
        self.parts.append(part)
        self.offsets.append(offset)
        self.level = np.concatenate([self.level, part.level])
        return offset

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        return self.parts[0].arrays

    @property
    def path(self) -> Path | None:
        return self.parts[0].path if len(self.parts) == 1 else None

    def __len__(self) -> int:
        return len(self.level)

    def level_counts(self) -> list[int]:
        return np.bincount(self.level.astype(np.int64), minlength=LEVELS).tolist()

    def nbytes(self) -> int:
        return sum(p.nbytes() for p in self.parts)

    def records(self, indices: Sequence[int] | np.ndarray) -> dict[str, np.ndarray]:
        ix = np.asarray(indices, dtype=np.int64)
        if len(self.parts) == 1:
            return self.parts[0].records(ix)
        part = np.searchsorted(np.asarray(self.offsets), ix, side="right") - 1
        out: dict[str, np.ndarray] = {}
        for p in np.unique(part):
            where = part == p
            rec = self.parts[p].records(ix[where] - self.offsets[p])
            for k, v in rec.items():
                if k not in out:
                    out[k] = np.empty((len(ix), *v.shape[1:]), dtype=v.dtype)
                out[k][where] = v
        return out

    def batch(self, indices: Sequence[int] | np.ndarray) -> dict[str, torch.Tensor]:
        return to_torch(batch_arrays(self.records(indices)))
