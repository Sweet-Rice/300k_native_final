"""Fixed monitor windows per level for evaluation."""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from .common import L0_FALLBACK_SPLIT, LEVELS, MONITOR_PER_LEVEL
from .loading import WindowSet, load_split, load_windows, split_size


def monitor_indices(windows: WindowSet, *, seed: int = 0,
                    per_level: int = MONITOR_PER_LEVEL) -> dict[int, np.ndarray]:
    """Fixed monitoring windows per level: ``per_level`` drawn without replacement, or all if fewer.

    Indices are ascending and depend only on (seed, level, the split's level array).
    """
    out = {}
    for k, pool in enumerate(windows.by_level()):
        if len(pool) <= per_level:
            out[k] = pool.copy()
        else:
            rng = np.random.default_rng([int(seed), k])
            out[k] = np.sort(rng.choice(pool, size=per_level, replace=False))
    return out


def monitor_sets(directory: str | os.PathLike[str] | None, split: str, *, seed: int = 0,
                 per_level: int = MONITOR_PER_LEVEL) -> dict[int, WindowSet]:
    """Monitoring WindowSets of ``split`` per level, as subsets (``source`` = index in their split).

    A level with no windows in ``split`` (L0 in the held-out-encoding splits, since L0 is one
    encoding) takes its windows from ``heldout_programs`` instead, when that split has any.
    """
    full = load_split(directory, split)
    chosen = monitor_indices(full, seed=seed, per_level=per_level)
    out = {k: full.subset(ix) for k, ix in chosen.items() if len(ix)}
    del full
    missing = [k for k in range(LEVELS) if k not in out]
    if missing and split != L0_FALLBACK_SPLIT:
        fallback = load_split(directory, L0_FALLBACK_SPLIT)
        extra = monitor_indices(fallback, seed=seed, per_level=per_level)
        for k in missing:
            if len(extra[k]):
                out[k] = fallback.subset(extra[k])
    return dict(sorted(out.items()))


def monitor_windows(directory: str | os.PathLike[str] | None, split: str, keys: Sequence[str], *,
                    seed: int = 0, per_level: int = MONITOR_PER_LEVEL) -> dict[int, WindowSet]:
    """``monitor_sets`` that reads only ``keys`` (plus ``level``) of only the chosen windows.

    The split's ``level`` array alone picks the windows (``monitor_indices``, so the choice is
    the one ``monitor_sets`` makes). Same L0 fallback to ``heldout_programs``, taken only when
    dataset.json lists that split with windows.
    """
    def pick(name: str, levels: Sequence[int] | None) -> dict[int, WindowSet]:
        chosen = monitor_indices(load_split(directory, name, keys=["level"]), seed=seed,
                                 per_level=per_level)
        wanted = [k for k in (range(LEVELS) if levels is None else levels) if len(chosen[k])]
        if not wanted:
            return {}
        whole = load_windows(directory, name, np.concatenate([chosen[k] for k in wanted]), keys)
        lv = whole.level.astype(np.int64)
        return {k: whole.subset(np.flatnonzero(lv == k)) for k in wanted}

    out = pick(split, None)
    missing = [k for k in range(LEVELS) if k not in out]
    if missing and split != L0_FALLBACK_SPLIT:
        try:
            has_fallback = split_size(directory, L0_FALLBACK_SPLIT) > 0
        except (ValueError, KeyError):
            has_fallback = False
        if has_fallback:
            out.update(pick(L0_FALLBACK_SPLIT, missing))
    return dict(sorted(out.items()))
