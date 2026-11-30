"""Datasets in ad-training-windows/1 format (dataset.json plus <split>/shard-NNNNN.npz) and the fixed
monitor windows."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from . import LEVELS
from .batches import batch_arrays, to_torch

DATASET_FORMAT = "ad-training-windows/1"
MONITOR_PER_LEVEL = 2000
L0_FALLBACK_SPLIT = "heldout_programs"   # held-out-encoding splits have no L0


def resolve_data_dir(path) -> Path:
    if not (Path(path) / "dataset.json").is_file():
        raise ValueError(f"{path}/dataset.json not found")
    return Path(path)


def read_meta(directory) -> dict:
    meta = json.loads((Path(directory) / "dataset.json").read_text())
    if meta.get("format") != DATASET_FORMAT:
        raise ValueError(f"{directory}: format {meta.get('format')!r}, expected {DATASET_FORMAT!r}")
    return meta


def expand_segments(dirs: list[Path]) -> list[Path]:
    """A folder with segments.json stands for its segment datasets, in order."""
    out: list[Path] = []
    for d in dirs:
        listing = Path(d) / "segments.json"
        if not listing.is_file():
            out.append(d)
            continue
        names = json.loads(listing.read_text(encoding="utf-8"))["segments"]
        missing = [n for n in names if not (Path(d) / n / "dataset.json").is_file()]
        if missing:
            raise ValueError(f"dataset {d}: segments not built yet: {missing}")
        out.extend(Path(d) / n for n in names)
    return out


class WindowSet:
    """Records of some windows of a split."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self.arrays, self.level = arrays, arrays["level"]

    def __len__(self) -> int:
        return len(self.level)

    def batch(self, ix) -> dict[str, torch.Tensor]:
        return to_torch(batch_arrays({k: v[np.asarray(ix)] for k, v in self.arrays.items()}))


def load_split(directory, split: str, keys: Sequence[str], indices=None) -> WindowSet:
    """Arrays ``keys`` (plus level) of the windows at ``indices`` (default all) of ``split``."""
    root = resolve_data_dir(directory)
    meta = read_meta(root)
    keys = list(dict.fromkeys(["level", *keys]))
    total = int(meta["counts"][split]["windows"])
    ix = np.arange(total) if indices is None else np.unique(np.asarray(indices, dtype=np.int64))
    arrays = {k: np.empty((len(ix), *f["shape"]), dtype=f["dtype"])
              for k, f in ((k, meta["record_format"][k]) for k in keys)}
    first = filled = 0
    for name in meta["shards"][split]:
        if filled == len(ix):
            break
        with np.load(root / split / name, allow_pickle=False) as z:
            n = len(z["level"])
            here = ix[(ix >= first) & (ix < first + n)]
            for k in keys:
                arrays[k][filled:filled + len(here)] = z[k] if len(here) == n else z[k][here - first]
        filled += len(here)
        first += n
    if filled != len(ix) or (indices is None and first != total):
        raise ValueError(f"{root}/{split}: shards do not hold the {total} windows dataset.json counts")
    return WindowSet(arrays)


def monitor_windows(directory, split: str, keys: Sequence[str], per_level: int = MONITOR_PER_LEVEL) -> dict[int, WindowSet]:
    """Per level, ``per_level`` windows of ``split`` drawn with default_rng([0, level]), sorted (all
    if fewer); levels the split lacks come from heldout_programs."""
    def pick(name: str, levels) -> dict[int, WindowSet]:
        lv = load_split(directory, name, []).level.astype(np.int64)
        chosen = {}
        for k in levels:
            pool = np.flatnonzero(lv == k)
            if len(pool):
                chosen[k] = pool if len(pool) <= per_level else np.sort(
                    np.random.default_rng([0, k]).choice(pool, size=per_level, replace=False))
        if not chosen:
            return {}
        whole = load_split(directory, name, keys, np.concatenate(list(chosen.values()))).arrays
        return {k: WindowSet({a: v[whole["level"] == k] for a, v in whole.items()}) for k in chosen}

    out = pick(split, range(LEVELS))
    missing = [k for k in range(LEVELS) if k not in out]
    counts = read_meta(directory)["counts"]
    if missing and split != L0_FALLBACK_SPLIT and int(counts.get(L0_FALLBACK_SPLIT, {}).get("windows", 0)):
        out.update(pick(L0_FALLBACK_SPLIT, missing))
    return dict(sorted(out.items()))


def union_monitor_windows(paths: Sequence[Path], split: str, keys: Sequence[str],
                          per_level: int = MONITOR_PER_LEVEL) -> dict[int, WindowSet]:
    """monitor_windows over several datasets, ``per_level`` shared by their window counts in
    ``split`` (largest remainder)."""
    if len(paths) == 1:
        return monitor_windows(paths[0], split, keys, per_level)
    sizes = np.array([int(read_meta(p)["counts"].get(split, {}).get("windows", 0)) for p in paths], dtype=np.float64)
    if sizes.sum() <= 0:
        return {}
    raw = per_level * sizes / sizes.sum()
    take = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - take), kind="stable")[:per_level - take.sum()]:
        take[i] += 1
    out: dict[int, WindowSet] = {}
    for p, n in zip(paths, take):
        for k, ws in (monitor_windows(p, split, keys, int(n)) if n > 0 else {}).items():
            old = out.get(k)
            out[k] = ws if old is None else WindowSet(
                {a: np.concatenate([old.arrays[a], ws.arrays[a]]) for a in old.arrays})
    return dict(sorted(out.items()))


def check_dataset(path: Path, meta: dict, ref: dict, eval_meta: dict | None) -> None:
    """Refuse a training dataset whose format differs from the first one's, that does not hold out
    the eval data's held-out groups and projects, or that has no train windows."""
    def facts(m):
        p = m.get("parameters", {})
        return {"format": m.get("format"), "record_format": m.get("record_format"),
                "window_bytes": p.get("window_bytes"), "max_chunks": p.get("max_chunks")}
    for what, value in facts(meta).items():
        if value != facts(ref)[what]:
            raise ValueError(f"dataset {path}: {what} {value} differs from the first dataset's {facts(ref)[what]}")
    for kind in ("groups", "projects") if eval_meta else ():
        missing = set(eval_meta.get("holdout_sets", {}).get(kind, [])) - set(meta.get("holdout_sets", {}).get(kind, []))
        if missing:
            raise ValueError(f"dataset {path}: does not hold out {len(missing)} of the eval data's held-out "
                             f"{kind} ({sorted(missing)[:5]}...); it would train on evaluation programs")
    if not int(meta.get("counts", {}).get("train", {}).get("windows", 0)):
        raise ValueError(f"dataset {path}: no train windows")
