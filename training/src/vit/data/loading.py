"""Loading splits into RAM: WindowSet, dataset.json and shard reading."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from datagen.corpus.windows import load_shard

from .batches import batch_arrays, to_torch
from .common import DATASET_FORMAT, DATA_ENV, LEVELS, REPORT_KEYS


def resolve_data_dir(path: str | os.PathLike[str] | None = None) -> Path:
    """The dataset directory: ``path`` if given, else ``$AD_TRAIN_DATA``; must hold dataset.json."""
    if path is None:
        env = os.environ.get(DATA_ENV)
        if not env:
            raise ValueError(f"no dataset directory given and ${DATA_ENV} is not set")
        path = env
    directory = Path(path)
    if not (directory / "dataset.json").is_file():
        raise ValueError(f"{directory}/dataset.json not found")
    return directory


@dataclass
class WindowSet:
    """Records of one split (or a subset of one), in stored dtypes.

    Attributes:
        split: Split name.
        meta: The dataset's ``dataset.json``.
        arrays: Record arrays, first axis = window.
        source: Index of each window in the full split (``arange`` unless this is a subset).
    """

    split: str
    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]
    source: np.ndarray
    _by_level: list[np.ndarray] | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.arrays["level"])

    @property
    def level(self) -> np.ndarray:
        return self.arrays["level"]

    def by_level(self) -> list[np.ndarray]:
        """Window indices of each level L0..L4 (ascending)."""
        if self._by_level is None:
            levels = self.level.astype(np.int64)
            self._by_level = [np.flatnonzero(levels == lv) for lv in range(LEVELS)]
        return self._by_level

    def level_counts(self) -> list[int]:
        return [len(ix) for ix in self.by_level()]

    def records(self, indices: Sequence[int] | np.ndarray) -> dict[str, np.ndarray]:
        """Stored arrays of the given windows (copies)."""
        ix = np.asarray(indices, dtype=np.int64)
        return {k: v[ix] for k, v in self.arrays.items()}

    def report(self, indices: Sequence[int] | np.ndarray) -> dict[str, np.ndarray]:
        """Reporting-only fields (encoding, image, chunk offsets, head rows) plus ``source``."""
        ix = np.asarray(indices, dtype=np.int64)
        out = {k: self.arrays[k][ix] for k in REPORT_KEYS if k in self.arrays}
        out["source"] = self.source[ix]
        return out

    def batch(self, indices: Sequence[int] | np.ndarray) -> dict[str, torch.Tensor]:
        return make_batch(self, indices)

    def subset(self, indices: Sequence[int] | np.ndarray) -> WindowSet:
        ix = np.asarray(indices, dtype=np.int64)
        return WindowSet(self.split, self.meta, {k: v[ix] for k, v in self.arrays.items()},
                         self.source[ix])


def read_meta(directory: Path) -> dict[str, Any]:
    meta = json.loads((directory / "dataset.json").read_text())
    if meta.get("format") != DATASET_FORMAT:
        raise ValueError(f"{directory}: format {meta.get('format')!r}, expected {DATASET_FORMAT!r}")
    return meta


def _read_shard(path: Path, keys: Sequence[str] | None) -> dict[str, np.ndarray]:
    """All arrays of one shard, or only ``keys`` (the other npz members are not decompressed)."""
    if keys is None:
        return load_shard(path)
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in keys}


def record_format(meta: dict[str, Any], keys: Sequence[str] | None) -> dict[str, Any]:
    fmt = meta["record_format"]
    if keys is None:
        return fmt
    unknown = [k for k in keys if k not in fmt]
    if unknown:
        raise ValueError(f"unknown record arrays {unknown} (have {sorted(fmt)})")
    return {k: fmt[k] for k in keys}


def split_shards(root: Path, meta: dict[str, Any], split: str) -> list[str]:
    names = meta["shards"].get(split)
    if names is None:
        raise ValueError(f"split {split!r} not in {root}/dataset.json (have {sorted(meta['shards'])})")
    return names


def split_size(directory: str | os.PathLike[str] | None, split: str) -> int:
    """Windows in ``split`` as dataset.json counts them; ValueError if the split is not listed."""
    root = resolve_data_dir(directory)
    meta = read_meta(root)
    split_shards(root, meta, split)
    return int(meta["counts"][split]["windows"])


def load_split(directory: str | os.PathLike[str] | None, split: str,
               shards: Sequence[int] | None = None,
               keys: Sequence[str] | None = None) -> WindowSet:
    """Load every shard of ``split`` (or only the listed shard numbers) into RAM, concatenated.

    ``directory`` goes through ``resolve_data_dir`` (None reads ``$AD_TRAIN_DATA``). ``keys``
    limits the arrays read to those named, plus ``level`` (a WindowSet always has it); default
    all arrays.
    """
    root = resolve_data_dir(directory)
    meta = read_meta(root)
    names = split_shards(root, meta, split)
    if shards is not None:
        try:
            names = [names[i] for i in shards]
        except IndexError:
            raise ValueError(f"split {split!r} has {len(names)} shards; asked for {list(shards)}") from None
    if keys is not None:
        keys = list(dict.fromkeys(["level", *keys]))
    fmt = record_format(meta, keys)
    if shards is None:
        # Preallocate from the recorded count so a full split never exists twice in memory.
        total = int(meta["counts"][split]["windows"])
        arrays = {k: np.empty((total, *spec["shape"]), dtype=spec["dtype"]) for k, spec in fmt.items()}
        filled = 0
        for name in names:
            shard = _read_shard(root / split / name, keys)
            n = len(shard["level"])
            if filled + n > total:
                raise ValueError(f"{split}: shards hold more than the {total} windows dataset.json counts")
            for k in arrays:
                arrays[k][filled:filled + n] = shard[k]
            filled += n
            del shard
        if filled != total:
            raise ValueError(f"{split}: shards hold {filled} windows, dataset.json counts {total}")
    else:
        parts = [_read_shard(root / split / name, keys) for name in names]
        arrays = {k: np.concatenate([p[k] for p in parts]) if parts
                  else np.empty((0, *spec["shape"]), dtype=spec["dtype"]) for k, spec in fmt.items()}
    return WindowSet(split, meta, arrays, np.arange(len(arrays["level"]), dtype=np.int64))


def load_windows(directory: str | os.PathLike[str] | None, split: str,
                 indices: Sequence[int] | np.ndarray, keys: Sequence[str]) -> WindowSet:
    """Only the windows at ``indices`` (positions in the full split) and only ``keys`` (plus
    ``level``), reading just the shards that hold them. The result is in ascending index order,
    duplicates dropped, with ``source`` = those indices (as ``WindowSet.subset`` sets it).
    """
    root = resolve_data_dir(directory)
    meta = read_meta(root)
    names = split_shards(root, meta, split)
    keys = list(dict.fromkeys(["level", *keys]))
    fmt = record_format(meta, keys)
    ix = np.unique(np.asarray(indices, dtype=np.int64))
    total = int(meta["counts"][split]["windows"])
    if len(ix) and (ix[0] < 0 or ix[-1] >= total):
        raise ValueError(f"{split}: indices outside 0..{total - 1}")
    arrays = {k: np.empty((len(ix), *spec["shape"]), dtype=spec["dtype"]) for k, spec in fmt.items()}
    first, filled = 0, 0
    for name in names:
        if filled == len(ix):
            break
        with np.load(root / split / name, allow_pickle=False) as z:
            n = len(z["level"])
            here = ix[(ix >= first) & (ix < first + n)]
            if len(here):
                for k in keys:
                    arrays[k][filled:filled + len(here)] = z[k][here - first]
                filled += len(here)
        first += n
    if filled != len(ix):
        raise ValueError(f"{split}: shards hold fewer windows than the indices need")
    return WindowSet(split, meta, arrays, ix)


def window_set_from_records(records: Sequence[Mapping[str, np.ndarray]], split: str = "memory",
                            meta: dict[str, Any] | None = None) -> WindowSet:
    """A WindowSet built from in-memory records (``datagen.corpus.windows.RECORD_FIELDS`` layout)."""
    if not records:
        raise ValueError("no records")
    arrays = {k: np.stack([np.asarray(r[k]) for r in records]) for k in records[0]}
    return WindowSet(split, meta or {}, arrays, np.arange(len(records), dtype=np.int64))


def make_batch(windows: WindowSet, indices: Sequence[int] | np.ndarray) -> dict[str, torch.Tensor]:
    """Model batch (CPU tensors) of the given windows; keys and shapes in the module docstring."""
    return to_torch(batch_arrays(windows.records(indices)))
