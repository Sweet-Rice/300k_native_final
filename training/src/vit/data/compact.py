"""Stage B labels packed to 10.25 KB per window, memory-mapped from a cache built once per dataset."""
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from . import LEVELS
from .batches import batch_arrays, to_torch
from .loading import read_meta, record_format, resolve_data_dir, split_shards

STAGE_B_KEYS = ("bytes", "chunk_id", "field_type", "field_id", "start", "length", "instr_class", "head_rows")
COMPACT_FORMAT = "ad-vit-compact/1"
# bit_labels = field_type | (field_id + 1) << 3; row_labels = length | start << 3 | chunk_id << 4
COMPACT_LIMITS = {"field_type": (0, 7), "field_id": (-1, 30), "length": (0, 7), "start": (0, 1),
                  "chunk_id": (0, 15), "instr_class": (-128, 127)}
COMPACT_KEYS = ("bytes", "bit_labels", "row_labels", "instr_class", "head_rows", "level")


def compact_records(rec: Mapping[str, np.ndarray], first_window: int = 0) -> dict[str, np.ndarray]:
    for name, (lo, hi) in COMPACT_LIMITS.items():
        a = rec[name]
        if a.size and (int(a.min()) < lo or int(a.max()) > hi):
            bad = np.flatnonzero(((a < lo) | (a > hi)).reshape(len(a), -1).any(axis=1))[0]
            raise ValueError(f"{name} in window {first_window + int(bad)} is outside {lo}..{hi}")
    fid = (rec["field_id"].astype(np.int16) + 1).astype(np.uint8)
    return {"bytes": np.ascontiguousarray(rec["bytes"], dtype=np.uint8),
            "bit_labels": rec["field_type"].astype(np.uint8) | (fid << 3),
            "row_labels": (rec["length"].astype(np.uint8) | (rec["start"].astype(np.uint8) << 3)
                           | (rec["chunk_id"].astype(np.uint8) << 4)),
            "instr_class": rec["instr_class"].astype(np.int8),
            "head_rows": np.ascontiguousarray(rec["head_rows"], dtype=np.uint8),
            "level": np.ascontiguousarray(rec["level"], dtype=np.uint8)}


def expand_records(c: Mapping[str, np.ndarray], fmt: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Stored records (STAGE_B_KEYS plus level) in dataset.json's dtypes."""
    bl, rl = np.asarray(c["bit_labels"]), np.asarray(c["row_labels"])
    out = {"bytes": c["bytes"], "chunk_id": rl >> 4, "field_type": bl & 7,
           "field_id": (bl >> 3).astype(np.int16) - 1, "start": (rl >> 3) & 1, "length": rl & 7,
           "instr_class": c["instr_class"], "head_rows": c["head_rows"], "level": c["level"]}
    return {k: np.asarray(v).astype(fmt[k]["dtype"]) for k, v in out.items()}


@dataclass
class CompactSplit:
    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]     # memory-mapped
    level: np.ndarray                 # in RAM
    path: Path

    def __len__(self) -> int:
        return len(self.level)

    def records(self, ix: np.ndarray) -> dict[str, np.ndarray]:
        return expand_records({k: v[ix] for k, v in self.arrays.items()}, self.meta["record_format"])


def _compact_shard(job: tuple[str, str, int, list[str]]) -> None:
    shard_path, tmp_dir, first, keys = job
    with np.load(shard_path, allow_pickle=False) as z:
        packed = compact_records({k: z[k] for k in keys}, first_window=first)
    for k, v in packed.items():
        mm = np.load(Path(tmp_dir) / f"{k}.npy", mmap_mode="r+")
        mm[first:first + len(v)] = v
        mm.flush()
        del mm


def _build(root: Path, split: str, names: list[str], cache: Path, want: dict, workers: int, progress) -> None:
    fmt = record_format(read_meta(root), [*STAGE_B_KEYS, "level"])
    counts = []
    for name in names:
        with np.load(root / split / name, allow_pickle=False) as z:
            counts.append(len(z["level"]))
    tmp = cache / f".{split}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    probe = compact_records({k: np.zeros((1, *f["shape"]), dtype=f["dtype"]) for k, f in fmt.items()})
    for k, v in probe.items():
        np.lib.format.open_memmap(tmp / f"{k}.npy", mode="w+", dtype=v.dtype, shape=(sum(counts), *v.shape[1:])).flush()
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int).tolist()
    jobs = [(str(root / split / n), str(tmp), first, list(fmt)) for n, first in zip(names, starts)]
    try:
        with concurrent.futures.ProcessPoolExecutor(max(workers, 1), mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, _ in enumerate(pool.map(_compact_shard, jobs), 1):
                if progress and (i % 50 == 0 or i == len(jobs)):
                    progress(f"compact cache {split}: {i}/{len(jobs)} shards")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    (tmp / "cache.json").write_text(json.dumps(dict(want, windows=sum(counts)), indent=1))
    os.replace(tmp, cache / split)


def open_compact_split(directory, split: str, cache: Path, workers: int = 8, progress=None) -> CompactSplit:
    """``split`` memory-mapped from cache/<split>, built there first if missing."""
    root = resolve_data_dir(directory)
    meta = read_meta(root)
    names = split_shards(root, meta, split)
    target = Path(cache) / split
    shards = [[n, (s := (root / split / n).stat()).st_size, s.st_mtime_ns] for n in names]
    want = {"format": COMPACT_FORMAT, "source": str(root.resolve()), "split": split, "shards": shards,
            "limits": COMPACT_LIMITS}
    if not (target / "cache.json").is_file():
        _build(root, split, names, Path(cache), want, workers, progress)
    got = json.loads((target / "cache.json").read_text())
    if {k: got.get(k) for k in want} != json.loads(json.dumps(want)):
        raise ValueError(f"compact cache {target} was built from other data than {root}/{split}; delete it to rebuild")
    arrays = {k: np.load(target / f"{k}.npy", mmap_mode="r") for k in COMPACT_KEYS}
    total = int(meta["counts"][split]["windows"])
    if any(len(v) != total for v in arrays.values()):
        raise ValueError(f"compact cache {target}: arrays do not all hold the {total} windows dataset.json counts")
    return CompactSplit(meta, arrays, np.array(arrays["level"]), target)


class MultiSplit:
    """Several CompactSplits as one; global index = part offset + local index."""

    def __init__(self) -> None:
        self.parts: list[CompactSplit] = []
        self.offsets: list[int] = []
        self.level = np.zeros(0, dtype=np.uint8)

    def add(self, part: CompactSplit) -> None:
        self.parts.append(part)
        self.offsets.append(len(self.level))
        self.level = np.concatenate([self.level, part.level])

    def __len__(self) -> int:
        return len(self.level)

    def level_counts(self) -> list[int]:
        return np.bincount(self.level.astype(np.int64), minlength=LEVELS).tolist()

    def nbytes(self) -> int:
        return sum(int(v.nbytes) for p in self.parts for v in p.arrays.values())

    def batch(self, indices) -> dict[str, torch.Tensor]:
        ix = np.asarray(indices, dtype=np.int64)
        part = np.searchsorted(np.asarray(self.offsets), ix, side="right") - 1
        out: dict[str, np.ndarray] = {}
        for p in np.unique(part):
            where = part == p
            for k, v in self.parts[p].records(ix[where] - self.offsets[p]).items():
                out.setdefault(k, np.empty((len(ix), *v.shape[1:]), dtype=v.dtype))[where] = v
        return to_torch(batch_arrays(out))
