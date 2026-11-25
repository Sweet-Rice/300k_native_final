"""CompactSplit: Stage B labels packed to 10.25 KB per window, memory-mapped from a cache built once."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .batches import batch_arrays, to_torch
from .common import LEVELS
from .loading import WindowSet, read_meta, record_format, split_shards, resolve_data_dir


STAGE_B_KEYS = ("bytes", "chunk_id", "field_type", "field_id", "start", "length", "instr_class",
                "head_rows")
COMPACT_FORMAT = "ad-vit-compact/1"
# Bit layouts of the packed arrays, and the stored value range each packed field can hold.
# bit_labels (per bit):  field_type in bits 0-2 (0..7), field_id + 1 in bits 3-7 (field_id -1..30)
# row_labels (per row):  length in bits 0-2 (0..7), start in bit 3 (0..1), chunk_id in bits 4-7 (0..15)
# instr_class:           int8 (-128..127)
COMPACT_LIMITS = {"field_type": (0, 7), "field_id": (-1, 30), "length": (0, 7), "start": (0, 1),
                  "chunk_id": (0, 15), "instr_class": (-128, 127)}
COMPACT_KEYS = ("bytes", "bit_labels", "row_labels", "instr_class", "head_rows", "level")


def compact_records(rec: Mapping[str, np.ndarray], first_window: int = 0) -> dict[str, np.ndarray]:
    """Pack the Stage B arrays of stacked stored records into ``COMPACT_KEYS`` (10.25 KB per
    1,024-byte window instead of 29 KB).

    Every packed value is range-checked against ``COMPACT_LIMITS``; a value that does not fit
    raises ValueError naming the array, the value and the window (``first_window`` + position),
    so a dataset with wider labels fails instead of being truncated. ``expand_records`` inverts it.
    """
    for name, (lo, hi) in COMPACT_LIMITS.items():
        a = rec[name]
        if a.size and (int(a.min()) < lo or int(a.max()) > hi):
            a = a.astype(np.int64)
            bad = np.flatnonzero(((a < lo) | (a > hi)).reshape(len(a), -1).any(axis=1))[0]
            vals = a[bad][(a[bad] < lo) | (a[bad] > hi)]
            raise ValueError(f"{name} value {int(vals[0])} in window {first_window + int(bad)} does "
                             f"not fit the compact label format (range {lo}..{hi})")
    ft = rec["field_type"].astype(np.uint8)
    fid = (rec["field_id"].astype(np.int16) + 1).astype(np.uint8)
    rows = (rec["length"].astype(np.uint8) | (rec["start"].astype(np.uint8) << 3)
            | (rec["chunk_id"].astype(np.uint8) << 4))
    return {
        "bytes": np.ascontiguousarray(rec["bytes"], dtype=np.uint8),
        "bit_labels": ft | (fid << 3),
        "row_labels": rows,
        "instr_class": rec["instr_class"].astype(np.int8),
        "head_rows": np.ascontiguousarray(rec["head_rows"], dtype=np.uint8),
        "level": np.ascontiguousarray(rec["level"], dtype=np.uint8),
    }


def expand_records(c: Mapping[str, np.ndarray],
                   record_format: Mapping[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Stored records (``STAGE_B_KEYS`` plus ``level``) from ``compact_records`` output, in the
    dtypes of ``record_format`` (dataset.json's; default the ``ad-training-windows/1`` dtypes)."""
    def dt(name: str, default: str) -> np.dtype:
        return np.dtype(record_format[name]["dtype"] if record_format else default)

    bl, rl = np.asarray(c["bit_labels"]), np.asarray(c["row_labels"])
    return {
        "bytes": np.asarray(c["bytes"], dtype=dt("bytes", "uint8")),
        "chunk_id": (rl >> 4).astype(dt("chunk_id", "uint8")),
        "field_type": (bl & 7).astype(dt("field_type", "uint8")),
        "field_id": ((bl >> 3).astype(np.int16) - 1).astype(dt("field_id", "int16")),
        "start": ((rl >> 3) & 1).astype(dt("start", "uint8")),
        "length": (rl & 7).astype(dt("length", "uint8")),
        "instr_class": np.asarray(c["instr_class"]).astype(dt("instr_class", "int32")),
        "head_rows": np.asarray(c["head_rows"], dtype=dt("head_rows", "uint8")),
        "level": np.asarray(c["level"], dtype=dt("level", "uint8")),
    }


@dataclass
class CompactSplit:
    """A split's Stage B arrays in packed form (``compact_records``), in RAM or memory-mapped.

    ``batch(indices)`` returns exactly ``make_batch`` of the same windows of the full split.
    ``level`` is always an in-RAM copy (it drives sampling); the other arrays may be read-only
    memory maps, read only for the windows a batch asks for.
    """

    split: str
    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]
    level: np.ndarray
    path: Path | None = None

    def __len__(self) -> int:
        return len(self.level)

    def level_counts(self) -> list[int]:
        return np.bincount(self.level.astype(np.int64), minlength=LEVELS).tolist()

    def nbytes(self) -> int:
        return sum(int(v.nbytes) for v in self.arrays.values())

    def records(self, indices: Sequence[int] | np.ndarray) -> dict[str, np.ndarray]:
        """Stored records (``STAGE_B_KEYS`` plus ``level``) of the given windows."""
        ix = np.asarray(indices, dtype=np.int64)
        return expand_records({k: v[ix] for k, v in self.arrays.items()},
                              self.meta.get("record_format"))

    def batch(self, indices: Sequence[int] | np.ndarray) -> dict[str, torch.Tensor]:
        return to_torch(batch_arrays(self.records(indices)))


def compact_split(windows: WindowSet) -> CompactSplit:
    """An in-RAM CompactSplit of a loaded WindowSet (which must hold ``STAGE_B_KEYS``)."""
    arrays = compact_records(windows.arrays)
    return CompactSplit(windows.split, windows.meta, arrays, arrays["level"].copy())


def _shard_fingerprint(root: Path, split: str, names: Sequence[str]) -> list[list[Any]]:
    out = []
    for name in names:
        st = (root / split / name).stat()
        out.append([name, st.st_size, st.st_mtime_ns])
    return out


def _compact_shard(job: tuple[str, str, int, str, list[str]]) -> None:
    """Worker: pack one shard and write it into the cache's memory maps at its offset."""
    shard_path, tmp_dir, first, _, keys = job
    with np.load(shard_path, allow_pickle=False) as z:
        rec = {k: z[k] for k in keys}
    packed = compact_records(rec, first_window=first)
    n = len(packed["level"])
    for k, v in packed.items():
        mm = np.load(Path(tmp_dir) / f"{k}.npy", mmap_mode="r+")
        mm[first:first + n] = v
        mm.flush()
        del mm


def open_compact_split(directory: str | os.PathLike[str] | None, split: str, cache: Path,
                       shards: Sequence[int] | None = None, workers: int = 8,
                       progress: Any = None) -> CompactSplit:
    """``split`` of a dataset as a memory-mapped CompactSplit, built once under ``cache``.

    The cache lives in ``cache/<split>`` (or ``cache/<split>-shards-<n,...>`` for a subset):
    one ``.npy`` file per ``COMPACT_KEYS`` array plus ``cache.json`` recording the source
    directory, split, shard names, sizes and modification times. A cache that matches is opened
    at once (memory maps; nothing is read until a batch asks for it). A cache built from other
    shards is an error (delete it to rebuild). A missing cache is built by ``workers`` processes,
    one shard at a time each, into a temporary directory that is renamed into place when done.
    ``progress``, if given, is called with a message string.
    """
    import concurrent.futures
    import multiprocessing
    import shutil

    root = resolve_data_dir(directory)
    meta = read_meta(root)
    names = split_shards(root, meta, split)
    if shards is not None:
        try:
            names = [names[i] for i in shards]
        except IndexError:
            raise ValueError(f"split {split!r} has {len(names)} shards; asked for {list(shards)}") from None
    tag = split if shards is None else f"{split}-shards-{','.join(map(str, shards))}"
    target = Path(cache) / tag
    want = {"format": COMPACT_FORMAT, "source": str(root.resolve()), "split": split,
            "shards": _shard_fingerprint(root, split, names), "limits": COMPACT_LIMITS}
    if not (target / "cache.json").is_file():
        fmt = record_format(meta, list(STAGE_B_KEYS) + ["level"])
        # Window counts per shard, from the level arrays (small; nothing else is decompressed).
        counts = []
        for name in names:
            with np.load(root / split / name, allow_pickle=False) as z:
                counts.append(len(z["level"]))
        total = int(sum(counts))
        tmp = Path(cache) / f".{tag}.tmp-{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        probe = compact_records({k: np.zeros((1, *fmt[k]["shape"]), dtype=fmt[k]["dtype"])
                                 for k in fmt})
        for k, v in probe.items():
            np.lib.format.open_memmap(tmp / f"{k}.npy", mode="w+", dtype=v.dtype,
                                      shape=(total, *v.shape[1:])).flush()
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int).tolist()
        jobs = [(str(root / split / name), str(tmp), first, name, list(fmt))
                for name, first in zip(names, starts)]
        try:
            if workers > 1:
                # spawn, not fork: the caller may already run torch threads.
                ctx = multiprocessing.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as pool:
                    for i, _ in enumerate(pool.map(_compact_shard, jobs), 1):
                        if progress and (i % 50 == 0 or i == len(jobs)):
                            progress(f"compact cache {tag}: {i}/{len(jobs)} shards")
            else:
                for i, job in enumerate(jobs, 1):
                    _compact_shard(job)
                    if progress and (i % 50 == 0 or i == len(jobs)):
                        progress(f"compact cache {tag}: {i}/{len(jobs)} shards")
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        (tmp / "cache.json").write_text(json.dumps(dict(want, windows=total), indent=1))
        os.replace(tmp, target)
    got = json.loads((target / "cache.json").read_text())
    if {k: got.get(k) for k in want} != json.loads(json.dumps(want)):
        raise ValueError(f"compact cache {target} was built from other data (source, shards, sizes "
                         f"or times differ from {root}/{split}); delete it to rebuild")
    arrays = {k: np.load(target / f"{k}.npy", mmap_mode="r") for k in COMPACT_KEYS}
    total = int(got["windows"])
    if any(len(v) != total for v in arrays.values()):
        raise ValueError(f"compact cache {target}: arrays do not all hold {total} windows")
    if shards is None and total != int(meta["counts"][split]["windows"]):
        raise ValueError(f"compact cache {target}: {total} windows, dataset.json counts "
                         f"{meta['counts'][split]['windows']}")
    return CompactSplit(split, meta, arrays, np.array(arrays["level"]), target)
