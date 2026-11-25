"""Training windows for the ViT encoder: split loading, model batches, level sampling, checks.

A dataset directory is in ``ad-training-windows/1`` format (``scripts/make_training_data.py``):
``dataset.json`` plus ``<split>/shard-NNNNN.npz``. Record arrays are documented in
``datagen.corpus.windows``. A split is loaded whole into RAM in its stored dtypes, or only the
arrays named in ``keys`` (Stage A needs just ``bytes`` and ``level``; npz members decompress one
key at a time, so the others are never read).

Model batch (``make_batch``), B windows, R = 512 rows, token index 4r + c:

=================  ==================  ====================================================
key                shape, dtype        meaning
=================  ==================  ====================================================
``bits``           B×R×4×4 float32     bit b of patch (r, c) is parcel bit 4c+b; +1 set, -1 clear
``patch_value``    B×R×4 int64         4-bit value of each patch (0..15)
``field_type``     B×R×4×4 int64       per bit, aligned with ``bits``
``field_id``       B×R×4×4 int64       per bit, aligned with ``bits``; -1 for not-code
``start``          B×R int64           1 on instruction start rows
``length``         B×R int64           parcels (1..4) on start rows, else 0
``instr_class``    B×R int64           class on start rows, else -1
``chunk_id``       B×R int64           chunk of each row
``instr_row``      B×R int64           start row of the owning instruction; -1 on not-code and head rows
``cut``            B×R bool            head rows, and every row of an instruction running past its chunk
``level``          B int64             ladder level (sampling and reporting only)
=================  ==================  ====================================================

A row is a 16-bit parcel read little-endian from 2 bytes; the stored per-bit arrays are flat with
index ``16 * row + grid bit`` and column c holds grid bits 4c+3:4c, so a reshape to R×4×4 aligns
them with ``bits``. Head rows are the leading rows of a chunk that belong to an instruction begun
before the chunk (``head_rows`` per chunk). Encoding metadata (``encoding_id``, ``seed``,
``scrambler_level``, ``randomize``, ``image_id``, ``offset``, ``head_rows``) never enters a batch;
``WindowSet.report`` returns it.

Stage B needs every label of a split too large for RAM (37 GB for 1.28M windows). A
``CompactSplit`` packs the arrays ``make_batch`` needs into 10.25 KB per window (field type and
field id in one byte per bit, start, length and chunk in one byte per row, class as int8;
``compact_records``, range-checked) and ``open_compact_split`` keeps it as memory-mapped files
under a cache directory, built once from the shards. Its ``batch`` equals ``make_batch``.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Any, Mapping, Sequence

import numpy as np
import torch

from datagen.corpus.labels import CLASS_NAMES, FT_NOT_CODE
from datagen.corpus.windows import load_shard

__all__ = [
    "COMPACT_FORMAT", "COMPACT_KEYS", "COMPACT_LIMITS", "DATA_ENV", "DATASET_FORMAT", "LEVELS",
    "MODEL_KEYS", "MONITOR_PER_LEVEL", "REPORT_KEYS", "SPLITS", "STAGE_A_KEYS", "STAGE_A_SHARES",
    "STAGE_B_CURRICULUM", "STAGE_B_KEYS", "STAGE_B_STEPS", "CompactSplit", "LevelSampler",
    "WindowSet", "batch_arrays", "check_batch", "compact_records", "compact_split",
    "curriculum_shares", "expand_records", "load_split", "load_windows", "make_batch",
    "monitor_indices", "monitor_sets", "monitor_windows", "open_compact_split", "parse_curriculum",
    "resolve_data_dir", "shares_at", "table_shares", "split_size", "stage_a_inputs", "to_torch", "window_set_from_records",
]

DATA_ENV = "AD_TRAIN_DATA"
DATASET_FORMAT = "ad-training-windows/1"
SPLITS = ("train", "seen", "heldout_encodings", "heldout_programs", "heldout_both")
LEVELS = 5
ROWS = 512
WINDOW_BYTES = 1024
MONITOR_PER_LEVEL = 2000
L0_FALLBACK_SPLIT = "heldout_programs"

MODEL_KEYS = ("bits", "patch_value", "field_type", "field_id", "start", "length", "instr_class",
              "chunk_id", "instr_row", "cut", "level")
STAGE_A_KEYS = ("bytes", "level")
REPORT_KEYS = ("level", "encoding_id", "seed", "scrambler_level", "randomize", "image_id", "offset",
               "head_rows")

# Stage B curriculum (training.md): (first step, end step, L0..L4 shares). Stage A uses the last row.
STAGE_B_CURRICULUM: tuple[tuple[int, int, tuple[float, ...]], ...] = (
    (0, 2_000, (0.50, 0.50, 0.00, 0.00, 0.00)),
    (2_000, 8_000, (0.10, 0.40, 0.50, 0.00, 0.00)),
    (8_000, 14_000, (0.10, 0.20, 0.30, 0.40, 0.00)),
    (14_000, 20_000, (0.10, 0.20, 0.20, 0.25, 0.25)),
)
STAGE_A_SHARES: tuple[float, ...] = STAGE_B_CURRICULUM[-1][2]


def shares_at(step: int) -> tuple[float, ...]:
    """L0..L4 shares of the Stage B curriculum at ``step``; steps past the table keep the last row."""
    if step < 0:
        raise ValueError(f"step {step} < 0")
    for first, end, shares in STAGE_B_CURRICULUM:
        if first <= step < end:
            return shares
    return STAGE_B_CURRICULUM[-1][2]


STAGE_B_STEPS = STAGE_B_CURRICULUM[-1][1]


def curriculum_shares(step: int, total: int = STAGE_B_STEPS) -> tuple[float, ...]:
    """Curriculum shares at 0-based ``step`` of a run of ``total`` steps: the table's step
    ranges stretched to ``total`` (step s reads row floor(s * 20000 / total)); at the default 20,000
    this is ``shares_at(step)``."""
    if total < 1:
        raise ValueError(f"total {total} < 1")
    return shares_at(step * STAGE_B_STEPS // total)


Curriculum = tuple[tuple[int, tuple[float, ...]], ...]


def parse_curriculum(text: str) -> Curriculum:
    """Parse "STEP:L0,L1,L2,L3,L4;STEP:..." into ((first step, shares), ...) with ABSOLUTE step
    boundaries: the first entry must be step 0, steps strictly increase, each entry's shares are
    {LEVELS} non-negative percentages normalised to sum 1. The last entry holds until the end.
    Raises ValueError on any malformed entry."""
    entries = [e.strip() for e in text.split(";") if e.strip()]
    if not entries:
        raise ValueError("empty curriculum")
    out: list[tuple[int, tuple[float, ...]]] = []
    for e in entries:
        head, sep, rest = e.partition(":")
        if not sep:
            raise ValueError(f"entry {e!r}: expected STEP:L0,L1,L2,L3,L4")
        try:
            first = int(head.strip())
            values = tuple(float(x) for x in rest.split(","))
        except ValueError:
            raise ValueError(f"entry {e!r}: expected an integer step and {LEVELS} numbers") from None
        if len(values) != LEVELS or min(values) < 0 or not sum(values) > 0 \
                or not all(math.isfinite(v) for v in values):
            raise ValueError(f"entry {e!r}: need {LEVELS} non-negative shares with a positive sum")
        if out and first <= out[-1][0]:
            raise ValueError(f"entry {e!r}: steps must strictly increase")
        total = sum(values)
        out.append((first, tuple(v / total for v in values)))
    if out[0][0] != 0:
        raise ValueError(f"the first entry must start at step 0, not {out[0][0]}")
    return tuple(out)


def table_shares(table: Curriculum, step: int) -> tuple[float, ...]:
    """Shares of 0-based ``step`` in a ``parse_curriculum`` table: the last entry whose first
    step is <= ``step``."""
    if step < 0:
        raise ValueError(f"step {step} < 0")
    found = table[0][1]
    for first, shares in table:
        if first > step:
            break
        found = shares
    return found


# --------------------------------------------------------------------------- loading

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


def _read_meta(directory: Path) -> dict[str, Any]:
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


def _record_format(meta: dict[str, Any], keys: Sequence[str] | None) -> dict[str, Any]:
    fmt = meta["record_format"]
    if keys is None:
        return fmt
    unknown = [k for k in keys if k not in fmt]
    if unknown:
        raise ValueError(f"unknown record arrays {unknown} (have {sorted(fmt)})")
    return {k: fmt[k] for k in keys}


def _split_shards(root: Path, meta: dict[str, Any], split: str) -> list[str]:
    names = meta["shards"].get(split)
    if names is None:
        raise ValueError(f"split {split!r} not in {root}/dataset.json (have {sorted(meta['shards'])})")
    return names


def split_size(directory: str | os.PathLike[str] | None, split: str) -> int:
    """Windows in ``split`` as dataset.json counts them; ValueError if the split is not listed."""
    root = resolve_data_dir(directory)
    meta = _read_meta(root)
    _split_shards(root, meta, split)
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
    meta = _read_meta(root)
    names = _split_shards(root, meta, split)
    if shards is not None:
        try:
            names = [names[i] for i in shards]
        except IndexError:
            raise ValueError(f"split {split!r} has {len(names)} shards; asked for {list(shards)}") from None
    if keys is not None:
        keys = list(dict.fromkeys(["level", *keys]))
    fmt = _record_format(meta, keys)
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
    meta = _read_meta(root)
    names = _split_shards(root, meta, split)
    keys = list(dict.fromkeys(["level", *keys]))
    fmt = _record_format(meta, keys)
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


# --------------------------------------------------------------------------- compact labels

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
    meta = _read_meta(root)
    names = _split_shards(root, meta, split)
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
        fmt = _record_format(meta, list(STAGE_B_KEYS) + ["level"])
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


# --------------------------------------------------------------------------- batches

def _chunk_geometry(chunk_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: first row of its chunk and one past the chunk's last row (chunk_id nondecreasing)."""
    b, rows = chunk_id.shape
    r = np.arange(rows, dtype=np.int64)
    first = np.ones((b, rows), dtype=bool)
    first[:, 1:] = chunk_id[:, 1:] != chunk_id[:, :-1]
    chunk_first = np.maximum.accumulate(np.where(first, r, 0), axis=1)
    last = np.ones((b, rows), dtype=bool)
    last[:, :-1] = first[:, 1:]
    chunk_end = np.minimum.accumulate(np.where(last, r + 1, rows)[:, ::-1], axis=1)[:, ::-1]
    return chunk_first, chunk_end


def _head_mask(chunk_id: np.ndarray, chunk_first: np.ndarray, head_rows: np.ndarray) -> np.ndarray:
    rows = chunk_id.shape[1]
    heads = np.take_along_axis(head_rows.astype(np.int64), chunk_id, axis=1)
    return (np.arange(rows) - chunk_first) < heads


def _bits01(raw_bytes: np.ndarray) -> np.ndarray:
    """B×R×4×4 uint8 0/1: [b, r, c, k] = parcel bit 4c+k of row r (bytes 2r, 2r+1 little-endian)."""
    b = raw_bytes.shape[0]
    flat = np.unpackbits(raw_bytes, axis=1, bitorder="little")  # byte 2r bits 0..7, then 2r+1
    return flat.reshape(b, -1, 4, 4)


def batch_arrays(rec: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Model batch as numpy arrays from stacked stored records (see the module docstring)."""
    raw = np.ascontiguousarray(rec["bytes"], dtype=np.uint8)
    b = raw.shape[0]
    rows = raw.shape[1] // 2
    bits01 = _bits01(raw)
    chunk_id = rec["chunk_id"].astype(np.int64)
    start = rec["start"].astype(np.int64)
    length = rec["length"].astype(np.int64)
    ftype = rec["field_type"].astype(np.int64).reshape(b, rows, 4, 4)
    fid = rec["field_id"].astype(np.int64).reshape(b, rows, 4, 4)
    chunk_first, chunk_end = _chunk_geometry(chunk_id)
    head = _head_mask(chunk_id, chunk_first, rec["head_rows"])
    code = (ftype != FT_NOT_CODE).reshape(b, rows, 16).any(axis=2)
    r = np.arange(rows, dtype=np.int64)
    last = np.maximum.accumulate(np.where((start == 1) & ~head, r, -1), axis=1)
    owner_len = np.take_along_axis(length, np.maximum(last, 0), axis=1)
    owned = (last >= chunk_first) & (r < last + owner_len) & code & ~head
    instr_row = np.where(owned, last, -1)
    cut = head | (owned & (last + owner_len > chunk_end))
    weights = np.array([1, 2, 4, 8], dtype=np.int64)
    return {
        "bits": bits01.astype(np.float32) * 2 - 1,
        "patch_value": (bits01.astype(np.int64) * weights).sum(axis=3),
        "field_type": ftype,
        "field_id": fid,
        "start": start,
        "length": length,
        "instr_class": rec["instr_class"].astype(np.int64),
        "chunk_id": chunk_id,
        "instr_row": instr_row,
        "cut": cut,
        "level": rec["level"].astype(np.int64),
    }


def to_torch(arrays: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()}


def make_batch(windows: WindowSet, indices: Sequence[int] | np.ndarray) -> dict[str, torch.Tensor]:
    """Model batch (CPU tensors) of the given windows; keys and shapes in the module docstring."""
    return to_torch(batch_arrays(windows.records(indices)))


def stage_a_inputs(raw_bytes: torch.Tensor) -> dict[str, torch.Tensor]:
    """``bits`` and ``patch_value``, equal to ``make_batch``'s, from B x (2R) uint8 window bytes.

    Runs on the tensor's device, so a training loop can keep only the raw bytes (1 KB per
    window) in host memory and unpack on the GPU. Byte 2r holds parcel bits 0..7 of row r and
    byte 2r+1 bits 8..15, the order of ``np.unpackbits(bitorder="little")`` in ``_bits01``.
    """
    b = raw_bytes.shape[0]
    shifts = torch.arange(8, device=raw_bytes.device, dtype=torch.uint8)
    bits01 = ((raw_bytes[..., None] >> shifts) & 1).reshape(b, -1, 4, 4)
    weights = torch.tensor([1, 2, 4, 8], device=raw_bytes.device, dtype=torch.int64)
    return {"bits": bits01.float() * 2 - 1, "patch_value": (bits01.long() * weights).sum(dim=3)}


# --------------------------------------------------------------------------- sampling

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


# --------------------------------------------------------------------------- monitoring sets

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


# --------------------------------------------------------------------------- checks

def _np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def check_batch(batch: Mapping[str, Any], raw_bytes: Any, head_rows: Any,
                ids: Sequence[Any] | None = None) -> list[str]:
    """Violations of the data contract in one batch (empty list when clean).

    ``raw_bytes`` (B×1024) and ``head_rows`` (B×K) are the windows' stored arrays; ``ids`` names
    the windows in messages (default 0..B-1). Checks, at most one message per window and check:

    - ``bits`` are ±1 and re-pack to ``raw_bytes``; ``patch_value`` matches ``bits``;
    - tiling under the cut rule: within a chunk, head rows are code rows with no start, length or
      class, and every later code row is covered by exactly one instruction (start rows with
      length 1..4 and a class, interior rows with start 0, length 0, class -1); an instruction may
      run past its chunk's end; not-code rows carry no labels and are covered by none;
      ``instr_row`` and ``cut`` equal what that tiling implies;
    - ``field_id == -1`` exactly where ``field_type == 4``; no row mixes code and not-code bits;
    - within one instruction, bits sharing a ``field_id`` share a ``field_type``.
    """
    bits = _np(batch["bits"])
    b, rows = bits.shape[:2]
    raw = _np(raw_bytes).astype(np.uint8).reshape(b, -1)
    heads = _np(head_rows).astype(np.int64).reshape(b, -1)
    names = list(range(b)) if ids is None else list(ids)
    out: list[str] = []

    def report(mask: np.ndarray, what: str) -> None:
        mask = mask.reshape(b, -1)
        for w in np.flatnonzero(mask.any(axis=1)):
            hits = np.flatnonzero(mask[w])
            out.append(f"window {names[w]}: {what} ({len(hits)} at {hits[:4].tolist()})")

    # (a) bits and bytes.
    report(np.abs(bits) != 1, "bit value not +1/-1")
    bits01 = (bits > 0).astype(np.uint8)
    repacked = np.packbits(bits01.reshape(b, -1), axis=1, bitorder="little")
    report(repacked != raw, "re-packed bits differ from bytes at byte")
    value = (bits01.astype(np.int64) * np.array([1, 2, 4, 8])).sum(axis=3)
    report(_np(batch["patch_value"]) != value, "patch_value disagrees with bits at token")

    # (c) not-code bits.
    ftype = _np(batch["field_type"]).astype(np.int64).reshape(b, rows, 16)
    fid = _np(batch["field_id"]).astype(np.int64).reshape(b, rows, 16)
    nc = ftype == FT_NOT_CODE
    report((fid == -1) != nc, "field_id -1 does not coincide with field_type 4 at bit")
    report((fid < -1) | (ftype < 0) | (ftype > FT_NOT_CODE), "field_type or field_id out of range at bit")
    code = ~nc.all(axis=2)
    report(nc.any(axis=2) & code, "row mixes code and not-code bits at row")

    # (b) tiling under the cut rule.
    chunk_id = _np(batch["chunk_id"]).astype(np.int64)
    start = _np(batch["start"]).astype(np.int64)
    length = _np(batch["length"]).astype(np.int64)
    klass = _np(batch["instr_class"]).astype(np.int64)
    bad_chunks = (chunk_id[:, 0] != 0) | ((np.diff(chunk_id, axis=1) < 0) | (np.diff(chunk_id, axis=1) > 1)).any(axis=1)
    bad_chunks |= chunk_id[:, -1] >= heads.shape[1]
    report(bad_chunks[:, None], "chunk_id is not 0..k-1 nondecreasing in steps of 1")
    chunk_id = np.where(bad_chunks[:, None], 0, chunk_id)
    report(heads > 3, "head_rows > 3 in chunk")
    chunk_first, chunk_end = _chunk_geometry(chunk_id)
    head = _head_mask(chunk_id, chunk_first, heads)
    is_start = start == 1
    report((start != 0) & ~is_start, "start not 0/1 at row")
    report(is_start & ((length < 1) | (length > 4) | (klass < 0) | (klass >= len(CLASS_NAMES))),
           "start row with length outside 1..4 or class out of range at row")
    report(~is_start & ((length != 0) | (klass != -1)), "non-start row carries length or class at row")
    report(head & (~code | is_start), "head row is not a non-start code row at row")
    # Coverage by difference arrays: count of covering starts, and sum of (start row + 1).
    sb, sr = np.nonzero(is_start & (length > 0))
    end = np.minimum(sr + length[sb, sr], chunk_end[sb, sr])
    n = b * (rows + 1)
    lo, hi = sb * (rows + 1) + sr, sb * (rows + 1) + end
    diff = np.bincount(lo, minlength=n) - np.bincount(hi, minlength=n)
    wdiff = np.bincount(lo, weights=sr + 1, minlength=n) - np.bincount(hi, weights=sr + 1, minlength=n)
    cover = np.cumsum(diff.reshape(b, rows + 1), axis=1)[:, :rows]
    owner = np.rint(np.cumsum(wdiff.reshape(b, rows + 1), axis=1)[:, :rows]).astype(np.int64) - 1
    report(head & (cover != 0), "head row covered by an instruction of its own chunk at row")
    report(code & ~head & (cover == 0), "gap: code row covered by no instruction at row")
    report(cover > 1, "overlap: row covered by several instructions at row")
    report(~code & (cover != 0), "not-code row inside an instruction at row")
    want_row = np.where(code & ~head & (cover == 1), owner, -1)
    report(_np(batch["instr_row"]).astype(np.int64) != want_row, "instr_row disagrees with the tiling at row")
    owner_len = np.take_along_axis(length, np.maximum(want_row, 0), axis=1)
    want_cut = head | ((want_row >= 0) & (want_row + owner_len > chunk_end))
    report(_np(batch["cut"]).astype(bool) != want_cut, "cut disagrees with the tiling at row")

    # (d) one field type per (instruction, field_id). Head rows of a chunk form one instruction.
    ikey = np.where(want_row >= 0, want_row, np.where(head, rows + chunk_id, -1))
    keyed = (ikey >= 0)[:, :, None] & ~nc
    bw, br, bk = np.nonzero(keyed)
    if len(bw):
        group = (bw * (2 * rows) + ikey[bw, br]) * 65536 + (fid[bw, br, bk] & 0xFFFF)
        combo = np.unique(group * 8 + ftype[bw, br, bk])
        g = combo >> 3
        mixed = g[1:][g[1:] == g[:-1]]
        if len(mixed):
            mixed_w = (mixed >> 16) // (2 * rows)
            mixed_mask = np.zeros((b, 1), dtype=bool)
            mixed_mask[np.unique(mixed_w), 0] = True
            report(mixed_mask, "a field_id within one instruction mixes field types")
    return out
