"""Window sampling, record assembly, deterministic shard IO and record verification.

A window is ``window_bytes`` of one image under one encoding, built from 1..K chunks. Each chunk
is a contiguous, ``align``-aligned slice of the OUTPUT image whose size is a multiple of
``align``; ``chunk_id`` names the chunk of every row. Labels are copied from the whole-image
arrays (``labels.ImageLabels``), so an instruction cut by a chunk edge keeps its true bit
labels: one that began before the chunk has no start row in it (those leading rows are counted
in ``head_rows``), one that runs past the chunk end keeps its start row and true length.

Record arrays (one record = one window; ``W`` bytes, ``R = W / 2`` rows, ``K`` max chunks):

==================  ========  ============  =================================================
name                dtype     shape         meaning
==================  ========  ============  =================================================
``bytes``           uint8     [W]           window bytes
``chunk_id``        uint8     [R]           chunk of each row (0..k-1, nondecreasing)
``level``           uint8     []            design ladder level 0..4 (L0..L4)
``field_type``      uint8     [8W]          per bit, flat index 16*row + grid bit
``field_id``        int16     [8W]          per bit, -1 for not-code
``start``           uint8     [R]           1 on instruction start rows
``length``          uint8     [R]           parcels (1..4) on start rows, else 0
``instr_class``     int32     [R]           spec index on start rows, else -1
``head_rows``       uint8     [K]           per chunk: leading rows of an earlier instruction
``offset``          int64     [K]           per chunk: output byte offset, -1 if unused
``seed``            int32     []            scrambler seed, -1 for identity
``scrambler_level`` int8      []            scrambler --level, -1 for identity
``randomize``       bool      []            scrambler --randomize
``image_id``        int32     []            index into dataset.json ``images``
``encoding_id``     int32     []            index into dataset.json ``encodings``
==================  ========  ============  =================================================
"""
from __future__ import annotations

import heapq
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .labels import CLASS_NAMES, FT_NOT_CODE, ImageLabels, LoadedImage, merge_intervals

__all__ = [
    "Chunk", "RECORD_FIELDS", "ShardWriter", "WindowSampler", "assemble_record", "load_shard",
    "verify_record", "write_npz",
]

ORIGIN_MAX_SHARE = 0.5  # a window is skipped when more than this share of its code rows is excluded-origin
DISJOINT_PATIENCE = 64  # sample_disjoint: consecutive rejected random draws before the fill phase


def RECORD_FIELDS(window_bytes: int, max_chunks: int) -> dict[str, tuple[Any, tuple[int, ...]]]:
    rows = window_bytes // 2
    return {
        "bytes": (np.uint8, (window_bytes,)),
        "chunk_id": (np.uint8, (rows,)),
        "level": (np.uint8, ()),
        "field_type": (np.uint8, (window_bytes * 8,)),
        "field_id": (np.int16, (window_bytes * 8,)),
        "start": (np.uint8, (rows,)),
        "length": (np.uint8, (rows,)),
        "instr_class": (np.int32, (rows,)),
        "head_rows": (np.uint8, (max_chunks,)),
        "offset": (np.int64, (max_chunks,)),
        "seed": (np.int32, ()),
        "scrambler_level": (np.int8, ()),
        "randomize": (np.bool_, ()),
        "image_id": (np.int32, ()),
        "encoding_id": (np.int32, ()),
    }


@dataclass(frozen=True)
class Chunk:
    offset: int
    size: int


def _interval_prefix(n: int, intervals: Iterable[tuple[int, int]]) -> np.ndarray:
    """Prefix sums (length n+1) of a byte mask built from half-open intervals."""
    mark = np.zeros(n + 1, dtype=np.int64)
    for a, b in intervals:
        a, b = max(0, a), min(n, b)
        if a < b:
            mark[a] += 1
            mark[b] -= 1
    covered = (np.cumsum(mark[:-1]) > 0).astype(np.int64)
    return np.concatenate(([0], np.cumsum(covered)))


class WindowSampler:
    """Chooses windows of one labeled image subject to exclusion and content filters.

    Args:
        labels: Whole-image labels in output coordinates (only ``data``, ``rows`` and
            ``code_rows`` are read, so a ``labels.CodeRows`` will do).
        excluded: Output byte intervals no chunk may overlap.
        origin_excluded: Output byte intervals from regions of an excluded origin.
        window_bytes, align: Window size and chunk alignment (both multiples of 2).
        min_code_frac: Minimum share of window rows that are code.
        labeled_excluded: Further output byte intervals under a reason label (e.g. plan-time
            deduplication). They join ``origin_excluded`` in one share test: a window is skipped
            when more than ``ORIGIN_MAX_SHARE`` of its code rows lie in any of these intervals.
            The skip is counted under the label (``excluded_origin`` for ``origin_excluded``)
            that covers the most of the window's code rows, the first label on a tie.
    """

    def __init__(self, labels: ImageLabels, *, excluded: Sequence[tuple[int, int]],
                 origin_excluded: Sequence[tuple[int, int]], window_bytes: int, align: int,
                 min_code_frac: float, labeled_excluded: Mapping[str, Sequence[tuple[int, int]]] | None = None):
        self.labels = labels
        self.size = len(labels.data)
        self.window_bytes = window_bytes
        self.align = align
        self.min_code_frac = min_code_frac
        if self._native_tables(labels, excluded, origin_excluded, labeled_excluded):
            return
        self._blocked = _interval_prefix(self.size, merge_intervals(excluded))
        code = labels.code_rows.astype(np.int64)
        groups = {"excluded_origin": list(origin_excluded)}
        for label, intervals in (labeled_excluded or {}).items():
            if label in groups:
                raise ValueError(f"duplicate exclusion label {label!r}")
            groups[label] = list(intervals)
        self.labels_excluded = list(groups)
        masks = {label: self._row_mask(intervals) for label, intervals in groups.items()}
        union = np.maximum.reduce(list(masks.values()))
        self._code = np.concatenate(([0], np.cumsum(code)))
        self._origin_code = np.concatenate(([0], np.cumsum(code * union)))
        self._label_code = ({label: np.concatenate(([0], np.cumsum(code * m))) for label, m in masks.items()}
                            if len(masks) > 1 else {"excluded_origin": self._origin_code})
        self._candidates: dict[int, np.ndarray] = {}
        # Eligible code: code rows with no excluded byte and outside every share-test interval.
        row_blocked = np.zeros(labels.rows * 2, dtype=np.int64)
        row_blocked[:self.size] = np.diff(self._blocked)
        row_blocked = row_blocked.reshape(labels.rows, 2).max(axis=1) if labels.rows else row_blocked[:0]
        eligible = code * (1 - union) * (1 - row_blocked)
        self._eligible = np.concatenate(([0], np.cumsum(eligible)))
        self.eligible_bytes = 2 * int(self._eligible[-1])

    def _native_tables(self, labels: ImageLabels, excluded: Sequence[tuple[int, int]],
                       origin_excluded: Sequence[tuple[int, int]],
                       labeled_excluded: Mapping[str, Sequence[tuple[int, int]]] | None) -> bool:
        """The rest of ``__init__`` through the native scrambler extension, or False (nothing set).

        Runs the same Python steps as ``__init__`` in the same order (so errors are the same)
        and hands the array work to ``_native.sampler_tables``, which fills exactly the arrays
        the numpy code computes or declines.
        """
        from harness.scrambler import backend
        native = backend.engine()
        if native is None or not self.size:
            return False
        if not (isinstance(excluded, (list, tuple)) and isinstance(origin_excluded, (list, tuple))
                and (labeled_excluded is None or (type(labeled_excluded) is dict and all(
                    isinstance(v, (list, tuple)) for v in labeled_excluded.values())))):
            backend.note_fallback()  # e.g. iterators, which the numpy path must consume itself
            return False
        merged = merge_intervals(excluded)
        code_rows = labels.code_rows
        if not (isinstance(code_rows, np.ndarray) and code_rows.dtype == np.bool_ and code_rows.ndim == 1):
            backend.note_fallback()
            return False
        groups = {"excluded_origin": list(origin_excluded)}
        for label, intervals in (labeled_excluded or {}).items():
            if label in groups:
                raise ValueError(f"duplicate exclusion label {label!r}")
            groups[label] = list(intervals)
        merged_groups = [merge_intervals(intervals) for intervals in groups.values()]
        rows = len(code_rows)
        blocked = np.empty(self.size + 1, dtype=np.int64)
        code, origin, eligible = (np.empty(rows + 1, dtype=np.int64) for _ in range(3))
        per_label = [np.empty(rows + 1, dtype=np.int64) for _ in groups] if len(groups) > 1 else None
        if not native.sampler_tables(self.size, np.ascontiguousarray(code_rows), merged, merged_groups,
                                     blocked, code, origin, per_label, eligible):
            backend.note_fallback()
            return False
        self._blocked = blocked
        self.labels_excluded = list(groups)
        self._code = code
        self._origin_code = origin
        self._label_code = (dict(zip(groups, per_label)) if per_label is not None
                            else {"excluded_origin": self._origin_code})
        self._candidates = {}
        self._eligible = eligible
        self.eligible_bytes = 2 * int(self._eligible[-1])
        return True

    def _native_random_phase(self, rng: np.random.Generator, starts: np.ndarray, lengths: np.ndarray, limit: Any,
                             patience: int, kmax: int, wu: int, stats: dict[str, int]) -> list[list[Chunk]] | None:
        """The random phase of ``sample_disjoint`` through the native scrambler extension.

        The extension draws through ``rng``'s own methods, with the arguments and in the order
        of the loop in ``sample_disjoint``, and runs ``_pick`` / ``_cut`` / ``window_ok`` in C++.
        Returns the windows (and counts the rejections into ``stats``), or None, before any
        draw, when the native backend is off or declines: the Python loop then runs.
        """
        from harness.scrambler import backend
        native = backend.engine()
        if native is None or type(rng) is not np.random.Generator:
            return None
        if not (isinstance(limit, int) and 0 <= limit < 1 << 62 or limit == np.inf) or not all(
                isinstance(v, int) and -1 << 62 < v < 1 << 62
                for v in (patience, kmax, wu, self.align, self.window_bytes)):
            backend.note_fallback()
            return None
        result = native.disjoint_random_phase(
            rng, starts, lengths, -1 if limit == np.inf else limit, patience, kmax, wu, self.align,
            np.arange(1, wu) if kmax > 1 else None, self._code, self._origin_code,
            list(self._label_code.values()), self.min_code_frac, self.window_bytes // 2, ORIGIN_MAX_SHARE)
        if result is None:
            backend.note_fallback()
            return None
        windows, no_position, low_code, rejected = result
        stats["no_position"] += no_position
        stats["low_code"] += low_code
        for label, count in zip(self._label_code, rejected):
            stats[label] += count
        return [[Chunk(offset, size) for offset, size in chunks] for chunks in windows]

    def _row_mask(self, intervals: Sequence[tuple[int, int]]) -> np.ndarray:
        """1 on rows with any byte inside ``intervals``."""
        rows = self.labels.rows
        if not self.size:
            return np.zeros(rows, dtype=np.int64)
        covered = np.diff(_interval_prefix(self.size, merge_intervals(intervals)))
        padded = np.zeros(rows * 2, dtype=np.int64)
        padded[:self.size] = covered
        return padded.reshape(rows, 2).max(axis=1)

    def _rows(self, prefix: np.ndarray, offset: np.ndarray | int, size: int):
        return prefix[(offset + size) // 2] - prefix[offset // 2]

    def candidates(self, size: int) -> np.ndarray:
        """Aligned chunk offsets of ``size`` bytes that avoid every excluded byte."""
        cached = self._candidates.get(size)
        if cached is None:
            if size > self.size:
                cached = np.zeros(0, dtype=np.int64)
            else:
                offs = np.arange(0, self.size - size + 1, self.align, dtype=np.int64)
                cached = offs[(self._blocked[offs + size] - self._blocked[offs]) == 0]
            self._candidates[size] = cached
        return cached

    def window_ok(self, chunks: Sequence[Chunk]) -> tuple[bool, str]:
        code = sum(int(self._rows(self._code, c.offset, c.size)) for c in chunks)
        origin = sum(int(self._rows(self._origin_code, c.offset, c.size)) for c in chunks)
        if code < self.min_code_frac * (self.window_bytes // 2):
            return False, "low_code"
        if code and origin > ORIGIN_MAX_SHARE * code:
            if len(self._label_code) == 1:
                return False, "excluded_origin"
            shares = {label: sum(int(self._rows(prefix, c.offset, c.size)) for c in chunks)
                      for label, prefix in self._label_code.items()}
            return False, max(shares, key=lambda label: shares[label])  # first label wins a tie
        return True, ""

    def _single_ok(self, offs: np.ndarray) -> np.ndarray:
        size = self.window_bytes
        code = self._rows(self._code, offs, size)
        origin = self._rows(self._origin_code, offs, size)
        return (code >= self.min_code_frac * (size // 2)) & ~((code > 0) & (origin > ORIGIN_MAX_SHARE * code))

    def stride(self, stride: int) -> tuple[list[list[Chunk]], dict[str, int]]:
        """Single-chunk windows at offsets 0, stride, 2*stride, ...; filtered windows are skipped."""
        stats = {"excluded_range": 0, "low_code": 0, "excluded_origin": 0,
                 **{label: 0 for label in self.labels_excluded}}
        out = []
        size = self.window_bytes
        for off in range(0, self.size - size + 1, stride):
            if self._blocked[off + size] - self._blocked[off]:
                stats["excluded_range"] += 1
                continue
            chunks = [Chunk(off, size)]
            ok, reason = self.window_ok(chunks)
            if not ok:
                stats[reason] += 1
                continue
            out.append(chunks)
        return out, stats

    def sample(self, rng: np.random.Generator, count: int, max_chunks: int,
               max_attempts: int | None = None) -> tuple[list[list[Chunk]], dict[str, int]]:
        """Draw up to ``count`` distinct windows of 1..max_chunks chunks."""
        stats = {"no_position": 0, "low_code": 0, "excluded_origin": 0, "duplicate": 0,
                 **{label: 0 for label in self.labels_excluded}}
        units = self.window_bytes // self.align
        attempts = max_attempts if max_attempts is not None else 20 * count
        seen: set[tuple[Chunk, ...]] = set()
        out: list[list[Chunk]] = []
        single = self.candidates(self.window_bytes)
        single = single[self._single_ok(single)] if len(single) else single
        for _ in range(attempts):
            if len(out) >= count:
                break
            k = int(rng.integers(1, min(max_chunks, units) + 1))
            if k == 1:
                if not len(single):
                    stats["no_position"] += 1
                    continue
                chunks = [Chunk(int(single[rng.integers(len(single))]), self.window_bytes)]
            else:
                cuts = np.sort(rng.choice(np.arange(1, units), size=k - 1, replace=False))
                bounds = np.concatenate(([0], cuts, [units])) * self.align
                chunks = []
                for size in np.diff(bounds):
                    cand = self.candidates(int(size))
                    if not len(cand):
                        break
                    chunks.append(Chunk(int(cand[rng.integers(len(cand))]), int(size)))
                if len(chunks) != k:
                    stats["no_position"] += 1
                    continue
                ok, reason = self.window_ok(chunks)
                if not ok:
                    stats[reason] += 1
                    continue
            key = tuple(chunks)
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            out.append(chunks)
        return out, stats

    def sample_disjoint(self, rng: np.random.Generator, count: int | None, max_chunks: int,
                        patience: int = DISJOINT_PATIENCE) -> tuple[list[list[Chunk]], dict[str, int]]:
        """Up to ``count`` windows (None: as many as fit) of which no two share a byte.

        Chunks avoid excluded bytes and every byte an earlier chunk (of this window or an
        earlier one) took. The sequence is fixed by the generator's state alone: ``count`` only
        says where to stop, so a call with a smaller count returns a prefix of a larger one.

        1. Random phase, like ``sample``: k in 1..max_chunks, random cut sizes, each chunk at a
           uniformly drawn free position; the window is kept when it passes ``window_ok``. The
           phase ends after ``patience`` consecutive rejected draws (or at ``count``).
        2. Fill phase (deterministic), when more windows are wanted: single-chunk windows
           greedily left to right through the free space (the most equal-sized windows that
           fit), then, with max_chunks > 1, windows packed from the remaining free fragments
           that hold code, largest first, up to max_chunks pieces each. A packed window that
           fails ``window_ok`` gives up its fragment of least eligible-code density and the
           others go back to the pool.

        The number produced is ``len(windows)``; fewer than ``count`` means the image is full.
        Stats count rejected draws (random phase) and rejected packs (``fill_rejected``).
        """
        stats = {"no_position": 0, "low_code": 0, "excluded_origin": 0, "fill_rejected": 0,
                 **{label: 0 for label in self.labels_excluded}}
        limit = np.inf if count is None else count
        out: list[list[Chunk]] = []
        a = self.align
        n = self.size // a
        wu = self.window_bytes // a
        if limit <= 0 or n < 1:
            return out, stats
        unit_edges = np.arange(n + 1, dtype=np.int64) * a
        blocked_u = np.diff(self._blocked[unit_edges]) > 0
        used = np.zeros(n, dtype=bool)
        starts, lengths = _runs(~blocked_u)
        kmax = min(max_chunks, wu)
        fails = 0
        drawn = self._native_random_phase(rng, starts, lengths, limit, patience, kmax, wu, stats)
        for chunks in drawn or ():
            for c in chunks:
                used[c.offset // a:(c.offset + c.size) // a] = True
            out.append(chunks)
        while drawn is None and len(out) < limit and fails < patience and len(starts):
            k = int(rng.integers(1, kmax + 1))
            if k == 1:
                sizes = [wu]
            else:
                cuts = np.sort(rng.choice(np.arange(1, wu), size=k - 1, replace=False))
                sizes = np.diff(np.concatenate(([0], cuts, [wu]))).tolist()
            s2, l2 = starts, lengths
            chunks = []
            for size in sizes:
                pos = _pick(rng, s2, l2, int(size))
                if pos is None:
                    break
                s2, l2 = _cut(s2, l2, pos, int(size))
                chunks.append(Chunk(pos * a, int(size) * a))
            if len(chunks) != k:
                stats["no_position"] += 1
                fails += 1
                continue
            ok, reason = self.window_ok(chunks)
            if not ok:
                stats[reason] += 1
                fails += 1
                continue
            fails = 0
            starts, lengths = s2, l2
            for c in chunks:
                used[c.offset // a:(c.offset + c.size) // a] = True
            out.append(chunks)
        if len(out) >= limit:
            return out, stats

        # Fill phase 1: greedy single-chunk windows (earliest fitting offset first).
        free = ~(used | blocked_u)
        if n >= wu:
            fp = np.concatenate(([0], np.cumsum(free, dtype=np.int64)))
            offs = np.flatnonzero(fp[wu:] - fp[:-wu] == wu)
            if len(offs):
                offs = offs[self._single_ok(offs * a)]
            pos = 0
            while len(out) < limit:
                j = int(np.searchsorted(offs, pos))
                if j == len(offs):
                    break
                u = int(offs[j])
                out.append([Chunk(u * a, wu * a)])
                used[u:u + wu] = True
                pos = u + wu
        if len(out) >= limit or kmax < 2:
            return out, stats

        # Fill phase 2: pack free fragments that hold code, largest first.
        fs, fl = _runs(~(used | blocked_u))
        if len(fs):
            code = self._rows(self._code, fs * a, fl * a)
            fs, fl = fs[code > 0], fl[code > 0]
        heap = [(-int(length), int(start)) for start, length in zip(fs, fl)]
        heapq.heapify(heap)
        while len(out) < limit and heap:
            need, popped, pieces, rest = wu, [], [], None
            while need and heap and len(pieces) < kmax:
                neg, start = heapq.heappop(heap)
                popped.append((neg, start))
                take = min(-neg, need)
                pieces.append(Chunk(start * a, take * a))
                need -= take
                if -neg > take:
                    rest = (neg + take, start + take)
            if need:
                break  # the kmax largest fragments left are shorter than a window
            ok, _ = self.window_ok(pieces)
            if ok:
                out.append(pieces)
                if rest is not None:
                    heapq.heappush(heap, rest)
                continue
            stats["fill_rejected"] += 1
            density = [(int(self._rows(self._eligible, s * a, -neg * a)) / -neg, s) for neg, s in popped]
            worst = min(density)[1]
            for item in popped:
                if item[1] != worst:
                    heapq.heappush(heap, item)
        return out, stats



def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Starts and lengths of the runs of True in ``mask``."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return edges[::2].astype(np.int64), (edges[1::2] - edges[::2]).astype(np.int64)


def _pick(rng: np.random.Generator, starts: np.ndarray, lengths: np.ndarray, size: int) -> int | None:
    """A uniformly drawn start of ``size`` free units inside one run, or None if none fits."""
    if not len(starts):
        return None
    weights = np.maximum(lengths - size + 1, 0)
    cum = np.cumsum(weights)
    total = int(cum[-1])
    if total == 0:
        return None
    r = int(rng.integers(total))
    i = int(np.searchsorted(cum, r, side="right"))
    return int(starts[i]) + r - int(cum[i] - weights[i])


def _cut(starts: np.ndarray, lengths: np.ndarray, pos: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Remove units [pos, pos + size) (inside one run) from the run list."""
    i = int(np.searchsorted(starts, pos, side="right")) - 1
    s, length = int(starts[i]), int(lengths[i])
    new_s, new_l = [], []
    if pos > s:
        new_s.append(s)
        new_l.append(pos - s)
    if s + length > pos + size:
        new_s.append(pos + size)
        new_l.append(s + length - pos - size)
    return (np.concatenate((starts[:i], np.asarray(new_s, dtype=np.int64), starts[i + 1:])),
            np.concatenate((lengths[:i], np.asarray(new_l, dtype=np.int64), lengths[i + 1:])))


def head_rows(labels: ImageLabels, chunk: Chunk) -> int:
    """Leading rows of ``chunk`` that belong to an instruction started before it."""
    r0 = chunk.offset // 2
    count = 0
    while count < chunk.size // 2:
        cover = labels.cover[r0 + count]
        if cover < 0 or cover >= r0:
            break
        count += 1
    return count


def assemble_record(labels: ImageLabels, chunks: Sequence[Chunk], *, max_chunks: int,
                    meta: dict[str, int | bool]) -> dict[str, np.ndarray]:
    """Concatenate chunk slices of the whole-image labels into one window record."""
    if not 1 <= len(chunks) <= max_chunks:
        raise ValueError(f"window has {len(chunks)} chunks; allowed 1..{max_chunks}")
    parts: dict[str, list[np.ndarray]] = {k: [] for k in
                                          ("bytes", "chunk_id", "field_type", "field_id", "start",
                                           "length", "instr_class")}
    heads = np.zeros(max_chunks, dtype=np.uint8)
    offsets = np.full(max_chunks, -1, dtype=np.int64)
    data = np.frombuffer(labels.data, dtype=np.uint8)
    for index, chunk in enumerate(chunks):
        r0, r1 = chunk.offset // 2, (chunk.offset + chunk.size) // 2
        parts["bytes"].append(data[chunk.offset:chunk.offset + chunk.size])
        parts["chunk_id"].append(np.full(r1 - r0, index, dtype=np.uint8))
        parts["field_type"].append(labels.field_type[16 * r0:16 * r1])
        parts["field_id"].append(labels.field_id[16 * r0:16 * r1])
        parts["start"].append(labels.start[r0:r1])
        parts["length"].append(labels.length[r0:r1])
        parts["instr_class"].append(labels.instr_class[r0:r1])
        heads[index] = head_rows(labels, chunk)
        offsets[index] = chunk.offset
    record = {k: np.concatenate(v) for k, v in parts.items()}
    record["head_rows"] = heads
    record["offset"] = offsets
    fields = RECORD_FIELDS(len(record["bytes"]), max_chunks)
    for name in ("level", "seed", "scrambler_level", "randomize", "image_id", "encoding_id"):
        record[name] = np.asarray(meta[name], dtype=fields[name][0])
    return record


# --------------------------------------------------------------------------- shard IO

def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write an ``np.load``-compatible .npz with fixed zip metadata (byte-reproducible)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            payload = io.BytesIO()
            np.lib.format.write_array(payload, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, payload.getvalue(), compresslevel=6)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(buffer.getvalue())
    tmp.replace(path)


def load_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class ShardWriter:
    """Buffers records of one split and writes ``shard-NNNNN.npz`` files of ``shard_size``."""

    def __init__(self, directory: Path, shard_size: int, window_bytes: int, max_chunks: int):
        self.directory = Path(directory)
        self.shard_size = shard_size
        self.fields = RECORD_FIELDS(window_bytes, max_chunks)
        self.buffer: list[dict[str, np.ndarray]] = []
        self.shards: list[str] = []
        self.count = 0

    def add(self, record: dict[str, np.ndarray]) -> None:
        self.buffer.append(record)
        self.count += 1
        if len(self.buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for name, (dtype, shape) in self.fields.items():
            stacked = np.stack([np.asarray(r[name], dtype=dtype) for r in self.buffer])
            if stacked.shape[1:] != shape:
                raise ValueError(f"{name}: record shape {stacked.shape[1:]} != {shape}")
            arrays[name] = stacked
        name = f"shard-{len(self.shards):05d}.npz"
        write_npz(self.directory / name, arrays)
        self.shards.append(name)
        self.buffer = []


# --------------------------------------------------------------------------- verification

def verify_record(record: dict[str, np.ndarray], *, window_bytes: int, align: int, max_chunks: int,
                  encoding_meta: dict[str, Any], image: LoadedImage) -> list[str]:
    """Check one record against training.md's invariants (adapted for cut instructions).

    ``encoding_meta`` holds the record's encoding row from dataset.json (``level``, ``seed``,
    ``scrambler_level``, ``randomize``); ``image`` is the record's image under that encoding.
    The decode/encode checks use the scrambler codec, independently of the label tables'
    construction; the per-bit labels of every visible instruction are then compared with the
    table of the spec the codec decoded.
    """
    errors: list[str] = []

    def err(msg: str) -> None:
        if len(errors) < 20:
            errors.append(msg)

    rows = window_bytes // 2
    for name, (dtype, shape) in RECORD_FIELDS(window_bytes, max_chunks).items():
        value = record[name]
        if value.dtype != np.dtype(dtype) or value.shape != shape:
            err(f"{name}: dtype/shape {value.dtype}{value.shape} != {np.dtype(dtype)}{shape}")
    if errors:
        return errors
    # One encoding per window: record scalars must equal the encoding's row.
    expected = {"level": encoding_meta["level"], "seed": encoding_meta["seed"],
                "scrambler_level": encoding_meta["scrambler_level"],
                "randomize": encoding_meta["randomize"]}
    for name, want in expected.items():
        if record[name].item() != want:
            err(f"{name}={record[name].item()} disagrees with encoding {encoding_meta['dir']} ({want})")
    chunk_id = record["chunk_id"].astype(np.int64)
    if chunk_id[0] != 0 or (np.diff(chunk_id) < 0).any() or (np.diff(chunk_id) > 1).any():
        err("chunk_id is not 0..k-1 nondecreasing in steps of 1")
        return errors
    k = int(chunk_id[-1]) + 1
    if k > max_chunks:
        err(f"{k} chunks > max {max_chunks}")
        return errors
    offsets = record["offset"]
    if (offsets[k:] != -1).any() or (record["head_rows"][k:] != 0).any():
        err("unused chunk slots must have offset -1 and head_rows 0")
    lab = image.labels
    data = lab.data
    window = record["bytes"].tobytes()
    ftype = record["field_type"].reshape(rows, 16)
    fid = record["field_id"].reshape(rows, 16)
    for c in range(k):
        crows = np.flatnonzero(chunk_id == c)
        a, b = int(crows[0]), int(crows[-1]) + 1
        size = 2 * (b - a)
        off = int(offsets[c])
        if off < 0 or off % align or size % align or off + size > len(data):
            err(f"chunk {c}: offset {off} size {size} misaligned or outside the image")
            continue
        if window[2 * a:2 * b] != data[off:off + size]:
            err(f"chunk {c}: bytes differ from the image at output offset {off:#x}")
            continue
        # Rows are all-code or all-not-code; not-code rows carry only the not-code labels.
        not_code = ftype[a:b] == FT_NOT_CODE
        if ((fid[a:b] < 0) != not_code).any():
            err(f"chunk {c}: field_id -1 does not coincide with field_type 4")
        row_nc = not_code.all(axis=1)
        if (not_code.any(axis=1) != row_nc).any():
            err(f"chunk {c}: a row mixes code and not-code bits")
        head = int(record["head_rows"][c])
        if head > 3:
            err(f"chunk {c}: head_rows {head} > 3")
        r = a
        for _ in range(head):
            if r >= b or row_nc[r - a] or record["start"][r] or record["length"][r] or record["instr_class"][r] != -1:
                err(f"chunk {c}: head row {r - a} is not a non-start code row")
            r += 1
        if r < b and not row_nc[r - a] and not record["start"][r]:
            err(f"chunk {c}: head_rows {head} undercounts the leading continuation rows")
            continue
        if head:
            _check_instruction(record, image, ftype, fid, off, a, b, start_row=a - head_cover(lab, off),
                               cut_head=True, err=err, chunk=c)
        while r < b:
            if row_nc[r - a]:
                if record["start"][r] or record["length"][r] or record["instr_class"][r] != -1:
                    err(f"row {r}: not-code row carries start/length/class labels")
                r += 1
                continue
            if record["start"][r] != 1:
                err(f"row {r}: code row after a complete instruction is not a start (gap/overlap)")
                break
            n = int(record["length"][r])
            klass = int(record["instr_class"][r])
            if not 1 <= n <= 4 or not 0 <= klass < len(CLASS_NAMES):
                err(f"row {r}: length {n} or instr_class {klass} out of range")
                break
            for q in range(r + 1, min(r + n, b)):
                if row_nc[q - a] or record["start"][q] or record["length"][q] or record["instr_class"][q] != -1:
                    err(f"row {q}: interior row of the instruction at row {r} is a start, not code, or labeled")
            _check_instruction(record, image, ftype, fid, off, a, b, start_row=r, cut_head=False,
                               err=err, chunk=c)
            r += n
        if r > b and r - b >= 4:
            err(f"chunk {c}: last instruction overruns by {r - b} rows")
    return errors


def head_cover(labels: ImageLabels, chunk_offset: int) -> int:
    """Rows between a chunk's first row and the start of the instruction covering it."""
    r0 = chunk_offset // 2
    cover = int(labels.cover[r0])
    return r0 - cover if cover >= 0 else 0


def _check_instruction(record, image: LoadedImage, ftype, fid, chunk_offset: int, a: int, b: int, *,
                       start_row: int, cut_head: bool, err: Callable[[str], None], chunk: int) -> None:
    """Decode one instruction with the scrambler codec and compare bytes and per-bit labels.

    ``start_row`` is the window row of the instruction's first parcel (below ``a`` for an
    instruction cut at the chunk head). Fully contained instructions are decoded from the
    window bytes; cut ones from the whole image at the corresponding output offset.
    """
    enc = image.encoding
    window = record["bytes"].tobytes()
    image_offset = chunk_offset + 2 * (start_row - a)
    contained = not cut_head and start_row + int(record["length"][start_row]) <= b
    if contained:
        source, at, end = window, 2 * start_row, 2 * b
    else:
        source, at, end = image.labels.data, image_offset, len(image.labels.data)
    try:
        inst = enc.decode(source, at, end)
    except ValueError as exc:
        err(f"chunk {chunk} row {start_row}: codec rejects the bytes: {exc}")
        return
    if not cut_head:
        klass = int(record["instr_class"][start_row])
        if CLASS_NAMES[klass] != inst.spec_id:
            err(f"row {start_row}: instr_class {CLASS_NAMES[klass]} but bytes decode as {inst.spec_id}")
            return
        if inst.length != 2 * int(record["length"][start_row]):
            err(f"row {start_row}: length {record['length'][start_row]} parcels but decoded {inst.length} bytes")
            return
    try:
        again = enc.encode(inst.spec_id, inst.values)
    except ValueError as exc:
        err(f"row {start_row}: re-encode of {inst.spec_id} failed: {exc}")
        return
    if again != source[at:at + inst.length]:
        err(f"row {start_row}: re-encoding {inst.spec_id} does not reproduce the bytes")
    table = enc.labels(inst.spec_id)
    nrows = inst.length // 2
    for j in range(nrows):
        r = start_row + j
        if not a <= r < b:
            continue
        want_t = table.field_type[16 * j:16 * j + 16]
        want_i = table.field_id[16 * j:16 * j + 16]
        if (ftype[r] != want_t).any() or (fid[r] != want_i).any():
            err(f"row {r}: per-bit labels disagree with {inst.spec_id} under this encoding")
            return
    # Bits in a field share one field type. (A plain dict pass: at most 64 bits per instruction,
    # where one np.unique call per field id dominated the verify profile.)
    rows_vis = [start_row + j for j in range(nrows) if a <= start_row + j < b]
    first_type: dict[int, int] = {}
    mixed: set[int] = set()
    for ident, kind in zip(fid[rows_vis].ravel().tolist(), ftype[rows_vis].ravel().tolist()):
        if first_type.setdefault(ident, kind) != kind:
            mixed.add(ident)
    for ident in sorted(mixed):
        err(f"row {start_row}: field {ident} of {inst.spec_id} mixes field types")
