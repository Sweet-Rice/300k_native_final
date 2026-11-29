"""Window sampling, record assembly, deterministic shard IO and record verification.

A window is ``window_bytes`` of one image under one encoding, built from 1..K chunks. Each chunk
is a contiguous, ``align``-aligned slice of the OUTPUT image whose size is a multiple of
``align``. Labels are copied from the whole-image arrays (``labels.ImageLabels``), so an
instruction cut by a chunk edge keeps its true bit labels: one that began before the chunk has no
start row in it (counted in ``head_rows``), one that runs past the chunk end keeps its start row
and true length. The record arrays are listed in ``RECORD_FIELDS``.
"""
from __future__ import annotations

import heapq
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from datagen.scrambler import backend

from .labels import CLASS_NAMES, FT_NOT_CODE, ImageLabels, LoadedImage, merge_intervals

ORIGIN_MAX_SHARE = 0.5  # a window is skipped when more than this share of its code rows is excluded-origin
DISJOINT_PATIENCE = 64  # sample_disjoint: consecutive rejected random draws before the fill phase


def RECORD_FIELDS(window_bytes: int, max_chunks: int) -> dict[str, tuple[Any, tuple[int, ...]]]:
    """name -> (dtype, shape) of one record (one window; W bytes, R = W/2 rows, K max chunks)."""
    rows = window_bytes // 2
    return {
        "bytes": (np.uint8, (window_bytes,)),          # window bytes
        "chunk_id": (np.uint8, (rows,)),               # chunk of each row (0..k-1, nondecreasing)
        "level": (np.uint8, ()),                       # design ladder level 0..4
        "field_type": (np.uint8, (window_bytes * 8,)),  # per bit, flat index 16*row + grid bit
        "field_id": (np.int16, (window_bytes * 8,)),    # per bit, -1 for not-code
        "start": (np.uint8, (rows,)),                  # 1 on instruction start rows
        "length": (np.uint8, (rows,)),                 # parcels (1..4) on start rows, else 0
        "instr_class": (np.int32, (rows,)),            # spec index on start rows, else -1
        "head_rows": (np.uint8, (max_chunks,)),        # per chunk: leading rows of an earlier instruction
        "offset": (np.int64, (max_chunks,)),           # per chunk: output byte offset, -1 if unused
        "seed": (np.int32, ()),                        # scrambler seed, -1 for identity
        "scrambler_level": (np.int8, ()),              # scrambler --level, -1 for identity
        "randomize": (np.bool_, ()),                   # scrambler --randomize
        "image_id": (np.int32, ()),                    # index into dataset.json images
        "encoding_id": (np.int32, ()),                 # index into dataset.json encodings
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


def _prefix(values: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(values)))


class WindowSampler:
    """Chooses windows of one labeled image subject to exclusion and content filters.

    ``labels`` needs only ``data``, ``rows`` and ``code_rows`` (a ``labels.CodeRows`` will do).
    No chunk may overlap ``excluded``. ``origin_excluded`` and each ``labeled_excluded`` group
    (e.g. plan-time deduplication) join one share test: a window is skipped when more than
    ``ORIGIN_MAX_SHARE`` of its code rows lie in them, counted under the label covering the most
    of its code rows (``excluded_origin`` for ``origin_excluded``; the first label on a tie).
    ``min_code_frac`` is the minimum share of window rows that are code.
    """

    def __init__(self, labels: ImageLabels, *, excluded: Sequence[tuple[int, int]],
                 origin_excluded: Sequence[tuple[int, int]], window_bytes: int, align: int,
                 min_code_frac: float, labeled_excluded: Mapping[str, Sequence[tuple[int, int]]] | None = None):
        self.labels = labels
        self.size = len(labels.data)
        self.window_bytes = window_bytes
        self.align = align
        self.min_code_frac = min_code_frac
        groups = {"excluded_origin": list(origin_excluded)}
        for label, intervals in (labeled_excluded or {}).items():
            if label in groups:
                raise ValueError(f"duplicate exclusion label {label!r}")
            groups[label] = list(intervals)
        self.labels_excluded = list(groups)
        if not self._native_tables(excluded, groups):
            self._python_tables(excluded, groups)
        if len(groups) == 1:
            self._label_code = {"excluded_origin": self._origin_code}
        self.eligible_bytes = 2 * int(self._eligible[-1])

    def _python_tables(self, excluded, groups: dict[str, list]) -> None:
        self._blocked = _interval_prefix(self.size, merge_intervals(excluded))
        code = self.labels.code_rows.astype(np.int64)
        masks = {label: self._row_mask(intervals) for label, intervals in groups.items()}
        union = np.maximum.reduce(list(masks.values()))
        self._code = _prefix(code)
        self._origin_code = _prefix(code * union)
        self._label_code = {label: _prefix(code * m) for label, m in masks.items()}
        # Eligible code: code rows with no excluded byte and outside every share-test interval.
        rows = self.labels.rows
        row_blocked = np.zeros(rows * 2, dtype=np.int64)
        row_blocked[:self.size] = np.diff(self._blocked)
        row_blocked = row_blocked.reshape(rows, 2).max(axis=1) if rows else row_blocked[:0]
        self._eligible = _prefix(code * (1 - union) * (1 - row_blocked))

    def _native_tables(self, excluded, groups: dict[str, list]) -> bool:
        """The same tables through the native scrambler extension; False when it is off or declines."""
        native = backend.engine()
        if native is None or not self.size:
            return False
        rows = len(self.labels.code_rows)
        blocked = np.empty(self.size + 1, dtype=np.int64)
        code, origin, eligible = (np.empty(rows + 1, dtype=np.int64) for _ in range(3))
        per_label = [np.empty(rows + 1, dtype=np.int64) for _ in groups] if len(groups) > 1 else None
        if not native.sampler_tables(self.size, np.ascontiguousarray(self.labels.code_rows),
                                     merge_intervals(excluded), [merge_intervals(g) for g in groups.values()],
                                     blocked, code, origin, per_label, eligible):
            backend.note_fallback()
            return False
        self._blocked, self._code, self._origin_code, self._eligible = blocked, code, origin, eligible
        if per_label is not None:
            self._label_code = dict(zip(groups, per_label))
        return True

    def _row_mask(self, intervals: Sequence[tuple[int, int]]) -> np.ndarray:
        """1 on rows with any byte inside ``intervals``."""
        rows = self.labels.rows
        if not self.size:
            return np.zeros(rows, dtype=np.int64)
        padded = np.zeros(rows * 2, dtype=np.int64)
        padded[:self.size] = np.diff(_interval_prefix(self.size, merge_intervals(intervals)))
        return padded.reshape(rows, 2).max(axis=1)

    def _rows(self, prefix: np.ndarray, offset: np.ndarray | int, size: int):
        return prefix[(offset + size) // 2] - prefix[offset // 2]

    def _sum(self, prefix: np.ndarray, chunks: Sequence[Chunk]) -> int:
        return sum(int(self._rows(prefix, c.offset, c.size)) for c in chunks)

    def window_ok(self, chunks: Sequence[Chunk]) -> tuple[bool, str]:
        code, origin = self._sum(self._code, chunks), self._sum(self._origin_code, chunks)
        if code < self.min_code_frac * (self.window_bytes // 2):
            return False, "low_code"
        if code and origin > ORIGIN_MAX_SHARE * code:
            shares = {label: self._sum(prefix, chunks) for label, prefix in self._label_code.items()}
            return False, max(shares, key=lambda label: shares[label])  # first label wins a tie
        return True, ""

    def _single_ok(self, offs: np.ndarray) -> np.ndarray:
        size = self.window_bytes
        code = self._rows(self._code, offs, size)
        origin = self._rows(self._origin_code, offs, size)
        return (code >= self.min_code_frac * (size // 2)) & ~((code > 0) & (origin > ORIGIN_MAX_SHARE * code))

    def sample_disjoint(self, rng: np.random.Generator, count: int | None, max_chunks: int,
                        patience: int = DISJOINT_PATIENCE) -> tuple[list[list[Chunk]], dict[str, int]]:
        """Up to ``count`` windows (None: as many as fit) of which no two share a byte.

        Chunks avoid excluded bytes and every byte an earlier chunk took. The sequence depends on
        the generator's state alone: a smaller ``count`` returns a prefix of a larger one.

        1. Random phase: k in 1..max_chunks, random cut sizes, each chunk at a uniformly drawn
           free position; a window is kept when it passes ``window_ok``. It ends after
           ``patience`` consecutive rejected draws (or at ``count``).
        2. Fill phase, when more windows are wanted: single-chunk windows greedily left to right,
           then (max_chunks > 1) windows packed from the free fragments holding code (see
           ``_fill_packed``).

        Fewer than ``count`` windows means the image is full. Stats count rejected draws and
        rejected packs (``fill_rejected``).
        """
        stats = {"no_position": 0, "low_code": 0, "excluded_origin": 0, "fill_rejected": 0,
                 **{label: 0 for label in self.labels_excluded}}
        limit = np.inf if count is None else count
        a, n, wu = self.align, self.size // self.align, self.window_bytes // self.align
        if limit <= 0 or n < 1:
            return [], stats
        blocked_u = np.diff(self._blocked[np.arange(n + 1, dtype=np.int64) * a]) > 0
        kmax = min(max_chunks, wu)
        out = self._random_phase(rng, _runs(~blocked_u), limit, patience, kmax, stats)
        used = np.zeros(n, dtype=bool)
        for chunks in out:
            for c in chunks:
                used[c.offset // a:(c.offset + c.size) // a] = True
        if len(out) < limit:
            self._fill_single(out, used, blocked_u, limit)
        if len(out) < limit and kmax >= 2:
            self._fill_packed(out, ~(used | blocked_u), limit, kmax, stats)
        return out, stats

    def _random_phase(self, rng, runs, limit, patience: int, kmax: int, stats: dict[str, int]) -> list[list[Chunk]]:
        drawn = self._native_random_phase(rng, *runs, limit, patience, kmax, stats)
        if drawn is not None:
            return drawn
        a, wu = self.align, self.window_bytes // self.align
        starts, lengths = runs
        out: list[list[Chunk]] = []
        fails = 0
        while len(out) < limit and fails < patience and len(starts):
            k = int(rng.integers(1, kmax + 1))
            if k == 1:
                sizes = [wu]
            else:
                cuts = np.sort(rng.choice(np.arange(1, wu), size=k - 1, replace=False))
                sizes = np.diff(np.concatenate(([0], cuts, [wu]))).tolist()
            s2, l2, chunks = starts, lengths, []
            for size in sizes:
                pos = _pick(rng, s2, l2, int(size))
                if pos is None:
                    break
                s2, l2 = _cut(s2, l2, pos, int(size))
                chunks.append(Chunk(pos * a, int(size) * a))
            ok, reason = self.window_ok(chunks) if len(chunks) == k else (False, "no_position")
            if not ok:
                stats[reason] += 1
                fails += 1
                continue
            fails = 0
            starts, lengths = s2, l2
            out.append(chunks)
        return out

    def _native_random_phase(self, rng, starts, lengths, limit, patience: int, kmax: int,
                             stats: dict[str, int]) -> list[list[Chunk]] | None:
        """The random phase in C++ (same draws through ``rng``), or None before any draw."""
        native = backend.engine()
        if native is None:
            return None
        wu = self.window_bytes // self.align
        result = native.disjoint_random_phase(
            rng, starts, lengths, -1 if limit == np.inf else limit, patience, kmax, wu, self.align,
            np.arange(1, wu) if kmax > 1 else None, self._code, self._origin_code,
            list(self._label_code.values()), self.min_code_frac, self.window_bytes // 2, ORIGIN_MAX_SHARE)
        if result is None:
            backend.note_fallback()
            return None
        windows, stats["no_position"], stats["low_code"], rejected = result
        for label, count in zip(self._label_code, rejected):
            stats[label] += count
        return [[Chunk(offset, size) for offset, size in chunks] for chunks in windows]

    def _fill_single(self, out: list, used: np.ndarray, blocked_u: np.ndarray, limit) -> None:
        """Greedy single-chunk windows through the free space, earliest fitting offset first."""
        a, wu = self.align, self.window_bytes // self.align
        if len(used) < wu:
            return
        fp = _prefix((~(used | blocked_u)).astype(np.int64))
        offs = np.flatnonzero(fp[wu:] - fp[:-wu] == wu)
        if len(offs):
            offs = offs[self._single_ok(offs * a)]
        j = 0
        while len(out) < limit and j < len(offs):
            u = int(offs[j])
            out.append([Chunk(u * a, wu * a)])
            used[u:u + wu] = True
            j = int(np.searchsorted(offs, u + wu))

    def _fill_packed(self, out: list, free: np.ndarray, limit, kmax: int, stats: dict[str, int]) -> None:
        """Windows packed from free fragments that hold code, largest first, up to kmax pieces.

        A pack that fails ``window_ok`` drops its fragment of least eligible-code density; the
        other fragments go back to the pool.
        """
        a, wu = self.align, self.window_bytes // self.align
        fs, fl = _runs(free)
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
                return  # the kmax largest fragments left are shorter than a window
            if self.window_ok(pieces)[0]:
                out.append(pieces)
                if rest is not None:
                    heapq.heappush(heap, rest)
                continue
            stats["fill_rejected"] += 1
            worst = min((int(self._rows(self._eligible, s * a, -neg * a)) / -neg, s) for neg, s in popped)[1]
            for item in popped:
                if item[1] != worst:
                    heapq.heappush(heap, item)


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Starts and lengths of the runs of True in ``mask``."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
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
    s, end = int(starts[i]), int(starts[i] + lengths[i])
    keep = [(s, pos - s)] * (pos > s) + [(pos + size, end - pos - size)] * (end > pos + size)
    new_s = np.asarray([k[0] for k in keep], dtype=np.int64)
    new_l = np.asarray([k[1] for k in keep], dtype=np.int64)
    return (np.concatenate((starts[:i], new_s, starts[i + 1:])),
            np.concatenate((lengths[:i], new_l, lengths[i + 1:])))


def head_rows(labels: ImageLabels, chunk: Chunk) -> int:
    """Leading rows of ``chunk`` that belong to an instruction started before it."""
    r0 = chunk.offset // 2
    count = 0
    while count < chunk.size // 2 and 0 <= labels.cover[r0 + count] < r0:
        count += 1
    return count


def assemble_record(labels: ImageLabels, chunks: Sequence[Chunk], *, max_chunks: int,
                    meta: dict[str, int | bool]) -> dict[str, np.ndarray]:
    """Concatenate chunk slices of the whole-image labels into one window record."""
    if not 1 <= len(chunks) <= max_chunks:
        raise ValueError(f"window has {len(chunks)} chunks; allowed 1..{max_chunks}")
    data = np.frombuffer(labels.data, dtype=np.uint8)
    parts: dict[str, list[np.ndarray]] = {}
    for index, c in enumerate(chunks):
        r0, r1 = c.offset // 2, (c.offset + c.size) // 2
        for name, part in (("bytes", data[c.offset:c.offset + c.size]),
                           ("chunk_id", np.full(r1 - r0, index, dtype=np.uint8)),
                           ("field_type", labels.field_type[16 * r0:16 * r1]),
                           ("field_id", labels.field_id[16 * r0:16 * r1]),
                           ("start", labels.start[r0:r1]), ("length", labels.length[r0:r1]),
                           ("instr_class", labels.instr_class[r0:r1])):
            parts.setdefault(name, []).append(part)
    record = {k: np.concatenate(v) for k, v in parts.items()}
    record["head_rows"] = np.zeros(max_chunks, dtype=np.uint8)
    record["offset"] = np.full(max_chunks, -1, dtype=np.int64)
    for index, c in enumerate(chunks):
        record["head_rows"][index] = head_rows(labels, c)
        record["offset"][index] = c.offset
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
            arrays[name] = np.stack([np.asarray(r[name], dtype=dtype) for r in self.buffer])
            if arrays[name].shape[1:] != shape:
                raise ValueError(f"{name}: record shape {arrays[name].shape[1:]} != {shape}")
        name = f"shard-{len(self.shards):05d}.npz"
        write_npz(self.directory / name, arrays)
        self.shards.append(name)
        self.buffer = []


# --------------------------------------------------------------------------- verification

def verify_record(record: dict[str, np.ndarray], *, window_bytes: int, align: int, max_chunks: int,
                  encoding_meta: dict[str, Any], image: LoadedImage) -> list[str]:
    """Check one record against training.md's invariants (adapted for cut instructions); up to 20 errors.

    ``encoding_meta`` is the record's encoding row from dataset.json; ``image`` the record's
    image under that encoding. Instructions are decoded and re-encoded with the scrambler
    codec, independently of the label tables, and their per-bit labels compared with the table
    of the decoded spec.
    """
    errors: list[str] = []

    def err(msg: str) -> None:
        if len(errors) < 20:
            errors.append(msg)

    for name, (dtype, shape) in RECORD_FIELDS(window_bytes, max_chunks).items():
        value = record[name]
        if value.dtype != np.dtype(dtype) or value.shape != shape:
            err(f"{name}: dtype/shape {value.dtype}{value.shape} != {np.dtype(dtype)}{shape}")
    if errors:
        return errors
    for name in ("level", "seed", "scrambler_level", "randomize"):  # one encoding per window
        if record[name].item() != encoding_meta[name]:
            err(f"{name}={record[name].item()} disagrees with encoding {encoding_meta['dir']} "
                f"({encoding_meta[name]})")
    chunk_id = record["chunk_id"].astype(np.int64)
    if chunk_id[0] != 0 or (np.diff(chunk_id) < 0).any() or (np.diff(chunk_id) > 1).any():
        err("chunk_id is not 0..k-1 nondecreasing in steps of 1")
        return errors
    k = int(chunk_id[-1]) + 1
    if k > max_chunks:
        err(f"{k} chunks > max {max_chunks}")
        return errors
    if (record["offset"][k:] != -1).any() or (record["head_rows"][k:] != 0).any():
        err("unused chunk slots must have offset -1 and head_rows 0")
    for c in range(k):
        rows = np.flatnonzero(chunk_id == c)
        _verify_chunk(record, image, c, int(rows[0]), int(rows[-1]) + 1, align, err)
    return errors


def _labeled(record, r: int) -> bool:
    return bool(record["start"][r] or record["length"][r] or record["instr_class"][r] != -1)


def _verify_chunk(record, image: LoadedImage, c: int, a: int, b: int, align: int,
                  err: Callable[[str], None]) -> None:
    """Check chunk ``c`` (window rows a..b): bytes, code/not-code rows, head rows, instructions."""
    data = image.labels.data
    off, size = int(record["offset"][c]), 2 * (b - a)
    if off < 0 or off % align or size % align or off + size > len(data):
        return err(f"chunk {c}: offset {off} size {size} misaligned or outside the image")
    if record["bytes"].tobytes()[2 * a:2 * b] != data[off:off + size]:
        return err(f"chunk {c}: bytes differ from the image at output offset {off:#x}")
    ftype = record["field_type"].reshape(-1, 16)
    fid = record["field_id"].reshape(-1, 16)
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
        if r >= b or row_nc[r - a] or _labeled(record, r):
            err(f"chunk {c}: head row {r - a} is not a non-start code row")
        r += 1
    if r < b and not row_nc[r - a] and not record["start"][r]:
        return err(f"chunk {c}: head_rows {head} undercounts the leading continuation rows")
    check = lambda start_row, cut_head: _check_instruction(record, image, ftype, fid, off, a, b, start_row=start_row,
                                                            cut_head=cut_head, err=err, chunk=c)
    if head:
        check(a - head_cover(image.labels, off), True)
    while r < b:
        if row_nc[r - a]:
            if _labeled(record, r):
                err(f"row {r}: not-code row carries start/length/class labels")
            r += 1
            continue
        if record["start"][r] != 1:
            return err(f"row {r}: code row after a complete instruction is not a start (gap/overlap)")
        n, klass = int(record["length"][r]), int(record["instr_class"][r])
        if not 1 <= n <= 4 or not 0 <= klass < len(CLASS_NAMES):
            return err(f"row {r}: length {n} or instr_class {klass} out of range")
        for q in range(r + 1, min(r + n, b)):
            if row_nc[q - a] or _labeled(record, q):
                err(f"row {q}: interior row of the instruction at row {r} is a start, not code, or labeled")
        check(r, False)
        r += n
    if r - b >= 4:
        err(f"chunk {c}: last instruction overruns by {r - b} rows")


def head_cover(labels: ImageLabels, chunk_offset: int) -> int:
    """Rows between a chunk's first row and the start of the instruction covering it."""
    r0 = chunk_offset // 2
    cover = int(labels.cover[r0])
    return r0 - cover if cover >= 0 else 0


def _check_instruction(record, image: LoadedImage, ftype, fid, chunk_offset: int, a: int, b: int, *,
                       start_row: int, cut_head: bool, err: Callable[[str], None], chunk: int) -> None:
    """Decode one instruction with the scrambler codec and compare bytes and per-bit labels.

    ``start_row`` is the window row of its first parcel (below ``a`` for an instruction cut at
    the chunk head). Contained instructions are decoded from the window bytes, cut ones from
    the whole image.
    """
    enc = image.encoding
    if not cut_head and start_row + int(record["length"][start_row]) <= b:
        source, at, end = record["bytes"].tobytes(), 2 * start_row, 2 * b
    else:
        source = image.labels.data
        at, end = chunk_offset + 2 * (start_row - a), len(source)
    try:
        inst = enc.decode(source, at, end)
    except ValueError as exc:
        return err(f"chunk {chunk} row {start_row}: codec rejects the bytes: {exc}")
    if not cut_head:
        klass = int(record["instr_class"][start_row])
        if CLASS_NAMES[klass] != inst.spec_id:
            return err(f"row {start_row}: instr_class {CLASS_NAMES[klass]} but bytes decode as {inst.spec_id}")
        if inst.length != 2 * int(record["length"][start_row]):
            return err(f"row {start_row}: length {record['length'][start_row]} parcels but decoded {inst.length} bytes")
    try:
        again = enc.encode(inst.spec_id, inst.values)
    except ValueError as exc:
        return err(f"row {start_row}: re-encode of {inst.spec_id} failed: {exc}")
    if again != source[at:at + inst.length]:
        err(f"row {start_row}: re-encoding {inst.spec_id} does not reproduce the bytes")
    table = enc.labels(inst.spec_id)
    rows_vis = [start_row + j for j in range(inst.length // 2) if a <= start_row + j < b]
    for r in rows_vis:
        j = r - start_row
        if (ftype[r] != table.field_type[16 * j:16 * j + 16]).any() or (fid[r] != table.field_id[16 * j:16 * j + 16]).any():
            return err(f"row {r}: per-bit labels disagree with {inst.spec_id} under this encoding")
    # Bits in a field share one field type (a plain dict pass: at most 64 bits).
    first_type: dict[int, int] = {}
    mixed: set[int] = set()
    for ident, kind in zip(fid[rows_vis].ravel().tolist(), ftype[rows_vis].ravel().tolist()):
        if first_type.setdefault(ident, kind) != kind:
            mixed.add(ident)
    for ident in sorted(mixed):
        err(f"row {start_row}: field {ident} of {inst.spec_id} mixes field types")
