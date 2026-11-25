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

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .labels import CLASS_NAMES, FT_NOT_CODE, ImageLabels, LoadedImage, merge_intervals

__all__ = [
    "Chunk", "RECORD_FIELDS", "ShardWriter", "WindowSampler", "assemble_record", "load_shard",
    "verify_record", "write_npz",
]

ORIGIN_MAX_SHARE = 0.5  # a window is skipped when more than this share of its code rows is excluded-origin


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
        labels: Whole-image labels in output coordinates.
        excluded: Output byte intervals no chunk may overlap.
        origin_excluded: Output byte intervals from regions of an excluded origin.
        window_bytes, align: Window size and chunk alignment (both multiples of 2).
        min_code_frac: Minimum share of window rows that are code.
    """

    def __init__(self, labels: ImageLabels, *, excluded: Sequence[tuple[int, int]],
                 origin_excluded: Sequence[tuple[int, int]], window_bytes: int, align: int,
                 min_code_frac: float):
        self.labels = labels
        self.size = len(labels.data)
        self.window_bytes = window_bytes
        self.align = align
        self.min_code_frac = min_code_frac
        self._blocked = _interval_prefix(self.size, merge_intervals(excluded))
        code = labels.code_rows.astype(np.int64)
        rows = labels.rows
        # A row is excluded-origin if any of its bytes lies in an excluded-origin interval.
        origin_bytes = np.diff(_interval_prefix(self.size, merge_intervals(origin_excluded)))
        origin_rows = np.zeros(rows, dtype=np.int64)
        if self.size:
            padded = np.zeros(rows * 2, dtype=np.int64)
            padded[:self.size] = origin_bytes
            origin_rows = padded.reshape(rows, 2).max(axis=1)
        self._code = np.concatenate(([0], np.cumsum(code)))
        self._origin_code = np.concatenate(([0], np.cumsum(code * origin_rows)))
        self._candidates: dict[int, np.ndarray] = {}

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
            return False, "excluded_origin"
        return True, ""

    def _single_ok(self, offs: np.ndarray) -> np.ndarray:
        size = self.window_bytes
        code = self._rows(self._code, offs, size)
        origin = self._rows(self._origin_code, offs, size)
        return (code >= self.min_code_frac * (size // 2)) & ~((code > 0) & (origin > ORIGIN_MAX_SHARE * code))

    def stride(self, stride: int) -> tuple[list[list[Chunk]], dict[str, int]]:
        """Single-chunk windows at offsets 0, stride, 2*stride, ...; filtered windows are skipped."""
        stats = {"excluded_range": 0, "low_code": 0, "excluded_origin": 0}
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
        stats = {"no_position": 0, "low_code": 0, "excluded_origin": 0, "duplicate": 0}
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
