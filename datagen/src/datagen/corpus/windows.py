"""Window sampling, record assembly and deterministic shard IO.

A window is ``window_bytes`` of one OUTPUT image built from 1..K ``align``-aligned chunks whose
labels are copied from the whole-image arrays, so an instruction cut by a chunk edge keeps its
true bit labels (leading rows of an earlier instruction are counted in ``head_rows``).
"""
from __future__ import annotations

import heapq
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .labels import ImageLabels, merge_intervals, native

ORIGIN_MAX_SHARE = 0.5  # a window is skipped when more than this share of its code rows is excluded-origin
DISJOINT_PATIENCE = 64  # sample_disjoint: consecutive rejected random draws before the fill phase


def RECORD_FIELDS(window_bytes: int, max_chunks: int) -> dict[str, tuple[Any, tuple[int, ...]]]:
    """name -> (dtype, shape) of one record (W bytes, R = W/2 rows, K max chunks)."""
    rows = window_bytes // 2
    return {
        "bytes": (np.uint8, (window_bytes,)),
        "chunk_id": (np.uint8, (rows,)),               # chunk of each row (0..k-1)
        "level": (np.uint8, ()),                       # design ladder level 0..4
        "field_type": (np.uint8, (window_bytes * 8,)),  # per bit, flat index 16*row + grid bit
        "field_id": (np.int16, (window_bytes * 8,)),    # per bit, -1 for not-code
        "start": (np.uint8, (rows,)),
        "length": (np.uint8, (rows,)),                 # parcels on start rows, else 0
        "instr_class": (np.int32, (rows,)),            # spec index on start rows, else -1
        "head_rows": (np.uint8, (max_chunks,)),        # per chunk: leading rows of an earlier instruction
        "offset": (np.int64, (max_chunks,)),           # per chunk: output byte offset, -1 if unused
        "seed": (np.int32, ()),                        # scrambler seed, -1 for identity
        "scrambler_level": (np.int8, ()),              # -1 for identity
        "randomize": (np.bool_, ()),
        "image_id": (np.int32, ()),
        "encoding_id": (np.int32, ()),
    }


@dataclass(frozen=True)
class Chunk:
    offset: int
    size: int


def _prefix(values: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(values)))


class WindowSampler:
    """Chooses windows of one image (``labels`` needs ``data`` and ``code_rows``).

    No chunk overlaps ``excluded``. A window is skipped when more than ORIGIN_MAX_SHARE of its
    code rows lie in ``origin_excluded`` or a ``labeled_excluded`` group (reported under the
    group covering most of them, first on a tie), or when under ``min_code_frac`` of its rows
    are code.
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
        rows = len(labels.code_rows)
        if not self.size:  # empty image: all tables zero
            self._blocked = np.zeros(1, dtype=np.int64)
            self._code = self._origin_code = self._eligible = np.zeros(rows + 1, dtype=np.int64)
            self._label_code = {label: self._code for label in groups}
        else:
            blocked = np.empty(self.size + 1, dtype=np.int64)
            code, origin, eligible = (np.empty(rows + 1, dtype=np.int64) for _ in range(3))
            per_label = [np.empty(rows + 1, dtype=np.int64) for _ in groups] if len(groups) > 1 else None
            if not native().sampler_tables(self.size, np.ascontiguousarray(labels.code_rows), merge_intervals(excluded),
                                           [merge_intervals(g) for g in groups.values()],
                                           blocked, code, origin, per_label, eligible):
                raise RuntimeError("native sampler_tables declined")
            self._blocked, self._code, self._origin_code, self._eligible = blocked, code, origin, eligible
            self._label_code = dict(zip(groups, per_label)) if per_label else {"excluded_origin": origin}
        self.eligible_bytes = 2 * int(self._eligible[-1])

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
            return False, max(shares, key=lambda label: shares[label])
        return True, ""

    def sample_disjoint(self, rng: np.random.Generator, count: int | None, max_chunks: int,
                        patience: int = DISJOINT_PATIENCE) -> tuple[list[list[Chunk]], dict[str, int]]:
        """Up to ``count`` windows (None: as many as fit), no two sharing a byte; a smaller
        ``count`` returns a prefix of a larger one.

        Random phase (native): k in 1..max_chunks random cuts at uniformly drawn free positions,
        kept when ``window_ok``, until ``patience`` consecutive rejections. Then fill: single-chunk
        windows greedily left to right, then windows packed from free code fragments.
        """
        stats = {"no_position": 0, "low_code": 0, "excluded_origin": 0, "fill_rejected": 0,
                 **{label: 0 for label in self.labels_excluded}}
        limit = np.inf if count is None else count
        a, n, wu = self.align, self.size // self.align, self.window_bytes // self.align
        if limit <= 0 or n < 1:
            return [], stats
        blocked_u = np.diff(self._blocked[np.arange(n + 1, dtype=np.int64) * a]) > 0
        kmax = min(max_chunks, wu)
        result = native().disjoint_random_phase(
            rng, *_runs(~blocked_u), -1 if limit == np.inf else limit, patience, kmax, wu, a,
            np.arange(1, wu) if kmax > 1 else None, self._code, self._origin_code,
            list(self._label_code.values()), self.min_code_frac, self.window_bytes // 2, ORIGIN_MAX_SHARE)
        if result is None:
            raise RuntimeError("native disjoint_random_phase declined")
        windows, stats["no_position"], stats["low_code"], rejected = result
        for label, rejects in zip(self._label_code, rejected):
            stats[label] += rejects
        out = [[Chunk(offset, size) for offset, size in chunks] for chunks in windows]
        used = np.zeros(n, dtype=bool)
        for chunks in out:
            for c in chunks:
                used[c.offset // a:(c.offset + c.size) // a] = True
        if len(out) < limit and n >= wu:  # single-chunk windows, earliest fitting offset first
            fp = _prefix((~(used | blocked_u)).astype(np.int64))
            offs = np.flatnonzero(fp[wu:] - fp[:-wu] == wu)
            if len(offs):
                wb = self.window_bytes
                code, origin = self._rows(self._code, offs * a, wb), self._rows(self._origin_code, offs * a, wb)
                offs = offs[(code >= self.min_code_frac * (self.window_bytes // 2))
                            & ~((code > 0) & (origin > ORIGIN_MAX_SHARE * code))]
            j = 0
            while len(out) < limit and j < len(offs):
                u = int(offs[j])
                out.append([Chunk(u * a, wu * a)])
                used[u:u + wu] = True
                j = int(np.searchsorted(offs, u + wu))
        if len(out) < limit and kmax >= 2:
            self._fill_packed(out, ~(used | blocked_u), limit, kmax, stats)
        return out, stats

    def _fill_packed(self, out: list, free: np.ndarray, limit, kmax: int, stats: dict[str, int]) -> None:
        """Windows packed from free code fragments, largest first, up to kmax pieces; a pack that
        fails ``window_ok`` drops its fragment of least eligible-code density."""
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
                return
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


def assemble_record(labels: ImageLabels, chunks: Sequence[Chunk], *, max_chunks: int,
                    meta: dict[str, int | bool]) -> dict[str, np.ndarray]:
    """Concatenate chunk slices of the whole-image labels into one window record."""
    if not 1 <= len(chunks) <= max_chunks:
        raise ValueError(f"window has {len(chunks)} chunks; allowed 1..{max_chunks}")
    data = np.frombuffer(labels.data, dtype=np.uint8)
    parts: dict[str, list[np.ndarray]] = {}
    head_rows, offset = np.zeros(max_chunks, dtype=np.uint8), np.full(max_chunks, -1, dtype=np.int64)
    for index, c in enumerate(chunks):
        r0, r1 = c.offset // 2, (c.offset + c.size) // 2
        for name, part in (("bytes", data[c.offset:c.offset + c.size]),
                           ("chunk_id", np.full(r1 - r0, index, dtype=np.uint8)),
                           ("field_type", labels.field_type[16 * r0:16 * r1]),
                           ("field_id", labels.field_id[16 * r0:16 * r1]),
                           ("start", labels.start[r0:r1]), ("length", labels.length[r0:r1]),
                           ("instr_class", labels.instr_class[r0:r1])):
            parts.setdefault(name, []).append(part)
        head = 0  # leading rows of an instruction started before the chunk
        while head < c.size // 2 and 0 <= labels.cover[r0 + head] < r0:
            head += 1
        head_rows[index], offset[index] = head, c.offset
    record = {k: np.concatenate(v) for k, v in parts.items()}
    record["head_rows"], record["offset"] = head_rows, offset
    fields = RECORD_FIELDS(len(record["bytes"]), max_chunks)
    for name in ("level", "seed", "scrambler_level", "randomize", "image_id", "encoding_id"):
        record[name] = np.asarray(meta[name], dtype=fields[name][0])
    return record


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
