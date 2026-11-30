"""Per-bit and per-row training labels of scrambled and identity RV32IMC images.

One grid row per 2 bytes (little-endian); grid bit j of row r is flat bit 16 * r + j, and a
big-endian parcel puts logical bit b on grid bit b ^ 8. Per bit: field_type (fixed 0, register
1, immediate 2, not code 4) and field_id (index of the source field, fixed_mask bits share
len(fields), not code -1). Per row: start, length (parcels) and instr_class (CLASS_NAMES index,
-1 off start rows). Needs the native scrambler backend.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from datagen.scrambler import backend
from datagen.scrambler.image import analyze_image, load_code_map
from datagen.scrambler.isa import FORMATS, INSTRUCTION_BY_ID, INSTRUCTIONS
from datagen.scrambler.mapping import Mapping
from datagen.scrambler.randomized import PADDING_SPEC, format_id_for_spec

FT_FIXED, FT_REGISTER, FT_IMMEDIATE, FT_OTHER, FT_NOT_CODE = range(5)
FIELD_TYPE_NAMES = ("fixed", "register", "immediate", "other_variable", "not_code")
KIND_FIELD_TYPE = {"selector": FT_FIXED, "register": FT_REGISTER, "immediate": FT_IMMEDIATE, "reserved": FT_FIXED}
CLASS_NAMES: tuple[str, ...] = (*(spec.spec_id for spec in INSTRUCTIONS), PADDING_SPEC)
CLASS_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}


def native() -> Any:
    engine = backend.engine()
    if engine is None:
        raise RuntimeError("datagen.corpus needs the native scrambler backend")
    return engine


class Encoding:
    """Per-spec bit label tables (field_type, field_id) of a mapping, or of the identity ISA (None)."""

    def __init__(self, mapping: Mapping | None):
        self.mapping = mapping
        self._labels: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def labels(self, spec_id: str) -> tuple[np.ndarray, np.ndarray]:
        if spec_id not in self._labels:
            m = self.mapping
            fields = () if spec_id == PADDING_SPEC else FORMATS[INSTRUCTION_BY_ID[spec_id].format_id].fields
            if m is None:
                if spec_id == PADDING_SPEC:
                    raise ValueError("padding.nop exists only in randomized encodings")
                length, fixed_mask, big = FORMATS[INSTRUCTION_BY_ID[spec_id].format_id].length_bits, 0, False
                placements = {fs.name: fs.positions for fs in fields}
            else:
                layout = m.formats[format_id_for_spec(spec_id) if m.randomize else INSTRUCTION_BY_ID[spec_id].format_id]
                length, fixed_mask, big = layout.length_bits, layout.fixed_mask, m.parcel_endian == "big"
                placements = {name: fp.positions for name, fp in layout.fields.items()}
                unknown = set(placements) - {fs.name for fs in fields}
                if unknown:
                    raise ValueError(f"{spec_id}: layout fields {sorted(unknown)} are not source fields")
            claims = tuple((KIND_FIELD_TYPE[fs.kind], placements.get(fs.name, ())) for fs in fields)
            ftype, fid = np.empty(length, dtype=np.uint8), np.empty(length, dtype=np.int16)
            if not native().instruction_label_bits(length, big, fixed_mask, claims, ftype, fid):
                raise ValueError(f"{spec_id}: layout bits are labeled twice, out of range or uncovered")
            ftype.setflags(write=False)
            fid.setflags(write=False)
            self._labels[spec_id] = (ftype, fid)
        return self._labels[spec_id]


class OffsetMap:
    """Maps SOURCE byte ranges to OUTPUT byte ranges through a mapping's image records.

    Identity when not randomized; else data segments map affinely and code by whole
    instructions (plus the padding recorded before them).
    """

    def __init__(self, image: dict[str, Any] | None, randomized: bool):
        self.randomized = randomized and image is not None
        if self.randomized:
            self._data = [(s["input_start"], s["output_start"], s["size"])
                          for s in image["segments"] if s["kind"] == "data"]
            self._inst = sorted((r["input_offset"], r["input_offset"] + r["input_length"],
                                 r["output_offset"], r["output_offset"] + r["output_length"])
                                for r in image["instructions"])
            self._inst_starts = [r[0] for r in self._inst]
            self._pad = [(p["input_offset"], p["output_offset"], p["size"]) for p in image["padding"]]

    def map_range(self, start: int, end: int) -> list[tuple[int, int]]:
        if start >= end:
            return []
        if not self.randomized:
            return [(start, end)]
        out = [(dst + max(start, src) - src, dst + min(end, src + size) - src)
               for src, dst, size in self._data if max(start, src) < min(end, src + size)]
        i = max(0, bisect.bisect_right(self._inst_starts, start) - 1)
        while i < len(self._inst) and self._inst[i][0] < end:
            if self._inst[i][1] > start:
                out.append(self._inst[i][2:])
            i += 1
        out += [(dst, dst + size) for src, dst, size in self._pad if start <= src < end]
        return merge_intervals(out)

    def map_ranges(self, ranges: Iterable[Sequence[int]]) -> list[tuple[int, int]]:
        return merge_intervals([r for start, end in ranges for r in self.map_range(int(start), int(end))])


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for a, b in sorted(intervals):
        if a >= b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


@dataclass
class ImageLabels:
    """Whole-image labels in OUTPUT coordinates; per-bit arrays are None for a row-only load and
    ``cover`` is the first row of the instruction covering each row (-1 if not code)."""

    data: bytes
    field_type: np.ndarray | None
    field_id: np.ndarray | None
    start: np.ndarray
    length: np.ndarray
    instr_class: np.ndarray
    cover: np.ndarray

    @property
    def code_rows(self) -> np.ndarray:
        return self.cover >= 0


@dataclass
class LoadedImage:
    labels: ImageLabels
    offsets: OffsetMap


@dataclass
class CodeRows:
    """Row-only image view (data, code_rows) for WindowSampler."""

    data: bytes
    code_rows: np.ndarray


def _label_arrays(data: bytes, encoding: Encoding, offsets: np.ndarray, sizes: np.ndarray,
                  specs: Sequence[str], bit_labels: bool) -> ImageLabels:
    """Label arrays of records sorted by offset."""
    codes = np.fromiter((CLASS_INDEX.get(s, -1) for s in specs), dtype=np.int64, count=len(specs))
    ok = not (codes < 0).any()
    if ok and len(offsets):
        ends = offsets + sizes
        prev = np.concatenate(([0], ends[:-1]))
        ok = not ((offsets % 2 != 0) | (offsets < prev) | (ends > len(data))).any()
    tables = {}
    for code in np.unique(codes).tolist() if ok else ():
        tables[code] = encoding.labels(CLASS_NAMES[code])
        ok = ok and not (sizes[codes == code] * 8 != len(tables[code][0])).any()
    if not ok:
        raise ValueError("image records fail the label checks (unknown spec, odd, overlapping or "
                         "out-of-image offset, or a size that does not match the spec's length)")
    rows = (len(data) + 1) // 2
    start, length = np.zeros(rows, dtype=np.uint8), np.zeros(rows, dtype=np.uint8)
    klass, cover = np.full(rows, -1, dtype=np.int32), np.full(rows, -1, dtype=np.int64)
    row, parcels = offsets // 2, sizes // 2
    start[row], length[row], klass[row] = 1, parcels, codes
    if len(offsets):  # each record covers rows row .. row + parcels - 1
        rep = np.repeat(row, parcels)
        cover[rep + np.arange(len(rep), dtype=np.int64) - np.repeat(np.cumsum(parcels) - parcels, parcels)] = rep
    ftype = fid = None
    if bit_labels:
        ftype = np.full(rows * 16, FT_NOT_CODE, dtype=np.uint8)
        fid = np.full(rows * 16, -1, dtype=np.int16)
        if not native().scatter_bit_labels(np.ascontiguousarray(offsets), codes, tables, ftype, fid):
            raise RuntimeError("native scatter_bit_labels declined")
    return ImageLabels(bytes(data), ftype, fid, start, length, klass, cover)


def label_transformed_image(data: bytes, mapping: Mapping, image: dict[str, Any], *,
                            bit_labels: bool = True) -> LoadedImage:
    """Labels of transform_image's output ``data`` from its ``mapping`` and ``image`` records."""
    recs = [(r["output_offset"], r["output_length"], r["spec_id"]) for r in image["instructions"]]
    for span in image.get("padding", ()):  # code padding: one 2-byte record per parcel
        if span["kind"] == "code":
            recs += [(o, 2, PADDING_SPEC) for o in range(span["output_offset"], span["output_offset"] + span["size"], 2)]
    offs = np.asarray([r[0] for r in recs], dtype=np.int64)
    order = np.argsort(offs, kind="stable")
    sizes = np.asarray([r[1] for r in recs], dtype=np.int64)[order]
    labels = _label_arrays(data, Encoding(mapping), offs[order], sizes, [recs[i][2] for i in order.tolist()], bit_labels)
    return LoadedImage(labels, OffsetMap(image, mapping.randomize))


_IDENTITY_ENCODING = Encoding(None)


def load_identity_image(bin_path: Path, sidecar_path: Path, *, bit_labels: bool = True) -> LoadedImage:
    """Labels of an unscrambled source image from its ranges sidecar and the source decoder."""
    data = Path(bin_path).read_bytes()
    insts = analyze_image(data, load_code_map(sidecar_path), level=0).instructions
    offsets = np.fromiter((inst.offset for inst in insts), dtype=np.int64, count=len(insts))
    sizes = np.fromiter((inst.length for inst in insts), dtype=np.int64, count=len(insts))
    order = np.argsort(offsets, kind="stable")
    labels = _label_arrays(data, _IDENTITY_ENCODING, offsets[order], sizes[order],
                           [insts[i].spec_id for i in order.tolist()], bit_labels)
    return LoadedImage(labels, OffsetMap(None, False))
