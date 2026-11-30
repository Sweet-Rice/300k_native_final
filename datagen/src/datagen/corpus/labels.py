"""Per-bit and per-row training labels for scrambled and identity RV32IMC images.

Grid: one row per 2 bytes, read little-endian; grid bit ``j`` of row ``r`` is bit ``j`` of
``data[2r] | data[2r+1] << 8`` (flat bit index ``16 * r + j``). An instruction is a sequence of
16-bit parcels stored with the mapping's ``parcel_endian``; in a big-endian parcel logical bit
``b`` lands on grid bit ``b ^ 8``.

Per bit: ``field_type`` is the owning source field's kind (selector and reserved -> 0 fixed,
register -> 1, immediate -> 2; every ``fixed_mask`` bit -> 0; not code -> 4; type 3 is never
produced). ``field_id`` is the owning field's index in its source format (``fixed_mask`` bits
share the id ``len(fields)``; not code -> -1).

Per row: ``start`` 1 on an instruction's first row, ``length`` its parcels (1-4) and
``instr_class`` its index in ``CLASS_NAMES`` (``padding.nop`` last) on start rows; -1 class
elsewhere.

Scrambled images take offsets from the mapping's ``image`` records; the identity lane uses the
source formats and ``analyze_image`` at level 0.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from datagen.scrambler import backend
from datagen.scrambler.image import analyze_image, load_code_map
from datagen.scrambler.isa import (
    FORMATS, INSTRUCTION_BY_ID, INSTRUCTIONS, DecodedInstruction, decode_instruction,
    encode_instruction,
)
from datagen.scrambler.layout import FormatLayout
from datagen.scrambler.mapping import Mapping
from datagen.scrambler.randomized import PADDING_SPEC, format_id_for_spec
from datagen.scrambler.transform import decode_scrambled, encode_scrambled

FT_FIXED, FT_REGISTER, FT_IMMEDIATE, FT_OTHER, FT_NOT_CODE = range(5)
FIELD_TYPE_NAMES = ("fixed", "register", "immediate", "other_variable", "not_code")
KIND_FIELD_TYPE = {"selector": FT_FIXED, "register": FT_REGISTER, "immediate": FT_IMMEDIATE,
                   "reserved": FT_FIXED}
CLASS_NAMES: tuple[str, ...] = (*(spec.spec_id for spec in INSTRUCTIONS), PADDING_SPEC)
CLASS_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
PADDING_CLASS = CLASS_INDEX[PADDING_SPEC]


@dataclass(frozen=True)
class InstructionLabels:
    """Bit labels (``uint8``/``int16 [length_bits]``) of one spec under one encoding, by grid bit."""

    spec_id: str
    length_bits: int
    field_type: np.ndarray
    field_id: np.ndarray


def instruction_labels(spec_id: str, layout: FormatLayout | None, parcel_endian: str) -> InstructionLabels:
    """Label every bit of ``spec_id``'s layout exactly once (``layout`` None: identity encoding).

    Raises ValueError when a bit is claimed twice or left unlabeled, or the layout has unknown fields.
    """
    fields = () if spec_id == PADDING_SPEC else FORMATS[INSTRUCTION_BY_ID[spec_id].format_id].fields
    if layout is None:
        if spec_id == PADDING_SPEC:
            raise ValueError("padding.nop exists only in randomized encodings")
        length = FORMATS[INSTRUCTION_BY_ID[spec_id].format_id].length_bits
        placements = {fs.name: fs.positions for fs in fields}
        fixed_mask = 0
    else:
        length, fixed_mask = layout.length_bits, layout.fixed_mask
        placements = {name: fp.positions for name, fp in layout.fields.items()}
        unknown = set(placements) - {fs.name for fs in fields}
        if unknown:
            raise ValueError(f"{spec_id}: layout fields {sorted(unknown)} are not source fields")
    claims = [(KIND_FIELD_TYPE[fs.kind], placements.get(fs.name, ())) for fs in fields]
    ftype = np.empty(length, dtype=np.uint8)
    fid = np.empty(length, dtype=np.int16)
    native = backend.engine()
    if native is None or not native.instruction_label_bits(length, parcel_endian == "big", fixed_mask,
                                                           tuple(claims), ftype, fid):
        if native is not None:
            backend.note_fallback()
        _claim_bits(spec_id, claims, length, fixed_mask, parcel_endian, ftype, fid)
    ftype.setflags(write=False)
    fid.setflags(write=False)
    return InstructionLabels(spec_id, length, ftype, fid)


def _claim_bits(spec_id: str, claims, length: int, fixed_mask: int, parcel_endian: str,
                ftype: np.ndarray, fid: np.ndarray) -> None:
    """The Python reference of the native ``instruction_label_bits``."""
    ftype[:] = 255
    fid[:] = -1
    fixed = [(FT_FIXED, [b for b in range(length) if fixed_mask >> b & 1])]
    for ident, (kind_type, positions) in enumerate(claims + fixed):
        for logical in positions:
            if not 0 <= logical < length:
                raise ValueError(f"{spec_id}: bit {logical} outside a {length}-bit instruction")
            g = logical ^ 8 if parcel_endian == "big" else logical
            if fid[g] != -1:
                raise ValueError(f"{spec_id}: logical bit {logical} is labeled twice")
            ftype[g], fid[g] = kind_type, ident
    if (fid < 0).any():
        missing = sorted(int(b) for b in np.flatnonzero(fid < 0))
        raise ValueError(f"{spec_id}: grid bits {missing} are not covered by any field or fixed_mask")


class Encoding:
    """Codec and label view of one encoding: a scrambler mapping, or the identity source ISA."""

    def __init__(self, mapping: Mapping | None):
        self.mapping = mapping
        self.parcel_endian = mapping.parcel_endian if mapping is not None else "little"
        self._labels: dict[str, InstructionLabels] = {}

    def layout(self, spec_id: str) -> FormatLayout | None:
        if self.mapping is None:
            return None
        if self.mapping.randomize:
            return self.mapping.formats[format_id_for_spec(spec_id)]
        return self.mapping.formats[INSTRUCTION_BY_ID[spec_id].format_id]

    def labels(self, spec_id: str) -> InstructionLabels:
        if spec_id not in self._labels:
            self._labels[spec_id] = instruction_labels(spec_id, self.layout(spec_id), self.parcel_endian)
        return self._labels[spec_id]

    def decode(self, data: bytes, offset: int, end: int) -> DecodedInstruction:
        if self.mapping is None:
            return decode_instruction(data, offset, end)
        return decode_scrambled(data, offset, end, self.mapping)

    def encode(self, spec_id: str, values: dict[str, int]) -> bytes:
        if self.mapping is None:
            return encode_instruction(spec_id, values)
        return encode_scrambled(spec_id, {} if spec_id == PADDING_SPEC else values, self.mapping)


def _image_record_arrays(image: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(offsets, sizes, spec ids) of a mapping's ``image`` records: instructions then code
    padding (one 2-byte record per parcel), stably sorted by offset."""
    instructions = image["instructions"]
    offsets = [r["output_offset"] for r in instructions]
    sizes = [r["output_length"] for r in instructions]
    specs = [r["spec_id"] for r in instructions]
    for span in image.get("padding", ()):
        if span["kind"] == "code":
            pads = range(span["output_offset"], span["output_offset"] + span["size"], 2)
            offsets.extend(pads)
            sizes.extend([2] * len(pads))
            specs.extend([PADDING_SPEC] * len(pads))
    offs = np.asarray(offsets, dtype=np.int64)
    order = np.argsort(offs, kind="stable")
    return offs[order], np.asarray(sizes, dtype=np.int64)[order], [specs[i] for i in order.tolist()]


class OffsetMap:
    """Maps SOURCE byte ranges to OUTPUT byte ranges through a mapping's image records.

    Ordinary geometry (and the identity lane) preserves offsets. Randomized geometry maps data
    segments affinely and code by whole instructions (plus the padding recorded before them),
    so a partly covered instruction maps to its whole output span.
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
            a, b, oa, ob = self._inst[i]
            if b > start:
                out.append((oa, ob))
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
    """Whole-image label arrays in OUTPUT coordinates (``rows`` = ceil(len(data) / 2)).

    ``field_type``/``field_id`` are ``[16 * rows]`` (4 / -1 outside instructions; None for a
    row-only load); ``start``, ``length`` (parcels), ``instr_class`` (-1 off start rows) are per
    row; ``cover`` is the first row of the instruction covering each row, -1 if not code.
    """

    data: bytes
    field_type: np.ndarray | None
    field_id: np.ndarray | None
    start: np.ndarray
    length: np.ndarray
    instr_class: np.ndarray
    cover: np.ndarray

    @property
    def rows(self) -> int:
        return len(self.start)

    @property
    def code_rows(self) -> np.ndarray:
        return self.cover >= 0


def _check_records(data: bytes, encoding: Encoding, offsets: np.ndarray, sizes: np.ndarray,
                   specs: Sequence[str]) -> tuple[np.ndarray, dict[int, InstructionLabels]]:
    """Class codes and label tables of the records; ValueError when a record is malformed."""
    codes = np.fromiter((CLASS_INDEX.get(s, -1) for s in specs), dtype=np.int64, count=len(specs))
    ok = not (codes < 0).any()
    if ok and len(offsets):
        ends = offsets + sizes
        prev = np.concatenate(([0], ends[:-1]))
        ok = not ((offsets % 2 != 0) | (offsets < prev) | (ends > len(data))).any()
    tables: dict[int, InstructionLabels] = {}
    for code in np.unique(codes).tolist() if ok else ():
        tables[code] = encoding.labels(CLASS_NAMES[code])
        ok = ok and not (sizes[codes == code] * 8 != tables[code].length_bits).any()
    if not ok:
        raise ValueError("image records fail the label checks (unknown spec, odd, overlapping or "
                         "out-of-image offset, or a size that does not match the spec's length)")
    return codes, tables


def _label_arrays(data: bytes, encoding: Encoding, offsets: np.ndarray, sizes: np.ndarray,
                  specs: Sequence[str], *, bit_labels: bool) -> ImageLabels:
    """Label arrays over records sorted by offset (``bit_labels`` False: no per-bit arrays)."""
    codes, tables = _check_records(data, encoding, offsets, sizes, specs)
    rows = (len(data) + 1) // 2
    start = np.zeros(rows, dtype=np.uint8)
    length = np.zeros(rows, dtype=np.uint8)
    klass = np.full(rows, -1, dtype=np.int32)
    cover = np.full(rows, -1, dtype=np.int64)
    row, parcels = offsets // 2, sizes // 2
    start[row], length[row], klass[row] = 1, parcels, codes
    if len(offsets):  # each record covers rows row .. row + parcels - 1
        rep = np.repeat(row, parcels)
        cover[rep + np.arange(len(rep), dtype=np.int64) - np.repeat(np.cumsum(parcels) - parcels, parcels)] = rep
    ftype = fid = None
    if bit_labels:
        ftype = np.full(rows * 16, FT_NOT_CODE, dtype=np.uint8)
        fid = np.full(rows * 16, -1, dtype=np.int16)
        native = backend.engine()
        flat = {code: (lab.field_type, lab.field_id) for code, lab in tables.items()}
        if native is None or not native.scatter_bit_labels(np.ascontiguousarray(offsets), codes, flat, ftype, fid):
            if native is not None:
                backend.note_fallback()
            for code, lab in tables.items():
                bit0 = offsets[codes == code] * 8
                index = (bit0[:, None] + np.arange(lab.length_bits, dtype=np.int64)).ravel()
                ftype[index] = np.tile(lab.field_type, len(bit0))
                fid[index] = np.tile(lab.field_id, len(bit0))
    return ImageLabels(bytes(data), ftype, fid, start, length, klass, cover)


@dataclass
class LoadedImage:
    """One image of one encoding: labels, codec and source-to-output offset map."""

    labels: ImageLabels
    encoding: Encoding
    offsets: OffsetMap


@dataclass
class CodeRows:
    """Row-only view of an image for window sampling (``WindowSampler`` reads these three)."""

    data: bytes
    code_rows: np.ndarray

    @property
    def rows(self) -> int:
        return len(self.code_rows)


def label_transformed_image(data: bytes, mapping: Mapping, image: dict[str, Any], *,
                            bit_labels: bool = True) -> LoadedImage:
    """Labels for ``transform_image``'s output ``data``, its ``mapping`` and ``image`` metadata
    (no mapping JSON round trip)."""
    encoding = Encoding(mapping)
    labels = _label_arrays(data, encoding, *_image_record_arrays(image), bit_labels=bit_labels)
    return LoadedImage(labels, encoding, OffsetMap(image, mapping.randomize))


_IDENTITY_ENCODING = Encoding(None)  # stateless apart from its label-table cache


def load_identity_image(bin_path: Path, sidecar_path: Path, *, bit_labels: bool = True) -> LoadedImage:
    """Load an unscrambled source image (L0) using its ranges sidecar and the source decoder."""
    data = Path(bin_path).read_bytes()
    insts = analyze_image(data, load_code_map(sidecar_path), level=0).instructions
    offsets = np.fromiter((inst.offset for inst in insts), dtype=np.int64, count=len(insts))
    sizes = np.fromiter((inst.length for inst in insts), dtype=np.int64, count=len(insts))
    order = np.argsort(offsets, kind="stable")
    specs = [insts[i].spec_id for i in order.tolist()]
    labels = _label_arrays(data, _IDENTITY_ENCODING, offsets[order], sizes[order], specs, bit_labels=bit_labels)
    return LoadedImage(labels, _IDENTITY_ENCODING, OffsetMap(None, False))
