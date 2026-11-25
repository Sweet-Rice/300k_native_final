"""Per-bit and per-row training labels for scrambled and identity RV32IMC images.

Labels follow the data contract of the ViT encoder design docs (training.md, architecture.md):

- The model's grid has one row per 2 bytes, read little-endian; grid bit ``j`` of row ``r`` is
  bit ``j`` of ``data[2r] | data[2r+1] << 8``, and the flat bit index is ``16 * r + j``.
- A scrambled instruction is a sequence of 16-bit parcels; parcel ``k`` holds logical bits
  ``16k .. 16k+15`` and is stored with the mapping's ``parcel_endian``. A little-endian parcel
  maps logical parcel bit ``b`` to grid bit ``b``; a big-endian parcel swaps its two bytes, so
  logical bit ``b`` lands on grid bit ``b ^ 8``.

Per bit:

- ``field_type``: the source field kind (``isa.FORMATS``) of the field owning the bit:
  ``selector`` -> 0 (fixed), ``register`` -> 1, ``immediate`` -> 2 (this ISA also types shamt and
  FENCE fm/pred/succ as immediates), ``reserved`` -> 0, and every bit of a layout's
  ``fixed_mask`` (randomized length/format tags, unused bits) -> 0. Non-code bits are 4.
  Type 3 ("other variable") is never produced.
- ``field_id``: the index of the owning field in its source format's canonical field order
  (all bits of one split field share one id). ``fixed_mask`` bits share one dedicated id equal
  to the number of source fields. Non-code bits are -1.

Per row: ``start`` 1 on an instruction's first row, ``length`` its output length in parcels
(1-4) on start rows, ``instr_class`` the index of its ``spec_id`` in ``isa.INSTRUCTIONS`` (0-84,
``padding.nop`` = 85) on start rows and -1 elsewhere.

Everything is driven by ``truth/mappings/<stem>.json`` (``ad-scrambler-mapping/2``): its format
layouts give the bit positions and ``image.instructions`` / ``image.padding`` give every
instruction's output offset. The identity lane has no mapping; it uses the source formats and
``analyze_image`` at level 0.
"""
from __future__ import annotations

import bisect
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from harness.scrambler.image import analyze_image, load_code_map
from harness.scrambler.isa import (
    FORMATS, INSTRUCTION_BY_ID, INSTRUCTIONS, DecodedInstruction, decode_instruction,
    encode_instruction,
)
from harness.scrambler.layout import FormatLayout
from harness.scrambler.mapping import Mapping, mapping_from_json
from harness.scrambler.randomized import PADDING_SPEC, format_id_for_spec
from harness.scrambler.transform import decode_scrambled, encode_scrambled

__all__ = [
    "CLASS_INDEX", "CLASS_NAMES", "Encoding", "FIELD_TYPE_NAMES", "FT_FIXED", "FT_IMMEDIATE",
    "FT_NOT_CODE", "FT_OTHER", "FT_REGISTER", "ImageLabels", "InstructionLabels",
    "InstructionRecord", "KIND_FIELD_TYPE", "LoadedImage", "OffsetMap", "PADDING_CLASS",
    "grid_bit", "instruction_labels", "label_image", "load_identity_image", "load_scrambled_image",
    "mapping_records",
]

FT_FIXED, FT_REGISTER, FT_IMMEDIATE, FT_OTHER, FT_NOT_CODE = range(5)
FIELD_TYPE_NAMES = ("fixed", "register", "immediate", "other_variable", "not_code")
KIND_FIELD_TYPE = {"selector": FT_FIXED, "register": FT_REGISTER, "immediate": FT_IMMEDIATE,
                   "reserved": FT_FIXED}
CLASS_NAMES: tuple[str, ...] = (*(spec.spec_id for spec in INSTRUCTIONS), PADDING_SPEC)
CLASS_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
PADDING_CLASS = CLASS_INDEX[PADDING_SPEC]
FIXED_FIELD_NAME = "<fixed>"


def grid_bit(logical: int, parcel_endian: str) -> int:
    """Grid bit (offset from the instruction's first row) of a logical instruction bit."""
    parcel, bit = divmod(logical, 16)
    return 16 * parcel + (bit ^ 8 if parcel_endian == "big" else bit)


@dataclass(frozen=True)
class InstructionLabels:
    """Bit labels of one instruction spec under one encoding, indexed by grid bit offset.

    Attributes:
        spec_id: Source constructor (or ``padding.nop``).
        length_bits: Output length in bits.
        field_type: ``uint8 [length_bits]``.
        field_id: ``int16 [length_bits]``.
        field_names: Name of each field id (``<fixed>`` for the fixed-mask id).
    """

    spec_id: str
    length_bits: int
    field_type: np.ndarray
    field_id: np.ndarray
    field_names: tuple[str, ...]


def _source_fields(spec_id: str):
    if spec_id == PADDING_SPEC:
        return ()
    return FORMATS[INSTRUCTION_BY_ID[spec_id].format_id].fields


def instruction_labels(spec_id: str, layout: FormatLayout | None, parcel_endian: str) -> InstructionLabels:
    """Label every bit of ``spec_id``'s layout exactly once.

    ``layout`` None means the identity (source) encoding: source positions, little-endian parcels.

    Raises:
        ValueError: A bit is claimed twice or left unlabeled, or the layout has unknown fields.
    """
    fields = _source_fields(spec_id)
    if layout is None:
        if spec_id == PADDING_SPEC:
            raise ValueError("padding.nop exists only in randomized encodings")
        length = FORMATS[INSTRUCTION_BY_ID[spec_id].format_id].length_bits
        placements = {fs.name: fs.positions for fs in fields}
        fixed_mask = 0
    else:
        length = layout.length_bits
        placements = {name: fp.positions for name, fp in layout.fields.items()}
        fixed_mask = layout.fixed_mask
        unknown = set(placements) - {fs.name for fs in fields}
        if unknown:
            raise ValueError(f"{spec_id}: layout fields {sorted(unknown)} are not source fields")
    ftype = np.full(length, 255, dtype=np.uint8)
    fid = np.full(length, -1, dtype=np.int16)
    names = [fs.name for fs in fields]

    def claim(logical: int, kind_type: int, ident: int) -> None:
        if not 0 <= logical < length:
            raise ValueError(f"{spec_id}: bit {logical} outside a {length}-bit instruction")
        g = grid_bit(logical, parcel_endian)
        if fid[g] != -1:
            raise ValueError(f"{spec_id}: logical bit {logical} is labeled twice")
        ftype[g] = kind_type
        fid[g] = ident

    for index, fs in enumerate(fields):
        for logical in placements.get(fs.name, ()):
            claim(logical, KIND_FIELD_TYPE[fs.kind], index)
    fixed_id = len(fields)
    for logical in range(length):
        if fixed_mask >> logical & 1:
            claim(logical, FT_FIXED, fixed_id)
    if (fid < 0).any():
        missing = sorted(int(b) for b in np.flatnonzero(fid < 0))
        raise ValueError(f"{spec_id}: grid bits {missing} are not covered by any field or fixed_mask")
    ftype.setflags(write=False)
    fid.setflags(write=False)
    return InstructionLabels(spec_id, length, ftype, fid, (*names, FIXED_FIELD_NAME))


class Encoding:
    """Codec and label view of one encoding: a scrambler mapping, or the identity source ISA."""

    def __init__(self, mapping: Mapping | None):
        self.mapping = mapping
        self.parcel_endian = mapping.parcel_endian if mapping is not None else "little"
        self._labels: dict[str, InstructionLabels] = {}

    @property
    def identity(self) -> bool:
        return self.mapping is None

    def layout(self, spec_id: str) -> FormatLayout | None:
        if self.mapping is None:
            return None
        if self.mapping.randomize:
            return self.mapping.formats[format_id_for_spec(spec_id)]
        return self.mapping.formats[INSTRUCTION_BY_ID[spec_id].format_id]

    def labels(self, spec_id: str) -> InstructionLabels:
        cached = self._labels.get(spec_id)
        if cached is None:
            cached = instruction_labels(spec_id, self.layout(spec_id), self.parcel_endian)
            self._labels[spec_id] = cached
        return cached

    def decode(self, data: bytes, offset: int, end: int) -> DecodedInstruction:
        if self.mapping is None:
            return decode_instruction(data, offset, end)
        return decode_scrambled(data, offset, end, self.mapping)

    def encode(self, spec_id: str, values: dict[str, int]) -> bytes:
        if self.mapping is None:
            return encode_instruction(spec_id, values)
        if spec_id == PADDING_SPEC:
            return encode_scrambled(spec_id, {}, self.mapping)
        return encode_scrambled(spec_id, values, self.mapping)


@dataclass(frozen=True)
class InstructionRecord:
    """One instruction in OUTPUT coordinates."""

    offset: int
    size: int
    spec_id: str


def mapping_records(document: dict[str, Any]) -> list[InstructionRecord]:
    """Instruction records of a mapping document, with code padding as ``padding.nop`` records."""
    image = document["image"]
    records = [InstructionRecord(r["output_offset"], r["output_length"], r["spec_id"])
               for r in image["instructions"]]
    for span in image.get("padding", ()):
        if span["kind"] == "code":
            records.extend(InstructionRecord(span["output_offset"] + k, 2, PADDING_SPEC)
                           for k in range(0, span["size"], 2))
    records.sort(key=lambda r: r.offset)
    return records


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
        out: list[tuple[int, int]] = []
        for src, dst, size in self._data:
            lo, hi = max(start, src), min(end, src + size)
            if lo < hi:
                out.append((dst + lo - src, dst + hi - src))
        i = max(0, bisect.bisect_right(self._inst_starts, start) - 1)
        while i < len(self._inst) and self._inst[i][0] < end:
            a, b, oa, ob = self._inst[i]
            if a < end and b > start:
                out.append((oa, ob))
            i += 1
        for src, dst, size in self._pad:
            if start <= src < end:
                out.append((dst, dst + size))
        return merge_intervals(out)

    def map_ranges(self, ranges: Iterable[Sequence[int]]) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for start, end in ranges:
            out.extend(self.map_range(int(start), int(end)))
        return merge_intervals(out)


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
    """Whole-image label arrays in OUTPUT coordinates.

    Attributes:
        data: Output image bytes.
        field_type: ``uint8 [16 * rows]``, 4 outside instructions.
        field_id: ``int16 [16 * rows]``, -1 outside instructions.
        start: ``uint8 [rows]``.
        length: ``uint8 [rows]`` parcels at start rows.
        instr_class: ``int32 [rows]``, -1 at non-start rows.
        cover: ``int64 [rows]``: first row of the instruction covering each row, -1 if not code.
        records: Instruction records sorted by offset.
    """

    data: bytes
    field_type: np.ndarray
    field_id: np.ndarray
    start: np.ndarray
    length: np.ndarray
    instr_class: np.ndarray
    cover: np.ndarray
    records: list[InstructionRecord] = field(default_factory=list)

    @property
    def rows(self) -> int:
        return len(self.start)

    @property
    def code_rows(self) -> np.ndarray:
        return self.cover >= 0


def label_image(data: bytes, encoding: Encoding, records: Sequence[InstructionRecord]) -> ImageLabels:
    """Write every record's labels into whole-image arrays.

    Raises:
        ValueError: Records overlap, are misaligned, leave the image, or disagree with the
            encoding's output length for their spec.
    """
    rows = (len(data) + 1) // 2
    ftype = np.full(rows * 16, FT_NOT_CODE, dtype=np.uint8)
    fid = np.full(rows * 16, -1, dtype=np.int16)
    start = np.zeros(rows, dtype=np.uint8)
    length = np.zeros(rows, dtype=np.uint8)
    klass = np.full(rows, -1, dtype=np.int32)
    cover = np.full(rows, -1, dtype=np.int64)
    end_prev = 0
    ordered = sorted(records, key=lambda r: r.offset)
    for rec in ordered:
        if rec.offset % 2 or rec.offset < end_prev or rec.offset + rec.size > len(data):
            raise ValueError(f"instruction record at {rec.offset:#x} is misaligned, overlapping or out of bounds")
        lab = encoding.labels(rec.spec_id)
        if lab.length_bits != rec.size * 8:
            raise ValueError(f"{rec.spec_id} at {rec.offset:#x}: record size {rec.size} != layout "
                             f"{lab.length_bits // 8}")
        bit0 = rec.offset * 8
        ftype[bit0:bit0 + lab.length_bits] = lab.field_type
        fid[bit0:bit0 + lab.length_bits] = lab.field_id
        row = rec.offset // 2
        parcels = rec.size // 2
        start[row] = 1
        length[row] = parcels
        klass[row] = CLASS_INDEX[rec.spec_id]
        cover[row:row + parcels] = row
        end_prev = rec.offset + rec.size
    return ImageLabels(bytes(data), ftype, fid, start, length, klass, cover, list(ordered))


@dataclass
class LoadedImage:
    """One image of one encoding: labels, codec and source-to-output offset map."""

    labels: ImageLabels
    encoding: Encoding
    offsets: OffsetMap


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_scrambled_image(bin_path: Path, mapping_path: Path) -> LoadedImage:
    """Load a scrambled image and its ``ad-scrambler-mapping/2`` truth record."""
    data = Path(bin_path).read_bytes()
    text = Path(mapping_path).read_text(encoding="utf-8")
    document = json.loads(text)
    mapping = mapping_from_json(text)
    output = document["output"]
    if output["size"] != len(data) or output["sha256"] != _sha256(data):
        raise ValueError(f"{bin_path}: bytes do not match the mapping's output size/sha256")
    encoding = Encoding(mapping)
    labels = label_image(data, encoding, mapping_records(document))
    return LoadedImage(labels, encoding, OffsetMap(document["image"], mapping.randomize))


def load_identity_image(bin_path: Path, sidecar_path: Path) -> LoadedImage:
    """Load an unscrambled source image (L0) using its ranges sidecar and the source decoder."""
    data = Path(bin_path).read_bytes()
    code_map = load_code_map(sidecar_path)
    analysis = analyze_image(data, code_map, level=0)
    records = [InstructionRecord(inst.offset, inst.length, inst.spec_id) for inst in analysis.instructions]
    encoding = Encoding(None)
    return LoadedImage(label_image(data, encoding, records), encoding, OffsetMap(None, False))
