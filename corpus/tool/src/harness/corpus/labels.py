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

Everything is driven by the image's ``ad-scrambler-mapping/2`` document (``truth/mappings/<stem>.json``,
or ``<stem>.json.gz``; ``mapping_path`` finds it through the encoding's manifest): its format
layouts give the bit positions and ``image.instructions`` / ``image.padding`` give every
instruction's output offset. The identity lane has no mapping; it uses the source formats and
``analyze_image`` at level 0.
"""
from __future__ import annotations

import bisect
import functools
import gzip
import hashlib
import json
import pickle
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
    "CLASS_INDEX", "CLASS_NAMES", "CodeRows", "Encoding", "FIELD_TYPE_NAMES", "FT_FIXED", "FT_IMMEDIATE",
    "FT_NOT_CODE", "FT_OTHER", "FT_REGISTER", "ImageLabels", "InstructionLabels",
    "InstructionRecord", "KIND_FIELD_TYPE", "LoadedImage", "OffsetMap", "PADDING_CLASS",
    "grid_bit", "instruction_labels", "label_image", "label_transformed_image", "load_identity_image",
    "load_scrambled_image",
    "ValidatedMappings", "mapping_path", "mapping_records", "read_mapping_bytes",
    "read_mapping_text",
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
    names = [fs.name for fs in fields]
    native = _native_label_bits(fields, placements, length, fixed_mask, parcel_endian)
    if native is not None:
        return InstructionLabels(spec_id, length, *native, (*names, FIXED_FIELD_NAME))
    ftype = np.full(length, 255, dtype=np.uint8)
    fid = np.full(length, -1, dtype=np.int16)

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


def _native_label_bits(fields: Sequence[Any], placements: dict[str, Any], length: int, fixed_mask: int,
                       parcel_endian: str) -> tuple[np.ndarray, np.ndarray] | None:
    """``instruction_labels``' (field_type, field_id) through the native scrambler extension.

    None when the native backend is off or the extension declines (any input on which the
    claim loop would raise): ``instruction_labels`` then runs its own loop.
    """
    from harness.scrambler import backend
    native = backend.engine()
    if native is None:
        return None
    spec = []
    for fs in fields:
        kind_type = KIND_FIELD_TYPE.get(fs.kind)
        positions = placements.get(fs.name, ())
        if kind_type is None or type(positions) not in (tuple, list):
            backend.note_fallback()
            return None
        spec.append((kind_type, positions))
    if type(length) is not int or type(fixed_mask) is not int:
        backend.note_fallback()
        return None
    ftype = np.empty(length, dtype=np.uint8) if 0 < length <= 64 else None
    fid = np.empty(length, dtype=np.int16) if ftype is not None else None
    if ftype is None or not native.instruction_label_bits(length, parcel_endian == "big", fixed_mask,
                                                          tuple(spec), ftype, fid):
        backend.note_fallback()
        return None
    ftype.setflags(write=False)
    fid.setflags(write=False)
    return ftype, fid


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
    return _records_from_arrays(*_document_record_arrays(document))


def _document_record_arrays(document: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(offsets, sizes, spec ids) of ``mapping_records`` without building record objects.

    Same order as ``mapping_records``: instructions then code padding, stably sorted by offset.
    """
    image = document["image"]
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


def _records_from_arrays(offsets: np.ndarray, sizes: np.ndarray, specs: Sequence[str]) -> list[InstructionRecord]:
    return [InstructionRecord(o, n, s) for o, n, s in zip(offsets.tolist(), sizes.tolist(), specs)]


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
        field_type: ``uint8 [16 * rows]``, 4 outside instructions (None for a row-only load).
        field_id: ``int16 [16 * rows]``, -1 outside instructions (None for a row-only load).
        start: ``uint8 [rows]``.
        length: ``uint8 [rows]`` parcels at start rows.
        instr_class: ``int32 [rows]``, -1 at non-start rows.
        cover: ``int64 [rows]``: first row of the instruction covering each row, -1 if not code.
        record_offsets, record_sizes, record_specs: The instruction records sorted by offset
            (``records`` builds the record objects on demand).
    """

    data: bytes
    field_type: np.ndarray | None
    field_id: np.ndarray | None
    start: np.ndarray
    length: np.ndarray
    instr_class: np.ndarray
    cover: np.ndarray
    record_offsets: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    record_sizes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    record_specs: Sequence[str] = ()

    @property
    def rows(self) -> int:
        return len(self.start)

    @property
    def code_rows(self) -> np.ndarray:
        return self.cover >= 0

    @property
    def records(self) -> list[InstructionRecord]:
        """Instruction records sorted by offset."""
        return _records_from_arrays(self.record_offsets, self.record_sizes, self.record_specs)


def label_image(data: bytes, encoding: Encoding, records: Sequence[InstructionRecord]) -> ImageLabels:
    """Write every record's labels into whole-image arrays.

    Raises:
        ValueError: Records overlap, are misaligned, leave the image, or disagree with the
            encoding's output length for their spec.
    """
    ordered = sorted(records, key=lambda r: r.offset)
    return _label_arrays(data, encoding, np.asarray([r.offset for r in ordered], dtype=np.int64),
                         np.asarray([r.size for r in ordered], dtype=np.int64),
                         [r.spec_id for r in ordered], bit_labels=True)


def _label_image_loop(data: bytes, encoding: Encoding, ordered: Sequence[InstructionRecord]) -> None:
    """The record checks of ``label_image``, one record at a time: raises the first error."""
    end_prev = 0
    for rec in ordered:
        if rec.offset % 2 or rec.offset < end_prev or rec.offset + rec.size > len(data):
            raise ValueError(f"instruction record at {rec.offset:#x} is misaligned, overlapping or out of bounds")
        lab = encoding.labels(rec.spec_id)
        if lab.length_bits != rec.size * 8:
            raise ValueError(f"{rec.spec_id} at {rec.offset:#x}: record size {rec.size} != layout "
                             f"{lab.length_bits // 8}")
        CLASS_INDEX[rec.spec_id]
        end_prev = rec.offset + rec.size


def _label_arrays(data: bytes, encoding: Encoding, offsets: np.ndarray, sizes: np.ndarray,
                  specs: Sequence[str], *, bit_labels: bool) -> ImageLabels:
    """Vectorized ``label_image`` over records already sorted by offset (stable).

    ``bit_labels`` False leaves ``field_type``/``field_id`` None (row arrays and the record
    checks are the same). Any failed check reruns the per-record loop, which raises the error
    the record-at-a-time implementation raised.
    """
    rows = (len(data) + 1) // 2
    n = len(offsets)
    try:
        codes = np.fromiter((CLASS_INDEX.get(s, -1) for s in specs), dtype=np.int64, count=n)
        ok = not (codes < 0).any()
        if ok and n:
            ends = offsets + sizes
            prev = np.concatenate(([0], ends[:-1]))
            ok = not ((offsets % 2 != 0) | (offsets < prev) | (ends > len(data))).any()
        tables: dict[int, InstructionLabels] = {}
        if ok:
            for code in np.unique(codes).tolist():
                lab = encoding.labels(CLASS_NAMES[code])
                tables[code] = lab
                if (sizes[codes == code] * 8 != lab.length_bits).any():
                    ok = False
                    break
    except (KeyError, ValueError):
        ok = False
    if not ok:
        _label_image_loop(data, encoding, _records_from_arrays(offsets, sizes, specs))
        raise AssertionError("vectorized record checks disagree with the per-record loop")
    start = np.zeros(rows, dtype=np.uint8)
    length = np.zeros(rows, dtype=np.uint8)
    klass = np.full(rows, -1, dtype=np.int32)
    cover = np.full(rows, -1, dtype=np.int64)
    row = offsets // 2
    parcels = sizes // 2
    start[row] = 1
    length[row] = parcels
    klass[row] = codes
    if n:
        # Each record covers rows row .. row + parcels - 1 (records do not overlap).
        rep = np.repeat(row, parcels)
        steps = np.arange(len(rep), dtype=np.int64) - np.repeat(np.cumsum(parcels) - parcels, parcels)
        cover[rep + steps] = rep
    ftype = fid = None
    if bit_labels:
        ftype = np.full(rows * 16, FT_NOT_CODE, dtype=np.uint8)
        fid = np.full(rows * 16, -1, dtype=np.int16)
        for code, lab in tables.items() if not _native_scatter(offsets, codes, tables, ftype, fid) else ():
            bit0 = offsets[codes == code] * 8
            index = (bit0[:, None] + np.arange(lab.length_bits, dtype=np.int64)).ravel()
            ftype[index] = np.tile(lab.field_type, len(bit0))
            fid[index] = np.tile(lab.field_id, len(bit0))
    return ImageLabels(bytes(data), ftype, fid, start, length, klass, cover, offsets, sizes, list(specs))


def _native_scatter(offsets: np.ndarray, codes: np.ndarray, tables: dict[int, InstructionLabels],
                    ftype: np.ndarray, fid: np.ndarray) -> bool:
    """The bit-label loop of ``_label_arrays`` (records already checked there) through the native
    scrambler extension; False, with nothing written, when the backend is off or it declines."""
    from harness.scrambler import backend
    native = backend.engine()
    if native is None:
        return False
    if not (isinstance(offsets, np.ndarray) and offsets.dtype == np.int64 and codes.dtype == np.int64):
        backend.note_fallback()
        return False
    flat = {code: (lab.field_type, lab.field_id) for code, lab in tables.items()}
    if native.scatter_bit_labels(np.ascontiguousarray(offsets), np.ascontiguousarray(codes), flat, ftype, fid):
        return True
    backend.note_fallback()
    return False


@dataclass
class LoadedImage:
    """One image of one encoding: labels, codec and source-to-output offset map."""

    labels: ImageLabels
    encoding: Encoding
    offsets: OffsetMap


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_mapping_bytes(path: Path) -> bytes:
    """UTF-8 bytes of a mapping file's text, gunzipped when it is gzip data (``.json.gz``)."""
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw


def read_mapping_text(path: Path) -> str:
    """Text of a mapping file, gunzipped when it is gzip data (``.json.gz``)."""
    return read_mapping_bytes(path).decode("utf-8")


class ValidatedMappings:
    """Mappings validated by ``mapping_from_json`` in this run, reused for identical text.

    Keyed by the sha256 of the mapping text's bytes: a text is validated the first time it is
    seen and every later load of byte-identical text reuses that validated ``Mapping`` (and one
    ``Encoding`` per distinct mapping, so label tables are built once). Text whose bytes were
    never validated is always validated. Mappings are kept pickled (deduplicated by the
    pickle's sha256: the images of one encoding directory share one codebook), so a registry
    can be filled in worker processes and merged in the parent (``drain`` / ``merge``).
    """

    def __init__(self) -> None:
        self.by_text: dict[bytes, bytes] = {}   # sha256(text bytes) -> sha256(pickle)
        self.pickles: dict[bytes, bytes] = {}   # sha256(pickle) -> pickle of the validated Mapping
        self._encodings: dict[bytes, Encoding] = {}
        self._new: list[tuple[bytes, bytes]] = []
        self._sent: set[bytes] = set()

    def __len__(self) -> int:
        return len(self.by_text)

    def encoding(self, raw: bytes, text: str | None = None) -> Encoding:
        """The validated encoding of mapping text ``raw`` (validating it when it is new)."""
        key = hashlib.sha256(raw).digest()
        digest = self.by_text.get(key)
        if digest is None:
            mapping = mapping_from_json(raw.decode("utf-8") if text is None else text)
            blob = pickle.dumps(mapping, protocol=pickle.HIGHEST_PROTOCOL)
            digest = hashlib.sha256(blob).digest()
            self.by_text[key] = digest
            self.pickles.setdefault(digest, blob)
            self._new.append((key, digest))
            return self._encodings.setdefault(digest, Encoding(mapping))
        encoding = self._encodings.get(digest)
        if encoding is None:
            encoding = self._encodings[digest] = Encoding(pickle.loads(self.pickles[digest]))
        return encoding

    def drain(self) -> list[tuple[bytes, bytes, bytes | None]]:
        """Entries added since the last drain: (text sha, pickle sha, pickle or None when this
        registry already handed that pickle out)."""
        out = []
        for key, digest in self._new:
            blob = None if digest in self._sent else self.pickles[digest]
            self._sent.add(digest)
            out.append((key, digest, blob))
        self._new = []
        return out

    def merge(self, entries: Iterable[tuple[bytes, bytes, bytes | None]]) -> None:
        for key, digest, blob in entries:
            if blob is not None:
                self.pickles.setdefault(digest, blob)
            if digest in self.pickles:
                self.by_text.setdefault(key, digest)


@functools.lru_cache(maxsize=64)
def _manifest_mappings(manifest: str, mtime_ns: int, size: int) -> dict[str, str]:
    document = json.loads(Path(manifest).read_text(encoding="utf-8"))
    return {b["name"]: b["mapping"] for b in document.get("binaries", []) if "mapping" in b}


def mapping_path(encoding_dir: Path, stem: str) -> Path:
    """Mapping file of ``stem`` in one scrambled encoding directory.

    Uses ``binaries[].mapping`` of ``truth/manifest.json`` (so ``.json`` and ``.json.gz`` both
    work); without a manifest entry, the first existing of ``truth/mappings/<stem>.json`` and
    ``<stem>.json.gz``, else the ``.json`` path.
    """
    base = Path(encoding_dir)
    manifest = base / "truth" / "manifest.json"
    try:
        st = manifest.stat()
    except OSError:
        st = None
    if st is not None:
        rel = _manifest_mappings(str(manifest), st.st_mtime_ns, st.st_size).get(stem)
        if rel is not None:
            return base / rel
    plain = base / "truth" / "mappings" / f"{stem}.json"
    packed = plain.with_name(f"{stem}.json.gz")
    return packed if not plain.exists() and packed.exists() else plain


@dataclass
class CodeRows:
    """Row-only view of an image for window sampling (``WindowSampler`` reads these three)."""

    data: bytes
    code_rows: np.ndarray

    @property
    def rows(self) -> int:
        return len(self.code_rows)


_MISSING = object()


def _top_level_value(text: str, key: str) -> Any:
    """Value of a top-level key of an ``indent=2`` JSON object text, or ``_MISSING``.

    In such text a depth-1 key is the only thing that can follow a newline and exactly two
    spaces (strings hold no raw newlines, deeper keys are indented further).
    """
    marker = f'\n  "{key}": '
    at = text.find(marker)
    if at < 0:
        return _MISSING
    return json.JSONDecoder().raw_decode(text, at + len(marker))[0]


def _ordinary_code_rows(data: bytes, text: str, bin_path: Path) -> CodeRows | None:
    """Code rows of a VALIDATED ordinary (non-randomized) mapping from its ``code_ranges``.

    ``mapping_from_json`` guarantees that an ordinary mapping's instruction records tile its
    code ranges exactly (same input and output offsets, no padding) and that the ranges are
    even, sorted and inside the image, so the rows the records cover are the rows of the code
    ranges; this skips parsing the instruction list. None when the text is not laid out as
    expected (the caller then parses the whole document).
    """
    if not text.startswith('{\n  "'):
        return None
    output, ranges = _top_level_value(text, "output"), _top_level_value(text, "code_ranges")
    if output is _MISSING or ranges is _MISSING:
        return None
    if output["size"] != len(data) or output["sha256"] != _sha256(data):
        raise ValueError(f"{bin_path}: bytes do not match the mapping's output size/sha256")
    rows = (len(data) + 1) // 2
    mark = np.zeros(rows + 1, dtype=np.int64)
    for start, end in ranges:
        mark[start // 2] += 1
        mark[end // 2] -= 1
    return CodeRows(bytes(data), np.cumsum(mark[:-1]) > 0)


def load_scrambled_image(bin_path: Path, mapping_path: Path, *, bit_labels: bool = True,
                         mappings: ValidatedMappings | None = None, code_rows_only: bool = False) -> LoadedImage:
    """Load a scrambled image and its ``ad-scrambler-mapping/2`` truth record.

    ``mapping_path`` may be plain JSON or gzip-compressed JSON. ``bit_labels`` False skips the
    per-bit arrays (``field_type``/``field_id`` None; rows, records and checks as usual).
    ``code_rows_only`` returns ``labels`` as ``CodeRows`` (what window sampling needs; for an
    ordinary mapping read from its validated code ranges, without the instruction list).
    ``mappings`` reuses mappings already validated from byte-identical text.
    """
    data = Path(bin_path).read_bytes()
    raw = read_mapping_bytes(mapping_path)
    text = raw.decode("utf-8")
    if code_rows_only:
        encoding = mappings.encoding(raw, text) if mappings is not None else Encoding(mapping_from_json(text))
        if not encoding.mapping.randomize:
            rows = _ordinary_code_rows(data, text, bin_path)
            if rows is not None:
                return LoadedImage(rows, encoding, OffsetMap(None, False))
        document = json.loads(text)
    else:
        document = json.loads(text)
        if mappings is None:
            encoding = Encoding(mapping_from_json(text))
        else:
            encoding = mappings.encoding(raw, text)
    mapping = encoding.mapping
    output = document["output"]
    if output["size"] != len(data) or output["sha256"] != _sha256(data):
        raise ValueError(f"{bin_path}: bytes do not match the mapping's output size/sha256")
    labels = _label_arrays(data, encoding, *_document_record_arrays(document),
                           bit_labels=bit_labels and not code_rows_only)
    if code_rows_only:
        labels = CodeRows(labels.data, labels.code_rows)
    return LoadedImage(labels, encoding, OffsetMap(document["image"], mapping.randomize))


def label_transformed_image(data: bytes, mapping: Mapping, image: dict[str, Any], *,
                            bit_labels: bool = True) -> LoadedImage:
    """``load_scrambled_image`` without the JSON round trip, for an image transformed in memory.

    ``data`` is ``transform_image``'s output bytes, ``mapping`` the mapping it used and
    ``image`` its ``image`` metadata (what ``mapping_to_json`` writes under ``image``). The
    result has the arrays, codec and offset map a load of the written files gives.
    """
    encoding = Encoding(mapping)
    labels = _label_arrays(data, encoding, *_document_record_arrays({"image": image}), bit_labels=bit_labels)
    return LoadedImage(labels, encoding, OffsetMap(image, mapping.randomize))


_IDENTITY_ENCODING = Encoding(None)  # stateless apart from its label-table cache


def load_identity_image(bin_path: Path, sidecar_path: Path, *, bit_labels: bool = True,
                        code_rows_only: bool = False) -> LoadedImage:
    """Load an unscrambled source image (L0) using its ranges sidecar and the source decoder."""
    data = Path(bin_path).read_bytes()
    code_map = load_code_map(sidecar_path)
    analysis = analyze_image(data, code_map, level=0)
    insts = analysis.instructions
    offsets = np.fromiter((inst.offset for inst in insts), dtype=np.int64, count=len(insts))
    sizes = np.fromiter((inst.length for inst in insts), dtype=np.int64, count=len(insts))
    order = np.argsort(offsets, kind="stable")
    specs = [insts[i].spec_id for i in order.tolist()]
    encoding = _IDENTITY_ENCODING
    labels = _label_arrays(data, encoding, offsets[order], sizes[order], specs,
                           bit_labels=bit_labels and not code_rows_only)
    if code_rows_only:
        labels = CodeRows(labels.data, labels.code_rows)
    return LoadedImage(labels, encoding, OffsetMap(None, False))
