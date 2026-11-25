"""Scrambled instruction codec and code-range parsing.

Scrambled instructions are sequences of 16-bit parcels. Parcel ``k`` holds logical bits
``16k .. 16k+15`` of the instruction word and parcels follow each other in increasing address
order; the two bytes inside each parcel follow ``Mapping.parcel_endian``. A big-endian order
swaps the bytes of every parcel independently and never byte-swaps a 32-bit word as a whole.
The output length code lives in logical bits 0 and 1 of parcel 0 and is read through the
mapping's length predicate (``dispatch["length"]``), not through source RISC-V prefix rules.

``encode_scrambled`` places the semantic field values of one source constructor through the
mapping's format layout and checks that the word matches exactly that constructor's dispatch
cubes. ``decode_scrambled`` reads the length code, matches the logical word against the
validated disjoint cubes and inverts every field placement back to semantic values.
Source-format encoding and decoding stay in ``isa``; image walking stays in ``image``.

``parse_code_ranges`` validates code ranges: two-byte aligned, non-negative, nonempty,
within the image and pairwise disjoint.
"""
from __future__ import annotations

from collections.abc import Mapping as FieldValues
from typing import Any, Sequence

from . import backend
from .isa import FORMATS, INSTRUCTION_BY_ID, DecodedInstruction
from .layout import (
    constructor_pattern_table, decode_field, encode_field, fixed_constraints,
    gather_field, scatter_field,
)
from .mapping import Mapping
from .randomized import (
    PADDING_SPEC, PCREL_FORMATS, enabled_specs, format_id_for_spec, numeric_code, numeric_value,
)

__all__ = [
    "PADDING_SPEC", "decode_scrambled", "encode_scrambled", "enabled_spec_ids",
    "padding_bytes", "parse_code_ranges",
]

PARCEL_BYTES = 2
_Decoder = tuple[dict[int, int], dict[int, tuple[tuple[int, dict[int, str]], ...]]]
_SOURCE_SPEC_IDS = frozenset(INSTRUCTION_BY_ID)


def enabled_spec_ids(mapping: Mapping) -> frozenset[str]:
    """Source constructors encodable with the selected architectural registers."""
    if not mapping.randomize:
        return _SOURCE_SPEC_IDS
    enabled = mapping.derived.get("enabled_specs")
    if enabled is None:
        enabled = frozenset(spec.spec_id for spec in enabled_specs(mapping))
        mapping.derived["enabled_specs"] = enabled
    return enabled


def _parcels(word: int, bits: int, endian: str) -> bytes:
    return b"".join(((word >> (16 * k)) & 0xffff).to_bytes(2, endian) for k in range(bits // 16))


def padding_bytes(mapping: Mapping) -> bytes:
    """Return the executable 16-bit alignment NOP of a randomized mapping."""
    if not mapping.randomize:
        raise ValueError("padding_bytes requires randomized geometry")
    layout = mapping.formats["PADDING_NOP"]
    return _parcels(layout.fixed_value, layout.length_bits, mapping.parcel_endian)


def _decoder(mapping: Mapping) -> _Decoder:
    cached = mapping.derived.get("decoder")
    if cached is None:
        lengths = dict(mapping.dispatch["length"]["codes"])
        grouped: dict[int, dict[int, dict[int, str]]] = {}
        for spec_id, cubes in constructor_pattern_table(mapping).items():
            fid = format_id_for_spec(spec_id) if mapping.randomize else INSTRUCTION_BY_ID[spec_id].format_id
            bits = mapping.formats[fid].length_bits
            for mask, value in cubes:
                grouped.setdefault(bits, {}).setdefault(mask, {})[value] = spec_id
        cached = lengths, {bits: tuple(groups.items()) for bits, groups in grouped.items()}
        mapping.derived["decoder"] = cached
    return cached


def _match(mapping: Mapping, bits: int, word: int) -> str | None:
    for mask, values in _decoder(mapping)[1].get(bits, ()):
        spec_id = values.get(word & mask)
        if spec_id is not None:
            return spec_id
    return None


def encode_scrambled(spec_id: str, values: FieldValues[str, int], mapping: Mapping) -> bytes:
    """Encode semantic fields; widened PC-relative fields use their allocated signed range."""
    if not isinstance(values, FieldValues):
        raise ValueError(f"{spec_id}: field values must be a mapping")
    if spec_id == PADDING_SPEC and mapping.randomize:
        if values:
            raise ValueError("padding.nop has no operands")
        return padding_bytes(mapping)
    spec = INSTRUCTION_BY_ID.get(spec_id) if isinstance(spec_id, str) else None
    if spec is None:
        raise ValueError(f"unknown instruction {spec_id!r}")
    if spec_id not in enabled_spec_ids(mapping):
        raise ValueError(f"{spec_id} is disabled by the selected register architecture")
    source = FORMATS[spec.format_id]
    fid = format_id_for_spec(spec_id) if mapping.randomize else spec.format_id
    layout = mapping.formats[fid]
    unknown = set(values) - {fs.name for fs in source.fields}
    if unknown:
        raise ValueError(f"{spec_id}: unknown fields {sorted(map(repr, unknown))}")
    fixed = fixed_constraints(spec)
    word = layout.fixed_value
    for fs in source.fields:
        if fs.name in values:
            value = values[fs.name]
        elif fs.name in fixed:
            value = fixed[fs.name]
        else:
            raise ValueError(f"{spec_id}: missing value for field {fs.name!r}")
        if type(value) is not int:
            raise ValueError(f"{spec_id}: field {fs.name} must be an integer")
        if fs.name in fixed and value != fixed[fs.name]:
            raise ValueError(f"{spec_id}: field {fs.name} must be {fixed[fs.name]}")
        if fs.name not in layout.fields:
            continue
        fp = layout.fields[fs.name]
        try:
            if mapping.randomize and fs.kind == "immediate":
                encoded = numeric_code(fs, fp.width, value, spec.format_id in PCREL_FORMATS and fs.name == "imm")
            elif mapping.randomize and fs.kind == "register":
                encoded = value
            else:
                encoded = encode_field(fs, value)
            word |= scatter_field(fp, encoded)
        except ValueError as exc:
            raise ValueError(f"{spec_id}: {exc}") from None
    if _match(mapping, layout.length_bits, word) != spec_id:
        raise ValueError(f"{spec_id}: field values violate constructor constraints")
    return _parcels(word, layout.length_bits, mapping.parcel_endian)


def decode_scrambled(data: bytes, offset: int, end: int, mapping: Mapping) -> DecodedInstruction:
    """Decode a complete parcel stream without crossing ``end`` or accepting invalid codes."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("data must be bytes")
    if type(offset) is not int or type(end) is not int:
        raise ValueError("offset and end must be integers")
    if not 0 <= offset <= end <= len(data) or offset % 2:
        raise ValueError(f"invalid instruction bounds at offset 0x{offset:x}")
    if end - offset < 2:
        raise ValueError(f"truncated instruction at offset 0x{offset:x}")
    native = backend.engine()
    if native is not None:
        from ._native_setup import codec

        decoded = native.decode_scrambled(codec(native, mapping), data, offset, end)
        if decoded is not None:
            return decoded
        backend.note_fallback()  # the reference code below raises the exact error
    endian = mapping.parcel_endian
    first = int.from_bytes(data[offset:offset + 2], endian)
    bits = _decoder(mapping)[0][first & 3]
    size = bits // 8
    if offset + size > end:
        raise ValueError(f"truncated {bits}-bit instruction at offset 0x{offset:x}")
    word = sum(int.from_bytes(data[offset + 2 * k:offset + 2 * k + 2], endian) << (16 * k)
               for k in range(bits // 16))
    spec_id = _match(mapping, bits, word)
    if spec_id is None:
        raise ValueError(f"invalid scrambled instruction at offset 0x{offset:x}: encoding 0x{word:0{2 * size}x}")
    if spec_id == PADDING_SPEC:
        return DecodedInstruction(offset, spec_id, {}, word, size)
    spec = INSTRUCTION_BY_ID[spec_id]
    layout = mapping.formats[format_id_for_spec(spec_id) if mapping.randomize else spec.format_id]
    values = {}
    fixed = fixed_constraints(spec)
    for fs in FORMATS[spec.format_id].fields:
        if fs.name not in layout.fields:
            values[fs.name] = fixed[fs.name]
            continue
        fp = layout.fields[fs.name]
        try:
            encoded = gather_field(fp, word)
            if mapping.randomize and fs.kind == "immediate":
                value = numeric_value(fs, fp.width, encoded, spec.format_id in PCREL_FORMATS and fs.name == "imm")
            elif mapping.randomize and fs.kind == "register":
                value = encoded
            else:
                value = decode_field(fs, encoded)
            values[fs.name] = value
        except ValueError as exc:
            raise ValueError(f"invalid field {fs.name} at offset 0x{offset:x}: {exc}") from None
    return DecodedInstruction(offset, spec_id, values, word, size)


def _range_bounds(spec: Any) -> tuple[int, int]:
    if isinstance(spec, str):
        parts = spec.split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid code range {spec!r}: expected START:END")
        try:
            return int(parts[0], 0), int(parts[1], 0)
        except ValueError:
            raise ValueError(f"invalid code range {spec!r}: START and END must be integers") from None
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        if any(isinstance(v, bool) or not isinstance(v, int) for v in spec):
            raise ValueError(f"invalid code range {spec!r}: START and END must be non-boolean integers")
        return spec[0], spec[1]
    raise ValueError(f"invalid code range {spec!r}: expected 'START:END' or a [START, END] pair")


def parse_code_ranges(specs: Sequence[str | Sequence[int]], size: int) -> list[tuple[int, int]]:
    """Parse and validate code ranges against an image size.

    Accepts ``START:END`` strings (base-0 integers, e.g. hex with ``0x``) and
    ``[START, END]`` integer pairs. START and END must be non-negative, two-byte aligned,
    START < END <= size, and ranges pairwise disjoint (adjacent ranges allowed).

    Returns:
        Validated ``(start, end)`` ranges sorted by start.

    Raises:
        ValueError: On an empty list, malformed entry, boolean, negative, odd, empty,
            out-of-bounds or overlapping range, or an invalid size.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"size must be a non-negative integer, got {size!r}")
    if isinstance(specs, (str, bytes)) or not isinstance(specs, (list, tuple)):
        raise ValueError("code ranges must be a list of START:END strings or [START, END] pairs")
    if not specs:
        raise ValueError("at least one code range is required")
    ranges: list[tuple[int, int, Any]] = []
    for spec in specs:
        start, end = _range_bounds(spec)
        if start < 0:
            raise ValueError(f"invalid code range {spec!r}: START must be non-negative")
        if start % PARCEL_BYTES or end % PARCEL_BYTES:
            raise ValueError(f"invalid code range {spec!r}: START and END must be two-byte aligned")
        if start >= end:
            raise ValueError(f"invalid code range {spec!r}: START must be less than END")
        if end > size:
            raise ValueError(f"invalid code range {spec!r}: END must be <= binary size {size}")
        ranges.append((start, end, spec))
    ranges.sort(key=lambda r: (r[0], r[1]))
    for (_, cur_end, cur_spec), (next_start, _, next_spec) in zip(ranges, ranges[1:]):
        if cur_end > next_start:
            raise ValueError(f"overlapping code ranges {cur_spec!r} and {next_spec!r}")
    return [(start, end) for start, end, _ in ranges]
