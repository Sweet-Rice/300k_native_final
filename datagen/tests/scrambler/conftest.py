"""Shared pytest fixtures: deterministic RV32IMC source corpora for scrambler tests.

Every record is built from the source ISA tables (``FORMATS`` / ``INSTRUCTIONS``) and
round-tripped through the standard little-endian source codec, so consumers receive
real source bytes plus the semantic field values the decoder reports for them.

Fixture contracts:
    source_corpus: ``tuple[SourceInstruction, ...]`` covering every ``InstructionSpec``
        (RV32I, M, C and HINT specializations). Each spec contributes one sample per
        allowed field edge value (register domain ends including x0/x1/x2 and every
        compact/full alias x8..x15, numeric minimum/maximum/zero/one/minus-one,
        selector and reserved extremes) plus seeded random samples, always honouring
        fixed, nonzero and excluded field constraints.
    source_corpus_builder: ``build_source_corpus(seed, random_samples)`` for additional
        deterministic corpora with the same coverage rules.
    source_encoder: ``encode_source(spec_id, **operands) -> bytes``; fills the spec's
        fixed field values, zero for every other unnamed field, and checks that the
        source decoder returns the same spec and values.
    mixed_source_stream: ``MixedStream`` concatenating the corpus as one LE mixed
        16/32-bit stream whose 32-bit instructions start at both 0 and 2 modulo 4.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import pytest

from datagen.scrambler.isa import (
    FORMATS,
    INSTRUCTION_BY_ID,
    INSTRUCTIONS,
    decode_instruction,
    encode_instruction,
)

CORPUS_SEED = 0
RANDOM_SAMPLES_PER_SPEC = 6
MIXED_STREAM_SEED = 1


@dataclass(frozen=True)
class SourceInstruction:
    """One source instruction: canonical spec, decoded semantic values and LE bytes."""

    spec_id: str
    values: dict[str, int]
    data: bytes


@dataclass(frozen=True)
class MixedStream:
    """A contiguous source code stream and the start offset of each instruction."""

    data: bytes
    offsets: tuple[int, ...]
    instructions: tuple[SourceInstruction, ...]


def _numeric_bounds(field) -> tuple[int, int]:
    """Inclusive encoded-value bounds of a numeric field (before implicit low bits)."""
    width = len(field.positions)
    if field.signed:
        return -(1 << (width - 1)), (1 << (width - 1)) - 1
    return 0, (1 << width) - 1


def _register_domain(field) -> tuple[int, ...]:
    """Architectural registers addressable by a register field."""
    return tuple(field.register_domain) if field.register_domain else tuple(range(32))


def _allowed(spec, field, value: int) -> bool:
    """Whether a semantic field value satisfies the spec's declared constraints."""
    if field.name in spec.fixed_values:
        return value == spec.fixed_values[field.name]
    if field.name in spec.nonzero_fields and value == 0:
        return False
    return value not in spec.excluded_values.get(field.name, ())


def _edge_values(field) -> list[int]:
    """Boundary semantic values worth covering for one field."""
    if field.kind == "register":
        domain = _register_domain(field)
        return sorted({*domain[:3], domain[-1], *(reg for reg in range(8, 16) if reg in domain)})
    width = len(field.positions)
    if field.kind == "immediate":
        low, high = _numeric_bounds(field)
        encoded = {low, high, 0, 1, high - 1}
        if field.signed:
            encoded.add(-1)
        return [value << field.implicit_low for value in sorted(encoded) if low <= value <= high]
    return [0, (1 << width) - 1]


def _random_value(rng: random.Random, field) -> int:
    """Uniformly draw one representable semantic value for a field."""
    if field.kind == "register":
        return rng.choice(_register_domain(field))
    if field.kind == "immediate":
        low, high = _numeric_bounds(field)
        return rng.randint(low, high) << field.implicit_low
    return rng.randrange(1 << len(field.positions))


def _draw(rng: random.Random, spec, field) -> int:
    """Draw a random value that the spec's constraints accept for this field."""
    for _ in range(4096):
        value = _random_value(rng, field)
        if _allowed(spec, field, value):
            return value
    raise AssertionError(f"{spec.spec_id}.{field.name}: no allowed value found")


def _record(spec_id: str, values: dict[str, int]) -> SourceInstruction:
    """Encode values, decode them back and require an exact spec/value round trip."""
    data = encode_instruction(spec_id, values)
    decoded = decode_instruction(data, 0, len(data))
    assert decoded.spec_id == spec_id, (
        f"{spec_id} values {values} encode to {data.hex()} which decodes as {decoded.spec_id}"
    )
    assert decoded.length == len(data), f"{spec_id}: decoded length {decoded.length} != {len(data)}"
    assert decoded.offset == 0
    assert dict(decoded.values) == values, (
        f"{spec_id}: decode(encode(values)) changed values {values} -> {dict(decoded.values)}"
    )
    return SourceInstruction(spec_id, dict(decoded.values), data)


def build_source_corpus(
    seed: int = CORPUS_SEED, random_samples: int = RANDOM_SAMPLES_PER_SPEC
) -> tuple[SourceInstruction, ...]:
    """Build a deterministic corpus covering every source instruction specialization."""
    rng = random.Random(seed)
    corpus: list[SourceInstruction] = []
    seen: set[tuple[str, bytes]] = set()
    for spec in INSTRUCTIONS:
        fields = FORMATS[spec.format_id].fields
        overrides: list[dict[str, int]] = []
        for field in fields:
            if field.name in spec.fixed_values:
                continue
            for value in _edge_values(field):
                if _allowed(spec, field, value):
                    overrides.append({field.name: value})
        overrides.extend({} for _ in range(random_samples))
        for override in overrides:
            values = {
                field.name: (
                    spec.fixed_values[field.name]
                    if field.name in spec.fixed_values
                    else override.get(field.name, _draw(rng, spec, field))
                )
                for field in fields
            }
            record = _record(spec.spec_id, values)
            key = (record.spec_id, record.data)
            if key not in seen:
                seen.add(key)
                corpus.append(record)
    covered = {record.spec_id for record in corpus}
    missing = [spec.spec_id for spec in INSTRUCTIONS if spec.spec_id not in covered]
    assert not missing, f"corpus misses specs: {missing}"
    return tuple(corpus)


def encode_source(spec_id: str, **operands: int) -> bytes:
    """Encode one source instruction from named operand values.

    Fixed spec fields take their constraint value (an explicitly passed fixed field must
    agree); every other field not named is zero.
    """
    spec = INSTRUCTION_BY_ID[spec_id]
    fields = FORMATS[spec.format_id].fields
    unknown = set(operands) - {field.name for field in fields}
    if unknown:
        raise KeyError(f"{spec_id} ({spec.format_id}) has no fields {sorted(unknown)}")
    values: dict[str, int] = {}
    for field in fields:
        if field.name in spec.fixed_values:
            fixed = spec.fixed_values[field.name]
            if operands.get(field.name, fixed) != fixed:
                raise ValueError(f"{spec_id}.{field.name} is fixed to {fixed}")
            values[field.name] = fixed
        else:
            values[field.name] = operands.get(field.name, 0)
    return _record(spec_id, values).data


def build_mixed_stream(
    instructions: tuple[SourceInstruction, ...], seed: int = MIXED_STREAM_SEED
) -> MixedStream:
    """Concatenate a seeded shuffle of instructions into one contiguous source stream."""
    order = list(instructions)
    random.Random(seed).shuffle(order)
    data = bytearray()
    offsets: list[int] = []
    for record in order:
        offsets.append(len(data))
        data += record.data
    wide_alignments = {offset % 4 for offset, record in zip(offsets, order) if len(record.data) == 4}
    assert wide_alignments == {0, 2}, f"32-bit instruction alignments {wide_alignments} != {{0, 2}}"
    return MixedStream(bytes(data), tuple(offsets), tuple(order))


@pytest.fixture(scope="session")
def source_corpus() -> tuple[SourceInstruction, ...]:
    """Session-wide deterministic RV32IMC source corpus."""
    return build_source_corpus()


@pytest.fixture(scope="session")
def source_corpus_builder():
    """Function building additional deterministic source corpora."""
    return build_source_corpus


@pytest.fixture(scope="session")
def source_encoder():
    """Function encoding one source instruction from named operand values."""
    return encode_source


@pytest.fixture(scope="session")
def mixed_source_stream(source_corpus) -> MixedStream:
    """The session corpus as one mixed 16/32-bit little-endian source stream."""
    return build_mixed_stream(source_corpus)
