"""Behavior tests for the scrambled RV32IMC geometry, mapping metadata and scrambled codec.

Covers:
- Versioned deterministic seed streams; deterministic seed-only Level 0 and Level 1
  mappings, the Level 1 seed-selected instruction-parcel byte order over unchanged Level 0
  geometry, and rejection of levels 5+ and of randomization at level 0.
- Length-safe shared dispatch maps (quadrant keeps the 32-bit code 3, one 32-bit opcode map,
  funct3 per dispatch group, shared CB/CA funct2) and full/compact register codebooks that
  name the same architectural registers.
- Disjoint constructor match cubes that fix the length code, and exclusion constraints in
  the scrambled domain (c.lui versus c.addi16sp/HINT/reserved encodings).
- Exact reversibility of scrambled encode/decode at Levels 0-3 for every constructor, every
  accepted compressed source encoding and a mixed 16/32-bit stream in little and big parcel
  order, whose instructions hold the Level 0 logical word moved by the level's placement map;
  exact per-parcel byte layout of big parcels; constructor exclusions after Level 2 moves;
  length tags independent of source long-instruction prefixes; strict truncation/invalid errors.
- Code range parsing, reloaded Level 0-3 mappings consumed by full image restoration with
  unchanged data gaps, ISA-only language IDs and corrupted or parcel-order-tampered metadata
  rejection. Level 2 geometry and metadata invariants are covered by ``test_layouts.py``.
- CLI argument validation exit codes.

Environment / skip requirements:
- None: pure-Python tests with no external tool dependencies.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from datagen.scrambler.cli import main
from datagen.scrambler.image import CodeMap, restore_image, transform_image
from datagen.scrambler.isa import (
    FORMATS,
    INSTRUCTION_BY_ID,
    INSTRUCTIONS,
    decode_instruction,
    encode_instruction,
)
from datagen.scrambler.layout import (
    FieldPlacement,
    compile_patterns,
    constructor_patterns,
    decode_field,
    encode_field,
    gather_field,
    format_bit_maps,
    resolve_policy,
    scatter_field,
)
from datagen.scrambler.mapping import build_mapping, language_id, mapping_from_json, mapping_to_json
from datagen.scrambler.rng import SeedStream
from datagen.scrambler.transform import decode_scrambled, encode_scrambled, parse_code_ranges

SEEDS = (0, 1, 2, 42, 1234)
EXHAUSTIVE_SEED = 42
JSON_SEED = 42
# Levels >= 1 parcel order selected by SeedStream(seed, "v2:geometry:parcel-endian").randbelow(2).
LITTLE_PARCEL_SEEDS = (0, 2, 3)
BIG_PARCEL_SEEDS = (1, 4, 6, 7)
LITTLE_SEED = LITTLE_PARCEL_SEEDS[0]
BIG_SEED = BIG_PARCEL_SEEDS[0]


@pytest.fixture(scope="module")
def mappings():
    """Level 0 mappings for the covered seeds."""
    return {seed: build_mapping(seed, level=0) for seed in SEEDS}


@pytest.fixture(scope="module")
def level1_mappings():
    """Level 1 mappings whose seeds select little and big instruction parcels."""
    return {seed: build_mapping(seed, level=1) for seed in (LITTLE_SEED, BIG_SEED)}


@pytest.fixture(scope="module")
def level2_mappings():
    """Level 2 mappings whose seeds select little and big instruction parcels."""
    return {seed: build_mapping(seed, level=2) for seed in (LITTLE_SEED, BIG_SEED)}


@pytest.fixture(scope="module")
def level3_mappings():
    """Level 3 mappings whose seeds select little and big instruction parcels."""
    return {seed: build_mapping(seed, level=3) for seed in (LITTLE_SEED, BIG_SEED)}


@pytest.fixture(scope="module")
def level4_mappings():
    """Level 4 mappings whose seeds select little and big instruction parcels."""
    return {seed: build_mapping(seed, level=4) for seed in (LITTLE_SEED, BIG_SEED)}


@pytest.fixture(scope="module")
def mappings_by_level(mappings, level1_mappings, level2_mappings, level3_mappings, level4_mappings):
    """Covered mappings keyed by level, then seed."""
    return {0: mappings, 1: level1_mappings, 2: level2_mappings, 3: level3_mappings, 4: level4_mappings}


def _swap_parcels(data: bytes) -> bytes:
    """Swap the two bytes inside every 16-bit parcel, keeping the parcel order."""
    return b"".join(data[i:i + 2][::-1] for i in range(0, len(data), 2))


def _logical_word(data: bytes, endian: str) -> int:
    """Logical instruction word whose parcel k (bits 16k..16k+15) is at byte 2k in ``endian``."""
    return sum(int.from_bytes(data[i:i + 2], endian) << (8 * i) for i in range(0, len(data), 2))


def _move_bits(word: int, bit_map: tuple[int, ...]) -> int:
    """Word holding bit ``p`` of ``word`` at bit ``bit_map[p]``."""
    return sum(1 << bit_map[bit] for bit in range(len(bit_map)) if word >> bit & 1)


def _fixed(spec) -> dict[str, int]:
    """Fixed source selector values of a constructor, with the implied 32-bit length code."""
    fixed = dict(spec.fixed_values)
    if FORMATS[spec.format_id].length_bits == 32:
        fixed.setdefault("quadrant", 3)
    return fixed


def _field_names(spec) -> set[str]:
    return {fs.name for fs in FORMATS[spec.format_id].fields}


def _decodes(data: bytes, mapping) -> bool:
    try:
        decode_scrambled(data, 0, len(data), mapping)
    except ValueError:
        return False
    return True


def test_seed_stream_labels_are_versioned_and_deterministic():
    """Streams depend on seed and label, and only versioned labels are accepted."""
    draw = SeedStream(7, "v2:test:a").shuffle(range(64))
    assert draw == SeedStream(7, "v2:test:a").shuffle(range(64))
    assert draw != SeedStream(7, "v2:test:b").shuffle(range(64))
    assert draw != SeedStream(8, "v2:test:a").shuffle(range(64))
    for label in ("test:a", "unversioned:test:a", "v2:", ""):
        with pytest.raises(ValueError):
            SeedStream(7, label)
    for seed in (-1, True):
        with pytest.raises(ValueError):
            SeedStream(seed, "v2:test:a")


def test_seed_stream_rejects_unsampleable_bounds():
    """Invalid draw bounds fail instead of truncating values or looping forever."""
    stream = SeedStream(7, "v2:test:bounds")
    for bound in (0, -1, True, False, 1.5, "8", (1 << 64) + 1):
        with pytest.raises(ValueError):
            stream.randbelow(bound)
    for bound in (1, 2, 3, 255, 1 << 64):
        assert all(0 <= stream.randbelow(bound) < bound for _ in range(16))


def test_field_placements_invert_codebooks_bit_order_and_masks():
    """The mask applies to logical encoded bits before their independent destinations."""
    placement = FieldPlacement(
        width=3, positions=(7, 2, 5), mask=0b101, codebook=(6, 0, 7, 4, 5, 2, 1, 3)
    )
    assert scatter_field(placement, 0) == 0b10000100
    assert scatter_field(placement, 2) == 0b00000100
    for encoded in range(8):
        assert gather_field(placement, scatter_field(placement, encoded)) == encoded
    sparse = FieldPlacement(width=3, positions=(7, 2, 5), codebook=(1, 6, 3))
    with pytest.raises(ValueError, match="not assigned"):
        gather_field(sparse, 0)
    for encoded in (-1, 3, True):
        with pytest.raises(ValueError):
            scatter_field(sparse, encoded)
    with pytest.raises(ValueError):
        gather_field(placement, -1)


@pytest.mark.parametrize(
    "format_id,field_name,encoded,semantic",
    [
        ("CL", "rd", 0, 8),
        ("CL", "rs1", 7, 15),
        ("B", "imm", 0x800, -4096),
        ("U", "imm", 0xFFFFF, 0xFFFFF000),
        ("CI_LUI", "imm", 0x20, -0x20000),
        ("CI_ADDI16SP", "imm", 0x3F, -16),
        ("CJ", "imm", 0x7FF, -2),
    ],
)
def test_layout_field_values_follow_source_semantic_domains(format_id, field_name, encoded, semantic):
    """Compact registers and scaled/signed immediates keep their architectural values."""
    field = next(fs for fs in FORMATS[format_id].fields if fs.name == field_name)
    assert decode_field(field, encoded) == semantic
    assert encode_field(field, semantic) == encoded
    for invalid in (-1, 1 << len(field.positions), True):
        with pytest.raises(ValueError):
            decode_field(field, invalid)


def test_build_mapping_is_deterministic_and_seed_only(mappings):
    """Same seed reproduces the mapping; non-random geometry ignores the used registers."""
    for seed, mapping in mappings.items():
        assert build_mapping(seed, level=0) == mapping
        assert build_mapping(seed, level=0, used_registers=(0, 1, 2, 31)) == mapping
    assert len({language_id(mapping) for mapping in mappings.values()}) == len(mappings)


def test_build_mapping_rejects_unsupported_requests():
    """Require an enabled tier, level-compatible options and valid argument types."""
    with pytest.raises(TypeError):
        build_mapping(1)  # type: ignore[call-arg]
    for level in (5, -1, True, False, "0", "1", "2", "3", "4", 1.0, 2.0, 3.0, 4.0, None):
        with pytest.raises(ValueError):
            build_mapping(1, level=level)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="--randomize requires --level >= 1"):
        build_mapping(1, level=0, randomize=True)
    for level in (0, 1, 2, 3, 4):
        for seed in (-1, True, 1.0):
            with pytest.raises(ValueError):
                build_mapping(seed, level=level)  # type: ignore[arg-type]
        for used in ((32,), (True,), (-1,), "x1"):
            with pytest.raises(ValueError):
                build_mapping(1, level=level, used_registers=used)  # type: ignore[arg-type]
        for randomize in (0, 1, "false", None):
            with pytest.raises(ValueError):
                build_mapping(1, level=level, randomize=randomize)


def test_parcel_endian_is_little_at_level0_and_seed_selected_at_level1(mappings, level1_mappings):
    """Level 1 keeps the Level 0 geometry and draws only the parcel byte order from the seed."""
    assert {mapping.parcel_endian for mapping in mappings.values()} == {"little"}
    selected = {}
    for seed in range(8):
        mapping = build_mapping(seed, level=1)
        draw = SeedStream(seed, "v2:geometry:parcel-endian").randbelow(2)
        assert mapping.parcel_endian == ("little", "big")[draw]
        level0 = build_mapping(seed, level=0)
        assert replace(mapping, level=0, parcel_endian="little") == level0
        assert (language_id(mapping) == language_id(level0)) == (mapping.parcel_endian == "little")
        selected[seed] = mapping.parcel_endian
    assert all(selected[seed] == "little" for seed in LITTLE_PARCEL_SEEDS)
    assert all(selected[seed] == "big" for seed in BIG_PARCEL_SEEDS)
    for seed, mapping in level1_mappings.items():
        assert build_mapping(seed, level=1, used_registers=(0, 1, 2, 31)) == mapping




def test_level0_geometry_keeps_lengths_and_shares_dispatch_maps(mappings):
    """Fields stay in their source bits and selectors read before dispatch share one map."""
    for mapping in mappings.values():
        quadrants = {layout.fields["quadrant"] for layout in mapping.formats.values()}
        assert len(quadrants) == 1
        quadrant = quadrants.pop()
        assert quadrant.positions == (0, 1) and quadrant.mask == 0
        assert quadrant.codebook[3] == 3 and sorted(quadrant.codebook[:3]) == [0, 1, 2]
        for fid, src in FORMATS.items():
            layout = mapping.formats[fid]
            assert layout.length_bits == src.length_bits
            for fs in src.fields:
                assert sorted(layout.fields[fs.name].positions) == sorted(fs.positions)

        opcode = {
            mapping.formats[fid].fields["opcode"] for fid, src in FORMATS.items() if src.length_bits == 32
        }
        assert len(opcode) == 1

        funct3: dict[tuple, set] = {}
        funct2: set = set()
        for spec in INSTRUCTIONS:
            fixed = _fixed(spec)
            layout = mapping.formats[spec.format_id]
            if "funct3" in _field_names(spec):
                group = (layout.length_bits, fixed["quadrant"], fixed.get("opcode"))
                funct3.setdefault(group, set()).add(layout.fields["funct3"])
            if layout.length_bits == 16 and fixed["quadrant"] == 1 and fixed.get("funct3") == 4:
                funct2.add(layout.fields["funct2"])
        assert funct3 and all(len(placements) == 1 for placements in funct3.values())
        assert len(funct2) == 1


def test_register_codebooks_share_architectural_storage(mappings):
    """Full fields use register_codes; compact x8..x15 fields share one separate permutation."""
    for mapping in mappings.values():
        assert mapping.registers == tuple(range(32))
        assert sorted(mapping.register_codes.values()) == list(range(32))
        compact = set()
        for fid, src in FORMATS.items():
            for fs in src.fields:
                if fs.kind != "register":
                    continue
                placement = mapping.formats[fid].fields[fs.name]
                domain = tuple(fs.register_domain)
                if domain == tuple(range(32)):
                    assert placement.codebook == tuple(mapping.register_codes[reg] for reg in domain)
                else:
                    assert domain == tuple(range(8, 16))
                    compact.add(placement.codebook)
        assert len(compact) == 1
        assert sorted(compact.pop()) == list(range(8))


def test_full_and_compact_codecs_name_the_same_registers(mappings, source_encoder):
    """Consumers recover x8..x15 identically from full and local compressed codebooks."""
    for mapping in mappings.values():
        for reg in range(8, 16):
            other = 23 - reg
            for spec_id, operands in (
                ("add", {"rd": reg, "rs1": other, "rs2": reg}),
                ("c.sub", {"rd": reg, "rs2": other}),
            ):
                data = source_encoder(spec_id, **operands)
                source = decode_instruction(data, 0, len(data))
                out = encode_scrambled(spec_id, source.values, mapping)
                decoded = decode_scrambled(out, 0, len(out), mapping)
                assert decoded.spec_id == spec_id
                assert all(decoded.values[name] == value for name, value in operands.items())
                assert encode_instruction(decoded.spec_id, decoded.values) == data


def test_constructor_patterns_are_disjoint_and_fix_the_length_code(mappings):
    """Every constructor has cubes fixing its length code; no two constructors overlap."""
    for mapping in mappings.values():
        by_length: dict[int, list[tuple[str, int, int]]] = {}
        for spec in INSTRUCTIONS:
            length = FORMATS[spec.format_id].length_bits
            cubes = constructor_patterns(mapping, spec)
            assert cubes, spec.spec_id
            for mask, value in cubes:
                assert mask & 3 == 3
                assert (value & 3 == 3) == (length == 32)
                assert mask >> length == 0 and value & ~mask == 0
                by_length.setdefault(length, []).append((spec.spec_id, mask, value))
        for entries in by_length.values():
            for i, (id_a, mask_a, value_a) in enumerate(entries):
                for id_b, mask_b, value_b in entries[i + 1:]:
                    assert (value_a ^ value_b) & mask_a & mask_b, f"{id_a} overlaps {id_b}"


def test_scrambled_encoding_respects_constructor_exclusions(mappings, level2_mappings, level3_mappings):
    """c.lui keeps excluding rd=x0/x2 and imm=0 after codebook substitution and Level 2/3 moves;
    c.addi16sp requires rd=x2 and imm!=0."""
    lui = decode_instruction(b"\x85\x60", 0, 2)  # c.lui x1, 0x1
    assert lui.spec_id == "c.lui"
    addi16sp = decode_instruction(b"\x01\x71", 0, 2)  # c.addi16sp x2, -512
    assert addi16sp.spec_id == "c.addi16sp"
    for mapping in (*mappings.values(), *level2_mappings.values(), *level3_mappings.values()):
        out_lui = encode_scrambled("c.lui", lui.values, mapping)
        assert decode_scrambled(out_lui, 0, 2, mapping).values == lui.values
        for change in ({"rd": 2}, {"rd": 0}, {"imm": 0}):
            with pytest.raises(ValueError):
                encode_scrambled("c.lui", {**lui.values, **change}, mapping)
        out_sp = encode_scrambled("c.addi16sp", addi16sp.values, mapping)
        assert decode_scrambled(out_sp, 0, 2, mapping).values == addi16sp.values
        for change in ({"rd": 1}, {"imm": 0}):
            with pytest.raises(ValueError):
                encode_scrambled("c.addi16sp", {**addi16sp.values, **change}, mapping)


@pytest.mark.parametrize(
    ("level", "seed"),
    [
        *((0, seed) for seed in SEEDS),
        (1, LITTLE_SEED),
        (1, BIG_SEED),
        (2, LITTLE_SEED),
        (2, BIG_SEED),
        (3, LITTLE_SEED),
        (3, BIG_SEED),
        (4, LITTLE_SEED),
        (4, BIG_SEED),
    ],
)
def test_every_constructor_round_trips(mappings_by_level, source_corpus, level, seed):
    """Every corpus instruction scrambles, decodes to the same values and re-encodes exactly."""
    mapping = mappings_by_level[level][seed]
    changed = 0
    covered = set()
    for record in source_corpus:
        out = encode_scrambled(record.spec_id, record.values, mapping)
        assert len(out) == len(record.data)
        back = decode_scrambled(out, 0, len(out), mapping)
        assert (back.offset, back.spec_id, back.length) == (0, record.spec_id, len(out))
        assert back.values == record.values
        assert back.raw == _logical_word(out, mapping.parcel_endian)
        assert encode_instruction(back.spec_id, back.values) == record.data
        changed += out != record.data
        covered.add(record.spec_id)
    assert covered == set(INSTRUCTION_BY_ID)
    assert changed > len(source_corpus) // 2


def test_big_parcels_byte_swap_each_parcel_in_place(mappings, level1_mappings, source_corpus):
    """Big parcels carry the Level 0 logical word of the same seed with the two bytes of every
    16-bit parcel swapped; parcel 0 (logical bits 0..15) stays at the lowest address and a
    32-bit word is never byte-swapped as a whole."""
    little, big = mappings[BIG_SEED], level1_mappings[BIG_SEED]
    assert (little.parcel_endian, big.parcel_endian) == ("little", "big")
    lengths = set()
    for record in source_corpus:
        reference = encode_scrambled(record.spec_id, record.values, little)
        out = encode_scrambled(record.spec_id, record.values, big)
        word = int.from_bytes(reference, "little")
        expected = [(word >> 8) & 0xFF, word & 0xFF]
        if len(reference) == 4:
            expected += [(word >> 24) & 0xFF, (word >> 16) & 0xFF]
        assert list(out) == expected, record.spec_id
        back = decode_scrambled(out, 0, len(out), big)
        assert (back.spec_id, back.values, back.raw, back.length) == (
            record.spec_id, record.values, word, len(out)
        )
        lengths.add(len(out))
    assert lengths == {2, 4}


def test_fixed_scrambled_fields_may_be_omitted(mappings, source_corpus):
    """Omitting fixed fields produces the same consumer-visible instruction and bytes."""
    mapping = mappings[EXHAUSTIVE_SEED]
    for record in source_corpus:
        fixed = INSTRUCTION_BY_ID[record.spec_id].fixed_values
        operands = {name: value for name, value in record.values.items() if name not in fixed}
        out = encode_scrambled(record.spec_id, operands, mapping)
        assert out == encode_scrambled(record.spec_id, record.values, mapping)
        decoded = decode_scrambled(out, 0, len(out), mapping)
        assert decoded.spec_id == record.spec_id and decoded.values == record.values


@pytest.mark.parametrize(
    ("level", "seed"), [(0, EXHAUSTIVE_SEED), (1, BIG_SEED), (2, LITTLE_SEED), (2, BIG_SEED)]
)
def test_compressed_encoding_space_is_exactly_reversible(mappings_by_level, level, seed):
    """All 65536 compressed words: accepted ones invert exactly, and the scrambled decoder
    accepts precisely the images of accepted source encodings in the mapping's parcel order."""
    mapping = mappings_by_level[level][seed]
    images: set[int] = set()
    accepted = 0
    for word in range(1 << 16):
        if word & 3 == 3:
            continue
        data = word.to_bytes(2, "little")
        try:
            source = decode_instruction(data, 0, 2)
        except ValueError:
            continue
        accepted += 1
        out = encode_scrambled(source.spec_id, source.values, mapping)
        back = decode_scrambled(out, 0, 2, mapping)
        assert back.spec_id == source.spec_id and back.values == source.values
        assert encode_instruction(back.spec_id, back.values) == data
        images.add(back.raw)
    assert accepted and len(images) == accepted
    for word in range(1 << 16):
        if word & 3 == 3:
            continue
        assert _decodes(word.to_bytes(2, mapping.parcel_endian), mapping) == (word in images), hex(word)


@pytest.mark.parametrize(
    ("level", "seed"),
    [
        (0, 0),
        (1, LITTLE_SEED),
        (1, BIG_SEED),
        (2, LITTLE_SEED),
        (2, BIG_SEED),
        (3, LITTLE_SEED),
        (3, BIG_SEED),
        (4, LITTLE_SEED),
        (4, BIG_SEED),
    ],
)
def test_mixed_stream_decodes_sequentially_and_restores(mappings_by_level, mixed_source_stream, level, seed):
    """Mixed 16/32-bit streams (32-bit at 2 mod 4 too) decode by returned length. Each
    instruction holds the Level 0 logical word of its seed with every bit sent through the
    level's placement map (identity below Level 2), in the mapping's parcel byte order."""
    mapping = mappings_by_level[level][seed]
    bit_maps = format_bit_maps(resolve_policy(level), seed)
    out = b"".join(
        encode_scrambled(record.spec_id, record.values, mapping) for record in mixed_source_stream.instructions
    )
    assert len(out) == len(mixed_source_stream.data)
    pos = 0
    restored = bytearray()
    for offset, record in zip(mixed_source_stream.offsets, mixed_source_stream.instructions):
        assert pos == offset
        decoded = decode_scrambled(out, pos, len(out), mapping)
        assert (decoded.offset, decoded.spec_id, decoded.values) == (pos, record.spec_id, record.values)
        level0 = encode_scrambled(record.spec_id, record.values, mappings_by_level[0][seed])
        expected = _move_bits(
            _logical_word(level0, "little"), bit_maps[INSTRUCTION_BY_ID[decoded.spec_id].format_id]
        )
        assert _logical_word(out[pos:pos + decoded.length], mapping.parcel_endian) == expected
        restored += encode_instruction(decoded.spec_id, decoded.values)
        pos += decoded.length
    assert pos == len(out)
    assert bytes(restored) == mixed_source_stream.data


def test_scrambled_length_predicate_does_not_use_source_long_prefix_rules(mappings, source_encoder):
    """A valid mapped 32-bit opcode may start with the source >=48-bit prefix."""
    mapping = mappings[0]
    spec = INSTRUCTION_BY_ID["addi"]
    opcode = spec.fixed_values["opcode"]
    unit = next(unit for unit in mapping.units.values() if ("I", "opcode") in unit.fields)
    table = list(unit.table)
    previous = table.index(31)
    table[opcode], table[previous] = table[previous], table[opcode]
    changed_unit = replace(unit, function="permute", params={}, table=tuple(table))
    formats = dict(mapping.formats)
    for fid, name in unit.fields:
        layout = formats[fid]
        fields = {**layout.fields, name: replace(layout.fields[name], codebook=tuple(table))}
        formats[fid] = replace(layout, fields=fields)
    patterns = compile_patterns(formats)
    dispatch = {
        **mapping.dispatch,
        "patterns": {name: [list(cube) for cube in cubes] for name, cubes in patterns.items()},
    }
    changed = replace(mapping, formats=formats, units={**mapping.units, unit.name: changed_unit}, dispatch=dispatch)
    data = source_encoder("addi", rd=1, rs1=2, imm=-1)
    original, result, text = _publish(changed, data)
    loaded = mapping_from_json(text)
    scrambled = result.data[4:8]
    assert scrambled[0] & 0x1F == 0x1F
    decoded = decode_scrambled(scrambled, 0, 4, loaded)
    assert decoded.spec_id == "addi" and decoded.values["imm"] == -1
    assert encode_instruction(decoded.spec_id, decoded.values) == data
    assert restore_image(result.data, loaded, json.loads(text)["image"]) == original


def test_decode_scrambled_reports_truncation_and_invalid_encodings(mappings, source_corpus):
    """Truncated and unmatched encodings fail with their offset; bounds are validated."""
    mapping = mappings[1]
    narrow = next(record for record in source_corpus if len(record.data) == 2)
    wide = next(record for record in source_corpus if len(record.data) == 4)
    stream = encode_scrambled(narrow.spec_id, narrow.values, mapping) + encode_scrambled(
        wide.spec_id, wide.values, mapping
    )
    with pytest.raises(ValueError, match=r"offset 0x2\b"):
        decode_scrambled(stream, 2, len(stream) - 2, mapping)
    with pytest.raises(ValueError, match=r"offset 0x2\b"):
        decode_scrambled(stream, 2, 3, mapping)
    with pytest.raises(ValueError, match=r"offset 0x2\b"):
        decode_scrambled(stream, 2, 2, mapping)
    for offset, end in ((1, len(stream)), (True, len(stream)), (0, len(stream) + 2), (4, 2)):
        with pytest.raises(ValueError):
            decode_scrambled(stream, offset, end, mapping)
    invalid = next(
        word for word in range(1 << 16) if word & 3 != 3 and not _decodes(word.to_bytes(2, "little"), mapping)
    )
    with pytest.raises(ValueError, match=rf"offset 0x4\b.*0x{invalid:04x}"):
        decode_scrambled(bytes(4) + invalid.to_bytes(2, "little"), 4, 6, mapping)


def test_encode_scrambled_rejects_bad_requests(mappings, source_corpus):
    """Unknown constructors/fields, out-of-domain, boolean and missing values are rejected."""
    mapping = mappings[1]
    record, register = next(
        (record, fs.name)
        for record in source_corpus
        for fs in FORMATS[INSTRUCTION_BY_ID[record.spec_id].format_id].fields
        if fs.kind == "register"
        and tuple(fs.register_domain) == tuple(range(32))
        and fs.name not in INSTRUCTION_BY_ID[record.spec_id].fixed_values
    )
    missing = {name: value for name, value in record.values.items() if name != register}
    requests = (
        ("not-an-instruction", record.values),
        (record.spec_id, {**record.values, "bogus": 1}),
        (record.spec_id, {**record.values, register: 32}),
        (record.spec_id, {**record.values, register: True}),
        (record.spec_id, missing),
        (record.spec_id, {**record.values, 0: 1, None: 2}),
    )
    for spec_id, values in requests:
        with pytest.raises(ValueError):
            encode_scrambled(spec_id, values, mapping)


def test_parse_code_ranges_accepts_strings_and_pairs():
    """Strings and integer pairs normalize to sorted two-byte-aligned ranges."""
    assert parse_code_ranges(["0x10:0x20", (2, 6), [0x20, 0x22]], 0x40) == [(2, 6), (0x10, 0x20), (0x20, 0x22)]


@pytest.mark.parametrize(
    "specs",
    [
        [],
        ["1:8"],
        ["0:7"],
        ["8:8"],
        ["8:4"],
        ["-2:4"],
        ["0:66"],
        ["0:16", "14:24"],
        [(True, 4)],
        [(0, 4.0)],
        [(0, 2, 4)],
        ["0x10"],
        ["a:b"],
        [None],
        "0:4",
    ],
)
def test_parse_code_ranges_rejects_invalid(specs):
    """Empty, malformed, boolean, negative, odd, empty-span, out-of-bounds and overlaps fail."""
    with pytest.raises(ValueError):
        parse_code_ranges(specs, 64)


def _publish(mapping, code: bytes, base: int = 0x1000) -> tuple[bytes, object, str]:
    """Scramble ``code`` between two data gaps and serialize the mapping metadata."""
    data = b"DATA" + code + b"\xff\xff\x13\x00"
    result = transform_image(data, mapping, CodeMap(code_ranges=((4, 4 + len(code)),), base_address=base))
    text = mapping_to_json(
        mapping,
        input_info={"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)},
        output_info={"sha256": hashlib.sha256(result.data).hexdigest(), "size": len(result.data)},
        code_ranges=result.code_ranges,
        input_code_ranges=result.input_code_ranges,
        image=result.image,
    )
    return data, result, text


def test_mapping_json_round_trips_with_isa_only_language_id(mappings, mixed_source_stream):
    """Serialized mappings reload equal; the language ID ignores file and image metadata."""
    mapping = mappings[JSON_SEED]
    data, result, text = _publish(mapping, mixed_source_stream.data)
    assert result.data[:4] == data[:4] and result.data[-4:] == data[-4:]
    assert result.data != data
    loaded = mapping_from_json(text)
    assert loaded == mapping
    assert re.fullmatch(r"ADScrambled:LE:32:v2-[0-9a-f]{64}", language_id(loaded))
    assert restore_image(result.data, loaded, json.loads(text)["image"]) == data
    assert json.loads(text)["language_id"] == language_id(mapping)
    small = b"".join(record.data for record in mixed_source_stream.instructions[:5])
    _, _, other = _publish(build_mapping(JSON_SEED, level=0), small, base=0)
    assert json.loads(other)["language_id"] == language_id(mapping)
    assert _publish(build_mapping(JSON_SEED, level=0), mixed_source_stream.data)[2] == text
    assert language_id(replace(mapping, seed=mapping.seed + 1)) == language_id(mapping)


@pytest.mark.parametrize("seed", [LITTLE_SEED, BIG_SEED])
def test_level1_mapping_json_round_trips_with_parcel_order(mappings, level1_mappings, mixed_source_stream, seed):
    """Level 1 metadata reloads equal and restores exactly; data gaps stay unchanged, code
    holds the Level 0 parcels byte-swapped per parcel when big, and the ISA-only language ID
    differs from Level 0 exactly when the parcel order does."""
    mapping = level1_mappings[seed]
    data, result, text = _publish(mapping, mixed_source_stream.data)
    document = json.loads(text)
    assert (document["level"], document["parcel_endian"]) == (1, mapping.parcel_endian)
    loaded = mapping_from_json(text)
    assert loaded == mapping
    assert restore_image(result.data, loaded, document["image"]) == data
    assert result.data[:4] == data[:4] and result.data[-4:] == data[-4:]
    level0_code = _publish(mappings[seed], mixed_source_stream.data)[1].data[4:-4]
    expected_code = _swap_parcels(level0_code) if mapping.parcel_endian == "big" else level0_code
    assert result.data[4:-4] == expected_code
    assert (document["language_id"] == language_id(mappings[seed])) == (mapping.parcel_endian == "little")


@pytest.mark.parametrize(
    ("level", "seed"),
    [(0, JSON_SEED), (1, BIG_SEED), (2, LITTLE_SEED), (2, BIG_SEED), (3, LITTLE_SEED), (3, BIG_SEED), (4, LITTLE_SEED), (4, BIG_SEED)],
)
def test_serialized_mapping_restores_multiple_adjacent_and_separated_ranges(
    mappings_by_level, source_encoder, level, seed
):
    """Reloaded geometry drives exact image reversal, including adjacent range boundaries."""
    mapping = mappings_by_level[level][seed]
    first = source_encoder("c.nop")
    second = source_encoder("addi", rd=8, rs1=15, imm=-2048)
    third = source_encoder("c.swsp", rs2=8, imm=252)
    data = b"DATA" + first + second + b"\xff\xff" + third + b"\xa5"
    code_map = CodeMap(code_ranges=((4, 6), (6, 10), (12, 14)), base_address=0x2000)
    result = transform_image(data, mapping, code_map)
    text = mapping_to_json(
        mapping,
        input_info={"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)},
        output_info={"sha256": hashlib.sha256(result.data).hexdigest(), "size": len(result.data)},
        code_ranges=result.code_ranges,
        input_code_ranges=result.input_code_ranges,
        image=result.image,
    )
    loaded = mapping_from_json(text)
    assert restore_image(result.data, loaded, json.loads(text)["image"]) == data
    assert result.data[:4] == b"DATA"
    assert result.data[10:12] == b"\xff\xff" and result.data[-1:] == b"\xa5"
    for start, end in code_map.code_ranges:
        source = decode_instruction(data, start, end)
        decoded = decode_scrambled(result.data, start, end, loaded)
        assert (decoded.offset, decoded.length, decoded.spec_id, decoded.values) == (
            start, source.length, source.spec_id, source.values
        )


def _swap_register_codes(doc):
    codes = doc["registers"]["codes"]
    codes[1][1], codes[2][1] = codes[2][1], codes[1][1]


def _collide_codebook(doc):
    codebook = doc["formats"]["R"]["fields"]["rd"]["codebook"]
    codebook[1] = codebook[0]


def _break_quadrant(doc):
    codebook = doc["formats"]["R"]["fields"]["quadrant"]["codebook"]
    codebook[2], codebook[3] = codebook[3], codebook[2]


def _swap_unit_table(doc):
    table = doc["units"]["quadrant"]["table"]
    table[0], table[1] = table[1], table[0]


def _flip_pattern(doc):
    cube = next(iter(doc["dispatch"]["patterns"].values()))[0]
    cube[1] ^= cube[0] & -cube[0]


def _overlap_positions(doc):
    fields = doc["formats"]["R"]["fields"]
    fields["rd"]["positions"][0] = fields["rs1"]["positions"][0]


def _shift_instruction(doc):
    doc["image"]["instructions"][1]["output_offset"] += 2


def _shrink_code_range(doc):
    doc["code_ranges"][0][1] -= 2


def _split_compact_register_unit(doc):
    unit = doc["units"]["registers.compact"]
    independent = copy.deepcopy(unit)
    independent["fields"] = [unit["fields"].pop()]
    doc["units"]["independent.compact"] = independent


CORRUPTIONS = {
    "unknown format": lambda doc: doc.update(format="unrecognized-mapping"),
    "unknown key": lambda doc: doc.update(extra=1),
    "boolean seed": lambda doc: doc.update(seed=True),
    "unsupported level": lambda doc: doc.update(level=5),
    "boolean level": lambda doc: doc.update(level=False),
    "randomized": lambda doc: doc.update(randomize=True),
    "level 0 big-endian parcels": lambda doc: doc.update(parcel_endian="big"),
    "language id": lambda doc: doc.update(language_id=doc["language_id"][:-1] + "x"),
    "register codes": _swap_register_codes,
    "codebook collision": _collide_codebook,
    "quadrant length code": _break_quadrant,
    "unit table": _swap_unit_table,
    "dispatch pattern": _flip_pattern,
    "overlapping positions": _overlap_positions,
    "split compact register domain": _split_compact_register_unit,
    "oversized unit width": lambda doc: doc["units"]["quadrant"].update(width=10**9),
    "boolean position": lambda doc: doc["formats"]["R"]["fields"]["quadrant"]["positions"].__setitem__(0, False),
    "input hash": lambda doc: doc["input"].update(sha256="A" * 64),
    "output size": lambda doc: doc["output"].update(size=doc["output"]["size"] + 2),
    "code ranges": _shrink_code_range,
    "instruction map": _shift_instruction,
    "boolean instruction offset": lambda doc: doc["image"]["instructions"][0].update(input_offset=True),
    "instruction length": lambda doc: doc["image"]["instructions"][0].update(input_length=4),
    "extra instruction": lambda doc: doc["image"]["instructions"].append(copy.deepcopy(doc["image"]["instructions"][-1])),
    "segment kind": lambda doc: doc["image"]["segments"][0].update(kind="code"),
    "segment gap": lambda doc: doc["image"]["segments"][1].update(output_start=6),
    "segment beyond image": lambda doc: doc["image"]["segments"][-1].update(size=1000),
    "missing image ranges": lambda doc: doc["image"].pop("input_code_ranges"),
    "padding": lambda doc: doc["image"].update(padding=[{"offset": 0}]),
    "base address": lambda doc: doc["image"].update(base_address=1 << 32),
}


@pytest.fixture(scope="module")
def published(mappings):
    """Serialized metadata of a small mixed program scrambled with the JSON seed."""
    code = bytes.fromhex("0100") + bytes.fromhex("13050500") + bytes.fromhex("3305b502") + bytes.fromhex("06c6")
    return _publish(mappings[JSON_SEED], code)[2]


@pytest.mark.parametrize("name", sorted(CORRUPTIONS))
def test_mapping_from_json_rejects_corruption(published, name):
    """Any inconsistent or unsupported metadata is rejected on load."""
    doc = json.loads(published)
    CORRUPTIONS[name](doc)
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(doc))


def test_mapping_from_json_rejects_duplicate_keys_and_non_finite_numbers(published):
    """Duplicate JSON keys and NaN/Infinity never pass as valid metadata."""
    assert mapping_from_json(published)
    seed = f'"seed": {JSON_SEED}'
    for text in (published.replace(seed, f"{seed}, {seed}", 1), published.replace(seed, '"seed": NaN', 1)):
        with pytest.raises(ValueError):
            mapping_from_json(text)


def _flip_parcel_order(doc, mapping):
    """Flip parcel_endian and re-hash the language ID so only the seed/level selection disagrees."""
    flipped = "little" if mapping.parcel_endian == "big" else "big"
    doc.update(parcel_endian=flipped, language_id=language_id(replace(mapping, parcel_endian=flipped)))


LEVEL1_CORRUPTIONS = {
    "flipped parcel order": (_flip_parcel_order, "parcel_endian"),
    "seed selecting the other order": (
        lambda doc, mapping: doc.update(seed=LITTLE_SEED if mapping.parcel_endian == "big" else BIG_SEED),
        "parcel_endian",
    ),
    "unknown parcel order": (lambda doc, mapping: doc.update(parcel_endian="middle"), "parcel_endian"),
    "non-string parcel order": (lambda doc, mapping: doc.update(parcel_endian=1), "parcel_endian"),
    "missing parcel order": (lambda doc, mapping: doc.pop("parcel_endian"), "parcel_endian"),
    "unsupported level": (lambda doc, mapping: doc.update(level=5), "level"),
    "boolean level": (lambda doc, mapping: doc.update(level=True), "level"),
    "string level": (lambda doc, mapping: doc.update(level="1"), "level"),
    "randomized": (lambda doc, mapping: doc.update(randomize=True), "randomize"),
}


@pytest.fixture(scope="module")
def published_level1(level1_mappings):
    """Serialized Level 1 metadata of a small mixed program for little and big parcel seeds."""
    code = bytes.fromhex("0100") + bytes.fromhex("13050500") + bytes.fromhex("3305b502") + bytes.fromhex("06c6")
    return {seed: _publish(mapping, code)[2] for seed, mapping in level1_mappings.items()}


@pytest.mark.parametrize("seed", [LITTLE_SEED, BIG_SEED])
@pytest.mark.parametrize("name", sorted(LEVEL1_CORRUPTIONS))
def test_level1_mapping_rejects_parcel_order_and_level_tampering(level1_mappings, published_level1, seed, name):
    """Level 1 metadata must carry the parcel order its seed selects and a supported level."""
    assert mapping_from_json(published_level1[seed]) == level1_mappings[seed]
    doc = json.loads(published_level1[seed])
    corrupt, _ = LEVEL1_CORRUPTIONS[name]
    corrupt(doc, level1_mappings[seed])
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(doc))


def test_big_parcel_metadata_relabelled_as_level0_is_rejected(published_level1):
    """Level 0 always uses little parcels, so big-parcel metadata cannot claim level 0."""
    doc = json.loads(published_level1[BIG_SEED])
    assert doc["parcel_endian"] == "big"
    doc["level"] = 0
    with pytest.raises(ValueError, match="parcel_endian"):
        mapping_from_json(json.dumps(doc))


def test_mapping_to_json_rejects_inconsistent_metadata(mappings, mixed_source_stream):
    """Metadata that does not describe the scrambled image is rejected before publication."""
    mapping = mappings[JSON_SEED]
    data = b"DATA" + mixed_source_stream.data
    result = transform_image(data, mapping, CodeMap(code_ranges=((4, len(data)),)))
    good = {
        "input_info": {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)},
        "output_info": {"sha256": hashlib.sha256(result.data).hexdigest(), "size": len(result.data)},
        "code_ranges": result.code_ranges,
        "input_code_ranges": result.input_code_ranges,
        "image": result.image,
    }
    assert mapping_from_json(mapping_to_json(mapping, **good)) == mapping
    bad_cases = (
        {"output_info": {"sha256": good["output_info"]["sha256"], "size": len(data) + 2}},
        {"code_ranges": [(4, 8)]},
        {"input_code_ranges": [(0, len(data))]},
        {"input_info": {"sha256": "0" * 64, "size": True}},
        {"image": {**result.image, "instructions": result.image["instructions"][1:]}},
    )
    for change in bad_cases:
        with pytest.raises(ValueError):
            mapping_to_json(mapping, **{**good, **change})


def test_cli_validates_arguments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    """CLI argument errors exit 2 before any output is produced."""
    bin_file = tmp_path / "input.bin"
    bin_file.write_bytes(b"\x13\x00\x00\x00" * 4)

    def run(*args: str, out: str, level: str | None = "0", ranges: tuple[str, ...] = ("--code-range", "0:16")):
        argv = [*args, "--out", str(tmp_path / out), *ranges]
        if level is not None:
            argv += ["--level", level]
        return main(argv)

    with pytest.raises(SystemExit) as excinfo:
        run(str(bin_file), "--seed", "42", out="no-range", ranges=())
    assert excinfo.value.code == 2
    assert "--code-range" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        run(str(bin_file), "--seed", "42", out="no-level", level=None)
    assert excinfo.value.code == 2
    assert "--level" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        run(str(bin_file), "--seed", "42", out="level-five", level="5")
    assert excinfo.value.code == 2

    missing_bin = tmp_path / "missing.bin"
    assert run(str(missing_bin), "--seed", "42", out="missing") == 2
    assert f"error: {missing_bin} not found" in capsys.readouterr().err

    assert run(str(bin_file), "--seed", "-1", out="negative") == 2
    assert "error: seed must be a non-negative integer" in capsys.readouterr().err

    assert run(str(bin_file), "--seed", "42", "--randomize", out="randomized") == 2
    assert "error: --randomize requires --level >= 1" in capsys.readouterr().err

    assert run(str(bin_file), "--seed", "42", "--randomize", out="randomized-level-one", level="1") == 2
    assert not (tmp_path / "randomized-level-one").exists()

    assert run(str(bin_file), "--seed", "42", "--randomize", out="randomized-level-two", level="2") == 2
    assert not (tmp_path / "randomized-level-two").exists()

    assert run(str(bin_file), "--seed", "42", "--randomize", out="randomized-level-three", level="3") == 2
    assert not (tmp_path / "randomized-level-three").exists()

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "sentinel.txt").write_text("exists")
    assert run(str(bin_file), "--seed", "42", out="nonempty") == 2
    assert f"error: {nonempty} is not empty" in capsys.readouterr().err

    monkeypatch.delenv("SLEIGH_COMPILER_PATH", raising=False)
    assert run(str(bin_file), "--seed", "42", out="no-compiler") == 2
    assert "error: SLEIGH_COMPILER_PATH is not set" in capsys.readouterr().err

    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")
    assert run(str(bin_file), "--seed", "42", out="odd-range", ranges=("--code-range", "1:8")) == 2
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "odd-range").exists()
