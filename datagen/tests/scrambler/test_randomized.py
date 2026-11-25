"""Behavioral boundaries of the tagged, corpus-specific randomized ISA."""
from __future__ import annotations

import hashlib
import json

import pytest

from datagen.scrambler.image import CodeMap, transform_image, restore_image
from datagen.scrambler.isa import FORMATS, INSTRUCTION_BY_ID, INSTRUCTIONS, encode_instruction
from datagen.scrambler.mapping import build_mapping, mapping_from_json, mapping_to_json
from datagen.scrambler.randomized import format_id_for_spec
from datagen.scrambler.transform import decode_scrambled, encode_scrambled, padding_bytes, PADDING_SPEC


@pytest.fixture(scope="module")
def architectures():
    return {(level, seed): build_mapping(seed, level=level, randomize=True, used_registers=tuple(range(32)))
            for level in (1, 2, 3, 4) for seed in (0, 1, 18, 94)}


def _word(data, mapping):
    return sum(int.from_bytes(data[p:p + 2], mapping.parcel_endian) << (8 * p)
               for p in range(0, len(data), 2))


def _bytes(word, size, mapping):
    return b"".join(((word >> (8 * p)) & 0xffff).to_bytes(2, mapping.parcel_endian)
                    for p in range(0, size, 2))


@pytest.mark.parametrize("seed,count,endian", ((94, 8, "big"), (0, 15, "little"), (18, 64, "little")))
def test_selected_register_counts_are_real_bijections(seed, count, endian):
    used = (0, 8, 9, 10, 11, 12, 13, 14)
    mapping = build_mapping(seed, level=1, randomize=True, used_registers=used)
    assert len(mapping.registers) == count and set(used) <= set(mapping.registers)
    assert tuple(sorted(mapping.registers)) == mapping.registers
    assert set(mapping.register_codes) == set(mapping.registers)
    assert set(mapping.register_codes.values()) == set(range(count))
    assert mapping.parcel_endian == endian
    assert build_mapping(seed, level=1, randomize=True, used_registers=tuple(reversed(used)) + used) == mapping


def test_every_source_constructor_survives_tagged_codec(architectures, source_corpus):
    lengths = {level: set() for level in (1, 2, 3, 4)}
    for (level, seed), mapping in architectures.items():
        for record in source_corpus:
            output = encode_scrambled(record.spec_id, record.values, mapping)
            back = decode_scrambled(output, 0, len(output), mapping)
            assert (back.spec_id, back.values) == (record.spec_id, record.values), (level, seed, record.spec_id)
            assert encode_instruction(back.spec_id, back.values) == record.data
            assert dict(mapping.dispatch["length"]["codes"])[_word(output[:2], mapping) & 3] == 8 * len(output)
            lengths[level].add(len(output))
    assert lengths == {level: {2, 4, 6, 8} for level in lengths}


def test_shared_non_numeric_positions_and_per_format_moves(architectures):
    for seed in (0, 1, 18, 94):
        shared = architectures[2, seed]
        groups = {}
        for fid, source in FORMATS.items():
            layout = shared.formats[fid]
            for fs in source.fields:
                if fs.name not in layout.fields or fs.kind == "immediate":
                    continue
                positions = layout.fields[fs.name].positions
                assert positions == tuple(range(positions[0], positions[0] + len(positions)))
                previous = groups.setdefault((layout.length_bits, fs.name), positions)
                width = min(len(previous), len(positions))
                assert positions[:width] == previous[:width]
        assert any(architectures[3, seed].formats[fid].fields != layout.fields
                   for fid, layout in shared.formats.items())
        assert any(architectures[4, seed].formats[fid].fields != layout.fields
                   for fid, layout in shared.formats.items())


def test_widened_pcrel_is_not_truncated_to_source_range(architectures):
    for mapping in architectures.values():
        values = {"rs1": 8, "rs2": 9, "imm": 8192}
        output = encode_scrambled("beq", values, mapping)
        back = decode_scrambled(output, 0, len(output), mapping)
        assert back.values["imm"] == 8192
        with pytest.raises(ValueError):
            encode_instruction(back.spec_id, back.values)


def test_noncanonical_numeric_extension_is_invalid(architectures):
    cases = (("addi", {"rd": 8, "rs1": 9, "imm": -17}, "imm"),
             ("c.addi", {"rd": 8, "imm": -1}, "imm"),
             ("lui", {"rd": 8, "imm": 0x12345000}, "imm"),
             ("slli", {"rd": 8, "rs1": 9, "shamt": 3}, "shamt"))
    exercised = set()
    for mapping in architectures.values():
        for spec_id, values, name in cases:
            fid = INSTRUCTION_BY_ID[spec_id].format_id
            source = next(fs for fs in FORMATS[fid].fields if fs.name == name)
            fp = mapping.formats[fid].fields[name]
            width = len(source.positions)
            if fp.width == width:
                continue
            output = encode_scrambled(spec_id, values, mapping)
            corrupt = _word(output, mapping) ^ (1 << fp.positions[width])
            with pytest.raises(ValueError):
                decode_scrambled(_bytes(corrupt, len(output), mapping), 0, len(output), mapping)
            exercised.add(spec_id)
    assert exercised == {spec_id for spec_id, _, _ in cases}


def test_unused_selector_codes_and_padding_payload_are_invalid(architectures):
    for mapping in architectures.values():
        output = encode_scrambled("add", {"rd": 8, "rs1": 9, "rs2": 10}, mapping)
        fp = mapping.formats["R"].fields["opcode"]
        unused = next(code for code in range(1 << fp.width) if code not in fp.codebook)
        word = _word(output, mapping)
        for index, position in enumerate(fp.positions):
            word = (word & ~(1 << position)) | ((((unused ^ fp.mask) >> index) & 1) << position)
        with pytest.raises(ValueError):
            decode_scrambled(_bytes(word, len(output), mapping), 0, len(output), mapping)
        padding = padding_bytes(mapping)
        assert decode_scrambled(padding, 0, 2, mapping).spec_id == PADDING_SPEC
        with pytest.raises(ValueError):
            decode_scrambled(_bytes(_word(padding, mapping) ^ 0x80, 2, mapping), 0, 2, mapping)
        for end in range(len(output)):
            with pytest.raises(ValueError):
                decode_scrambled(output, 0, end, mapping)


@pytest.fixture(scope="module")
def document():
    data = encode_instruction("addi", {"rd": 8, "rs1": 9, "imm": -17})
    mapping = build_mapping(0, level=2, randomize=True, used_registers=(0, 8, 9))
    sidecar = CodeMap(((0, len(data)),), base_address=0x12000,
        sections=({"start": 0, "end": len(data), "alignment": 2, "kind": "code"},),
        extras={"relocation_format": "ad-relocations/2", "relocations_complete": True,
                "alignment_sites": [], "alignments_complete": True,
                "image_sha256": hashlib.sha256(data).hexdigest()})
    result = transform_image(data, mapping, sidecar)
    assert restore_image(result.data, mapping, result.image) == data
    info = lambda value: {"size": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    text = mapping_to_json(mapping, input_info=info(data), output_info=info(result.data),
                           code_ranges=result.code_ranges, input_code_ranges=result.input_code_ranges,
                           image=result.image)
    assert mapping_from_json(text) == mapping
    return text


@pytest.mark.parametrize("corruption", ("used", "boolean-used", "codes", "position", "width", "tag", "endian"))
def test_randomized_metadata_cannot_change_isa_without_seed_profile(document, corruption):
    value = json.loads(document)
    if corruption == "used":
        value["used_registers"].append(31)
    elif corruption == "boolean-used":
        value["used_registers"][0] = False
    elif corruption == "codes":
        value["registers"]["codes"][0][1] = value["registers"]["codes"][1][1]
    elif corruption == "position":
        positions = value["formats"]["I"]["fields"]["rd"]["positions"]
        positions[0], positions[1] = positions[1], positions[0]
    elif corruption == "width":
        value["formats"]["I"]["fields"]["rd"]["width"] = True
    elif corruption == "tag":
        value["formats"]["I"]["fixed_value"] ^= 4
    else:
        value["parcel_endian"] = "big"
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(value))


@pytest.mark.parametrize("seed", range(8))
def test_randomized_level4_scatter_and_invariants(seed, source_corpus):
    """Level 4 randomized mappings across seeds 0..7 have length/format tags at 0..6,
    noncontiguous multi-bit selector/register fields, cross-parcel immediates,
    and disjoint pattern cubes."""
    mapping = build_mapping(seed, level=4, randomize=True, used_registers=tuple(range(32)))
    # Tags bits 0..6 fixed
    assert mapping.dispatch["length"]["positions"] == [0, 1]
    assert mapping.dispatch["formats"]["positions"] == [2, 3, 4, 5, 6]
    for fid, layout in mapping.formats.items():
        assert layout.fixed_mask & 0x7F == 0x7F

    # Every selector/register field width > 1 has sorted positions noncontiguous
    for fid, layout in mapping.formats.items():
        for name, fp in layout.fields.items():
            fs = next((f for f in FORMATS[fid].fields if f.name == name), None)
            if fs is not None and fs.kind in ("selector", "register") and fp.width > 1:
                sorted_pos = tuple(sorted(fp.positions))
                assert sorted_pos != tuple(range(min(sorted_pos), min(sorted_pos) + len(sorted_pos))), (
                    f"seed {seed} fid {fid} field {name}: sorted positions {sorted_pos} are contiguous"
                )

    # Numeric cross parcel representative in 32-bit format I
    imm_fp = mapping.formats["I"].fields["imm"]
    assert any(p < 16 for p in imm_fp.positions) and any(p >= 16 for p in imm_fp.positions), (
        f"seed {seed} I.imm does not cross parcel boundary: {imm_fp.positions}"
    )

    # Disjoint pattern cubes per length
    by_length: dict[int, list[tuple[str, int, int]]] = {}
    for spec in INSTRUCTIONS:
        cubes = mapping.derived["patterns"].get(spec.spec_id)
        if not cubes:
            continue
        layout = mapping.formats[format_id_for_spec(spec.spec_id)]
        for mask, value in cubes:
            by_length.setdefault(layout.length_bits, []).append((spec.spec_id, mask, value))
    for entries in by_length.values():
        for i, (id_a, mask_a, value_a) in enumerate(entries):
            for id_b, mask_b, value_b in entries[i + 1:]:
                assert (value_a ^ value_b) & mask_a & mask_b, f"{id_a} overlaps {id_b}"

    # Source corpus roundtrip
    for record in source_corpus:
        output = encode_scrambled(record.spec_id, record.values, mapping)
        back = decode_scrambled(output, 0, len(output), mapping)
        assert (back.spec_id, back.values) == (record.spec_id, record.values)
        assert encode_instruction(back.spec_id, back.values) == record.data


@pytest.mark.parametrize("seed", [94])
def test_randomized_level4_constrained_n8(seed):
    """Constrained N=8 profile at Level 4 preserves noncontiguous placement."""
    used = tuple(range(8))
    mapping = build_mapping(seed, level=4, randomize=True, used_registers=used)
    assert len(mapping.register_codes) == 8
    for fid, layout in mapping.formats.items():
        for name, fp in layout.fields.items():
            fs = next((f for f in FORMATS[fid].fields if f.name == name), None)
            if fs is not None and fs.kind in ("selector", "register") and fp.width > 1:
                sorted_pos = tuple(sorted(fp.positions))
                assert sorted_pos != tuple(range(min(sorted_pos), min(sorted_pos) + len(sorted_pos)))


def test_randomized_level4_metadata_rejects_tampered_positions():
    """Tampered field positions in Level 4 metadata are rejected on placement validation."""
    data = encode_instruction("addi", {"rd": 8, "rs1": 9, "imm": -17})
    mapping = build_mapping(0, level=4, randomize=True, used_registers=(0, 8, 9))
    sidecar = CodeMap(((0, len(data)),), base_address=0x12000,
        sections=({"start": 0, "end": len(data), "alignment": 2, "kind": "code"},),
        extras={"relocation_format": "ad-relocations/2", "relocations_complete": True,
                "alignment_sites": [], "alignments_complete": True,
                "image_sha256": hashlib.sha256(data).hexdigest()})
    result = transform_image(data, mapping, sidecar)
    info = lambda value: {"size": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    text = mapping_to_json(mapping, input_info=info(data), output_info=info(result.data),
                           code_ranges=result.code_ranges, input_code_ranges=result.input_code_ranges,
                           image=result.image)
    assert mapping_from_json(text) == mapping
    doc = json.loads(text)
    positions = doc["formats"]["I"]["fields"]["rd"]["positions"]
    positions[0], positions[1] = positions[1], positions[0]
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(doc))
