"""Behavior tests for Level 2 globally moved and Level 3 per-format moved field positions.

Covers:
- The per-length global source-bit map: a bijection pinning the length bits 0,1 that moves
  every whole source block (``GLOBAL_BLOCKS``) to a new start and keeps its internal bit order.
- Level 2 mappings over several seeds: the seed's Level 1 parcel order, units, codebooks and
  register codes, with every field position sent through the one global map of its
  instruction length. Fields occupying the same source bits share destination bits in every
  format of a length, register/selector/reserved fields stay contiguous and increasing,
  R/I/U/J ``rd`` move together and the 32-bit opcode leaves bits 2..6.
- Level 3 mappings over several seeds: pinned fields (dispatch discriminants, Q1/F3=4 funct2,
  CI_LUI/CI_ADDI16SP rd) unchanged from Level 2, nonnumeric fields contiguous and increasing,
  at least some fields differing from Level 2, and common register vectors diverging:
  format I (rd, rs1) differs from format R, and format S (rs1, rs2) differs from format R.
- Scrambled words: every constructor's Level 2 and Level 3 logical word is its Level 0/1 word
  with the bits moved by the global map or per-format map; the same operands in R/I/S round-trip,
  recovering their operands under their own format layouts while reading I or S via R placements
  fails due to divergent register vectors.
- Constructor dispatch cubes built from moved placements: disjoint per length, fixing the
  length code at bits 0,1 and every fixed selector at its moved bits.
- Level 2 and Level 3 metadata: JSON round trip with exact image restoration; rejection of
  documents whose positions differ from the seed's maps even with recomputed dispatch cubes
  and language ID, and of relabelled levels or parcel orders.

Environment / skip requirements:
- None: pure-Python tests with no external tool dependencies.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace

import pytest

from datagen.scrambler.image import CodeMap, restore_image, transform_image
from datagen.scrambler.isa import (
    FORMATS,
    INSTRUCTION_BY_ID,
    INSTRUCTIONS,
    decode_instruction,
    encode_instruction,
)
from datagen.scrambler.layout import (
    GLOBAL_BLOCKS,
    compile_patterns,
    constructor_patterns,
    decode_field,
    encode_field,
    fixed_constraints,
    format_bit_maps,
    gather_field,
    global_bit_map,
    pinned_fields,
    placement_bits,
    resolve_policy,
    scatter_field,
)
from datagen.scrambler.mapping import build_mapping, language_id, mapping_from_json, mapping_to_json
from datagen.scrambler.transform import decode_scrambled, encode_scrambled

SEEDS = tuple(range(8))
# Seeds whose levels >= 1 parcel draw selects little (0) and big (1) parcels.
JSON_SEEDS = (0, 1)
# c.nop; addi x10,x10,0 starting at 2 mod 4; mul x10,x10,x11; c.swsp x1,12(sp).
CODE = bytes.fromhex("0100" "13050500" "3305b502" "06c6")
# The same register operands in the 32-bit R, I, S, U and J formats.
SHARED_OPERANDS = (
    ("add", {"rd": 5, "rs1": 6, "rs2": 7}),
    ("addi", {"rd": 5, "rs1": 6, "imm": -273}),
    ("sw", {"rs1": 6, "rs2": 7, "imm": -273}),
    ("lui", {"rd": 5, "imm": 0xABCDE000}),
    ("jal", {"rd": 5, "imm": -2048}),
)


@pytest.fixture(scope="module")
def level1():
    """Level 1 mappings of the covered seeds."""
    return {seed: build_mapping(seed, level=1) for seed in SEEDS}


@pytest.fixture(scope="module")
def level2():
    """Level 2 mappings of the covered seeds."""
    return {seed: build_mapping(seed, level=2) for seed in SEEDS}

@pytest.fixture(scope="module")
def level3():
    """Level 3 mappings of the covered seeds."""
    return {seed: build_mapping(seed, level=3) for seed in SEEDS}


@pytest.fixture(scope="module")
def level4():
    """Level 4 mappings of the covered seeds."""
    return {seed: build_mapping(seed, level=4) for seed in SEEDS}

def _move_bits(word: int, bit_map: tuple[int, ...]) -> int:
    """Word holding bit ``p`` of ``word`` at bit ``bit_map[p]``."""
    return sum(1 << bit_map[bit] for bit in range(len(bit_map)) if word >> bit & 1)


def _logical_word(data: bytes, endian: str) -> int:
    """Logical instruction word whose parcel k (bits 16k..16k+15) is at byte 2k in ``endian``."""
    return sum(int.from_bytes(data[i:i + 2], endian) << (8 * i) for i in range(0, len(data), 2))


def _global_maps(seed: int) -> dict[int, tuple[int, ...]]:
    return {length: global_bit_map(seed, length) for length in GLOBAL_BLOCKS}


def _moved(formats, bit_maps):
    """Layouts with every position and fixed bit sent through the bit map of its length."""
    moved = {}
    for fid, layout in formats.items():
        bit_map = bit_maps[layout.length_bits]
        moved[fid] = replace(
            layout,
            fields={
                name: replace(fp, positions=tuple(bit_map[pos] for pos in fp.positions))
                for name, fp in layout.fields.items()
            },
            fixed_mask=_move_bits(layout.fixed_mask, bit_map),
            fixed_value=_move_bits(layout.fixed_value, bit_map),
        )
    return moved


@pytest.mark.parametrize("length", sorted(GLOBAL_BLOCKS))
def test_global_bit_map_moves_every_whole_block_after_the_length_bits(length):
    """The map is a bijection pinning bits 0,1; every source block lands contiguously, in its
    own bit order, at a start different from its source start."""
    blocks = GLOBAL_BLOCKS[length]
    assert sorted(bit for lo, hi in blocks for bit in range(lo, hi + 1)) == list(range(2, length))
    for seed in SEEDS:
        bit_map = global_bit_map(seed, length)
        assert bit_map == global_bit_map(seed, length)
        assert sorted(bit_map) == list(range(length))
        assert bit_map[:2] == (0, 1)
        for lo, hi in blocks:
            start = bit_map[lo]
            assert start != lo, f"seed {seed}: block [{lo}..{hi}] keeps its source start"
            assert bit_map[lo:hi + 1] == tuple(range(start, start + hi - lo + 1))


@pytest.mark.parametrize("seed", SEEDS)
def test_level2_moves_every_level1_position_through_one_global_map_per_length(level1, level2, seed):
    """Level 2 keeps the seed's Level 1 parcel order, units, codebooks and register codes and
    sends every field position of every format through the global map of its length."""
    first, second = level1[seed], level2[seed]
    assert second.level == 2
    assert second.parcel_endian == first.parcel_endian
    assert second.units == first.units
    assert second.register_codes == first.register_codes
    assert second.formats == _moved(first.formats, _global_maps(seed))
    assert second.formats != first.formats
    assert language_id(second) != language_id(first)
    assert build_mapping(seed, level=2, used_registers=(0, 1, 2, 31)) == second


@pytest.mark.parametrize("seed", SEEDS)
def test_level2_fields_keep_shared_contiguous_destinations(level2, seed):
    """Fields on the same source bits share destination bits in every format of a length;
    register, selector and reserved fields stay contiguous and increasing; R/I/U/J rd and the
    32-bit opcode move together, the opcode away from bits 2..6."""
    mapping = level2[seed]
    destinations: dict[tuple[int, frozenset[int]], set[frozenset[int]]] = {}
    for fid, src in FORMATS.items():
        for fs in src.fields:
            positions = mapping.formats[fid].fields[fs.name].positions
            key = (src.length_bits, frozenset(fs.positions))
            destinations.setdefault(key, set()).add(frozenset(positions))
            if fs.kind != "immediate":
                start = positions[0]
                assert positions == tuple(range(start, start + len(fs.positions))), f"{fid}.{fs.name}"
    shared = {key: found for key, found in destinations.items() if len(found) != 1}
    assert not shared, f"source bits with several destinations: {shared}"
    assert {layout.fields["quadrant"].positions for layout in mapping.formats.values()} == {(0, 1)}
    rd = {mapping.formats[fid].fields["rd"].positions for fid in ("R", "I", "U", "J")}
    assert len(rd) == 1 and tuple(range(7, 12)) not in rd, rd
    opcode = {
        layout.fields["opcode"].positions for layout in mapping.formats.values() if layout.length_bits == 32
    }
    assert len(opcode) == 1 and all(positions[0] != 2 for positions in opcode), opcode


@pytest.mark.parametrize("seed", SEEDS)
def test_level2_words_are_level1_words_with_moved_bits(level1, level2, source_corpus, seed):
    """Every constructor's Level 2 logical word is its Level 1 word with each bit sent through
    the global map of its length; it decodes to the same values and re-encodes to the source."""
    first, second = level1[seed], level2[seed]
    bit_maps = _global_maps(seed)
    for record in source_corpus:
        reference = encode_scrambled(record.spec_id, record.values, first)
        out = encode_scrambled(record.spec_id, record.values, second)
        assert len(out) == len(record.data)
        back = decode_scrambled(out, 0, len(out), second)
        assert (back.spec_id, back.values, back.length) == (record.spec_id, record.values, len(out))
        assert back.raw == _logical_word(out, second.parcel_endian)
        assert back.raw == _move_bits(_logical_word(reference, first.parcel_endian), bit_maps[8 * len(out)])
        assert encode_instruction(back.spec_id, back.values) == record.data


@pytest.mark.parametrize("seed", SEEDS)
def test_level2_same_operands_in_r_i_s_u_j_share_moved_placements(level2, source_encoder, seed):
    """R/I/S/U/J instructions with the same operands round-trip, and a consumer reading the R
    opcode, rd, rs1 and rs2 placements recovers them from every one of those words."""
    mapping = level2[seed]
    r_layout = mapping.formats["R"]
    r_fields = {fs.name: fs for fs in FORMATS["R"].fields}
    for spec_id, operands in SHARED_OPERANDS:
        data = source_encoder(spec_id, **operands)
        source = decode_instruction(data, 0, len(data))
        out = encode_scrambled(spec_id, source.values, mapping)
        back = decode_scrambled(out, 0, len(out), mapping)
        assert (back.spec_id, back.values) == (spec_id, source.values)
        assert encode_instruction(back.spec_id, back.values) == data
        expected = {"opcode": INSTRUCTION_BY_ID[spec_id].fixed_values["opcode"]}
        expected.update((name, value) for name, value in operands.items() if name != "imm")
        for name, value in expected.items():
            read = decode_field(r_fields[name], gather_field(r_layout.fields[name], back.raw))
            assert read == value, f"{spec_id}.{name}"
    assert len({mapping.formats[fid].fields["funct3"].positions for fid in ("R", "I", "S")}) == 1


@pytest.mark.parametrize("seed", SEEDS)
def test_level2_dispatch_cubes_read_moved_selectors_and_stay_disjoint(level2, seed):
    """Constructor cubes fix the length code at bits 0,1 and every fixed field at its moved
    placement; no two cubes of one instruction length overlap."""
    mapping = level2[seed]
    by_length: dict[int, list[tuple[str, int, int]]] = {}
    for spec in INSTRUCTIONS:
        layout = mapping.formats[spec.format_id]
        fields = {fs.name: fs for fs in FORMATS[spec.format_id].fields}
        fixed = fixed_constraints(spec)
        cubes = constructor_patterns(mapping, spec)
        assert cubes, spec.spec_id
        for mask, value in cubes:
            assert mask & 3 == 3
            assert (value & 3 == 3) == (layout.length_bits == 32)
            assert mask >> layout.length_bits == 0 and value & ~mask == 0
            for name, semantic in fixed.items():
                fp = layout.fields[name]
                bits = placement_bits(fp)
                assert mask & bits == bits, f"{spec.spec_id} does not read {name}"
                assert value & bits == scatter_field(fp, encode_field(fields[name], semantic))
            by_length.setdefault(layout.length_bits, []).append((spec.spec_id, mask, value))
    for entries in by_length.values():
        for i, (id_a, mask_a, value_a) in enumerate(entries):
            for id_b, mask_b, value_b in entries[i + 1:]:
                assert (value_a ^ value_b) & mask_a & mask_b, f"{id_a} overlaps {id_b}"


def _publish(mapping) -> tuple[bytes, object, str]:
    """Scramble ``CODE`` between two data gaps and serialize the mapping metadata."""
    data = b"DATA" + CODE + b"\xff\xff\x13\x00"
    result = transform_image(data, mapping, CodeMap(code_ranges=((4, 4 + len(CODE)),), base_address=0x1000))
    text = mapping_to_json(
        mapping,
        input_info={"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)},
        output_info={"sha256": hashlib.sha256(result.data).hexdigest(), "size": len(result.data)},
        code_ranges=result.code_ranges,
        input_code_ranges=result.input_code_ranges,
        image=result.image,
    )
    return data, result, text


@pytest.fixture(scope="module")
def published(level1, level2, level3, level4):
    """Serialized Level 1, 2, 3, and 4 metadata of ``CODE``, keyed by ``(level, seed)``."""
    return {
        (level, seed): _publish(mappings[seed])[2]
        for level, mappings in ((1, level1), (2, level2), (3, level3), (4, level4))
        for seed in JSON_SEEDS
    }

@pytest.mark.parametrize("seed", JSON_SEEDS)
def test_level2_mapping_json_round_trips_and_restores(level1, level2, seed):
    """Level 2 metadata reloads equal and restores exactly; data bytes stay unchanged and the
    ISA-only language ID differs from Level 1 of the same seed."""
    assert {level2[covered].parcel_endian for covered in JSON_SEEDS} == {"little", "big"}
    mapping = level2[seed]
    data, result, text = _publish(mapping)
    document = json.loads(text)
    assert (document["level"], document["parcel_endian"]) == (2, mapping.parcel_endian)
    loaded = mapping_from_json(text)
    assert loaded == mapping
    assert restore_image(result.data, loaded, document["image"]) == data
    code_end = 4 + len(CODE)
    assert result.data[:4] == data[:4] and result.data[code_end:] == data[code_end:]
    assert document["language_id"] == language_id(mapping) != language_id(level1[seed])


def _with_geometry(document, mapping, formats):
    """``document`` carrying the positions of ``formats``, with dispatch cubes and language ID
    recomputed so that only the positions can disagree with the seed and level."""
    patterns = compile_patterns(formats)
    dispatch = {
        **mapping.dispatch,
        "patterns": {spec_id: [list(cube) for cube in cubes] for spec_id, cubes in patterns.items()},
    }
    doc = copy.deepcopy(document)
    for fid, layout in formats.items():
        for name, fp in layout.fields.items():
            doc["formats"][fid]["fields"][name]["positions"] = list(fp.positions)
    doc["dispatch"] = dispatch
    doc["language_id"] = language_id(replace(mapping, formats=formats, dispatch=dispatch))
    return doc


def _exchange(formats, fid, a, b):
    """Formats with the positions of fields ``a`` and ``b`` of format ``fid`` exchanged."""
    layout = formats[fid]
    fa, fb = layout.fields[a], layout.fields[b]
    fields = {**layout.fields, a: replace(fa, positions=fb.positions), b: replace(fb, positions=fa.positions)}
    return {**formats, fid: replace(layout, fields=fields)}


def _swap_first_bits(formats, fid, name):
    """Formats with the first two positions of one field swapped."""
    layout = formats[fid]
    fp = layout.fields[name]
    positions = (fp.positions[1], fp.positions[0], *fp.positions[2:])
    return {**formats, fid: replace(layout, fields={**layout.fields, name: replace(fp, positions=positions)})}


def _other_seed_maps(seed):
    """Global maps of the nearest later seed whose maps differ from those of ``seed``."""
    own = _global_maps(seed)
    for other in range(seed + 1, seed + 64):
        maps = _global_maps(other)
        if maps != own:
            return maps
    raise AssertionError(f"no seed after {seed} selects other global maps")


TAMPERED_GEOMETRY = {
    "level 1 positions": lambda first, second: first.formats,
    "another seed's global map": lambda first, second: _moved(first.formats, _other_seed_maps(second.seed)),
    "R rd and rs1 exchanged": lambda first, second: _exchange(second.formats, "R", "rd", "rs1"),
    "R rd bits reordered": lambda first, second: _swap_first_bits(second.formats, "R", "rd"),
}


@pytest.mark.parametrize("seed", JSON_SEEDS)
@pytest.mark.parametrize("name", sorted(TAMPERED_GEOMETRY))
def test_level2_mapping_rejects_positions_other_than_the_seed_global_map(level1, level2, published, seed, name):
    """Loading recomputes the seed's global map: unambiguous geometry with matching dispatch
    cubes and language ID is still rejected when any position differs from it."""
    first, second = level1[seed], level2[seed]
    document = json.loads(published[2, seed])
    assert mapping_from_json(json.dumps(_with_geometry(document, second, second.formats))) == second
    formats = TAMPERED_GEOMETRY[name](first, second)
    assert formats != second.formats
    with pytest.raises(ValueError, match="placement"):
        mapping_from_json(json.dumps(_with_geometry(document, second, formats)))


@pytest.mark.parametrize("seed", JSON_SEEDS)
def test_level2_mapping_rejects_relabelled_level_and_parcel_order(level2, published, seed):
    """Levels 1, 2, 3, and 4 share the parcel order and every language-ID input except positions, so
    relabelling across them fails on the recomputed placement; level 5 stays unsupported and
    Level 2 parcels must follow the seed's draw."""
    for source_level, claimed in ((1, 2), (2, 1), (2, 3), (2, 4)):
        doc = json.loads(published[source_level, seed])
        doc["level"] = claimed
        with pytest.raises(ValueError):
            mapping_from_json(json.dumps(doc))
    doc = json.loads(published[2, seed])
    doc["level"] = 5
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(doc))
    mapping = level2[seed]
    flipped = "little" if mapping.parcel_endian == "big" else "big"
    doc = json.loads(published[2, seed])
    doc.update(parcel_endian=flipped, language_id=language_id(replace(mapping, parcel_endian=flipped)))
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(doc))

@pytest.mark.parametrize("seed", SEEDS)
def test_level3_positions_keep_level2_pins_and_contiguous_nonnumerics(level2, level3, seed):
    """Pinned fields stay at their Level 2 positions, nonnumeric fields stay contiguous and
    increasing, and at least some fields differ from Level 2."""
    second, third = level2[seed], level3[seed]
    assert third.level == 3
    assert third.parcel_endian == second.parcel_endian
    assert third.units == second.units
    assert third.register_codes == second.register_codes
    assert language_id(third) != language_id(second)
    assert build_mapping(seed, level=3, used_registers=(0, 1, 2, 31)) == third

    for fid, src in FORMATS.items():
        pins = pinned_fields(fid)
        layout2 = second.formats[fid]
        layout3 = third.formats[fid]
        for name in pins:
            assert layout3.fields[name].positions == layout2.fields[name].positions, f"{fid}.{name}"
        for fs in src.fields:
            if fs.kind != "immediate":
                positions = layout3.fields[fs.name].positions
                start = positions[0]
                assert positions == tuple(range(start, start + len(fs.positions))), f"{fid}.{fs.name}"

    assert third.formats != second.formats
    differing_fields = [
        f"{fid}.{fs.name}"
        for fid, src in FORMATS.items()
        for fs in src.fields
        if third.formats[fid].fields[fs.name].positions != second.formats[fid].fields[fs.name].positions
    ]
    assert differing_fields, f"seed {seed}: no field positions differed from Level 2"
    assert (
        third.formats["CI_LUI"].fields["rd"].positions
        == third.formats["CI_ADDI16SP"].fields["rd"].positions
        == second.formats["CI_LUI"].fields["rd"].positions
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_level3_common_register_vectors_differ_r_vs_i_and_r_vs_s(level2, level3, seed):
    """Format I's (rd, rs1) and format S's (rs1, rs2) register vectors differ from format R's,
    unlike Level 2 where all shared destination vectors."""
    second, third = level2[seed], level3[seed]
    r_layout = third.formats["R"]
    i_layout = third.formats["I"]
    s_layout = third.formats["S"]

    assert second.formats["I"].fields["rd"].positions == second.formats["R"].fields["rd"].positions
    assert (
        second.formats["I"].fields["rs1"].positions
        == second.formats["S"].fields["rs1"].positions
        == second.formats["R"].fields["rs1"].positions
    )
    assert second.formats["S"].fields["rs2"].positions == second.formats["R"].fields["rs2"].positions

    r_vec_i = (r_layout.fields["rd"].positions, r_layout.fields["rs1"].positions)
    i_vec = (i_layout.fields["rd"].positions, i_layout.fields["rs1"].positions)
    assert i_vec != r_vec_i, f"seed {seed}: I register vector {i_vec} equals R"

    r_vec_s = (r_layout.fields["rs1"].positions, r_layout.fields["rs2"].positions)
    s_vec = (s_layout.fields["rs1"].positions, s_layout.fields["rs2"].positions)
    assert s_vec != r_vec_s, f"seed {seed}: S register vector {s_vec} equals R"


@pytest.mark.parametrize("seed", SEEDS)
def test_level3_same_operands_in_r_i_s_round_trip_with_divergent_register_placements(
    level3, source_encoder, seed
):
    """R/I/S instructions with the same operands round-trip; their format layouts decode
    their own registers, but R placements do not recover I or S registers identically."""
    mapping = level3[seed]
    r_layout = mapping.formats["R"]
    i_layout = mapping.formats["I"]
    s_layout = mapping.formats["S"]
    r_fields = {fs.name: fs for fs in FORMATS["R"].fields}
    i_fields = {fs.name: fs for fs in FORMATS["I"].fields}
    s_fields = {fs.name: fs for fs in FORMATS["S"].fields}

    for spec_id, operands, layout, fields in (
        ("add", {"rd": 5, "rs1": 6, "rs2": 7}, r_layout, r_fields),
        ("addi", {"rd": 5, "rs1": 6, "imm": -273}, i_layout, i_fields),
        ("sw", {"rs1": 6, "rs2": 7, "imm": -273}, s_layout, s_fields),
    ):
        data = source_encoder(spec_id, **operands)
        source = decode_instruction(data, 0, len(data))
        out = encode_scrambled(spec_id, source.values, mapping)
        back = decode_scrambled(out, 0, len(out), mapping)
        assert (back.spec_id, back.values) == (spec_id, source.values)
        assert encode_instruction(back.spec_id, back.values) == data

        for name, value in operands.items():
            if name != "imm":
                read = decode_field(fields[name], gather_field(layout.fields[name], back.raw))
                assert read == value, f"{spec_id}.{name} under own format"

    addi_data = source_encoder("addi", rd=5, rs1=6, imm=-273)
    addi_out = encode_scrambled("addi", decode_instruction(addi_data, 0, len(addi_data)).values, mapping)
    addi_raw = decode_scrambled(addi_out, 0, len(addi_out), mapping).raw
    read_i_via_r = {
        name: decode_field(r_fields[name], gather_field(r_layout.fields[name], addi_raw))
        for name in ("rd", "rs1")
    }
    assert (read_i_via_r["rd"], read_i_via_r["rs1"]) != (5, 6), f"seed {seed}: I registers match R"

    sw_data = source_encoder("sw", rs1=6, rs2=7, imm=-273)
    sw_out = encode_scrambled("sw", decode_instruction(sw_data, 0, len(sw_data)).values, mapping)
    sw_raw = decode_scrambled(sw_out, 0, len(sw_out), mapping).raw
    read_s_via_r = {
        name: decode_field(r_fields[name], gather_field(r_layout.fields[name], sw_raw))
        for name in ("rs1", "rs2")
    }
    assert (read_s_via_r["rs1"], read_s_via_r["rs2"]) != (6, 7), f"seed {seed}: S registers match R"


@pytest.mark.parametrize("seed", SEEDS)
def test_level3_words_are_level0_words_with_per_format_moved_bits(level3, source_corpus, seed):
    """Every constructor's Level 3 logical word is its Level 0 word with each bit sent through
    the per-format map of its format; it decodes to the same values and re-encodes to the source."""
    policy = resolve_policy(3)
    bit_maps = format_bit_maps(policy, seed)
    third = level3[seed]
    level0 = build_mapping(seed, level=0)
    for record in source_corpus:
        fid = INSTRUCTION_BY_ID[record.spec_id].format_id
        reference = encode_scrambled(record.spec_id, record.values, level0)
        out = encode_scrambled(record.spec_id, record.values, third)
        assert len(out) == len(record.data)
        back = decode_scrambled(out, 0, len(out), third)
        assert (back.spec_id, back.values, back.length) == (record.spec_id, record.values, len(out))
        assert back.raw == _logical_word(out, third.parcel_endian)
        assert back.raw == _move_bits(_logical_word(reference, "little"), bit_maps[fid])
        assert encode_instruction(back.spec_id, back.values) == record.data


@pytest.mark.parametrize("seed", SEEDS)
def test_level3_dispatch_cubes_read_moved_selectors_and_stay_disjoint(level3, seed):
    """Constructor cubes fix the length code at bits 0,1 and every fixed selector at its moved
    placement; no two cubes of one instruction length overlap."""
    mapping = level3[seed]
    by_length: dict[int, list[tuple[str, int, int]]] = {}
    for spec in INSTRUCTIONS:
        layout = mapping.formats[spec.format_id]
        fields = {fs.name: fs for fs in FORMATS[spec.format_id].fields}
        fixed = fixed_constraints(spec)
        cubes = constructor_patterns(mapping, spec)
        assert cubes, spec.spec_id
        for mask, value in cubes:
            assert mask & 3 == 3
            assert (value & 3 == 3) == (layout.length_bits == 32)
            assert mask >> layout.length_bits == 0 and value & ~mask == 0
            for name, semantic in fixed.items():
                fp = layout.fields[name]
                bits = placement_bits(fp)
                assert mask & bits == bits, f"{spec.spec_id} does not read {name}"
                assert value & bits == scatter_field(fp, encode_field(fields[name], semantic))
            by_length.setdefault(layout.length_bits, []).append((spec.spec_id, mask, value))
    for entries in by_length.values():
        for i, (id_a, mask_a, value_a) in enumerate(entries):
            for id_b, mask_b, value_b in entries[i + 1:]:
                assert (value_a ^ value_b) & mask_a & mask_b, f"{id_a} overlaps {id_b}"


@pytest.mark.parametrize("seed", JSON_SEEDS)
def test_level3_mapping_json_round_trips_and_restores(level2, level3, published, seed):
    """Level 3 metadata reloads equal and restores exactly; data bytes stay unchanged and the
    ISA-only language ID differs from Level 2 of the same seed."""
    assert {level3[covered].parcel_endian for covered in JSON_SEEDS} == {"little", "big"}
    mapping = level3[seed]
    data, result, text = _publish(mapping)
    document = json.loads(text)
    assert (document["level"], document["parcel_endian"]) == (3, mapping.parcel_endian)
    loaded = mapping_from_json(text)
    assert loaded == mapping
    assert restore_image(result.data, loaded, document["image"]) == data
    code_end = 4 + len(CODE)
    assert result.data[:4] == data[:4] and result.data[code_end:] == data[code_end:]
    assert document["language_id"] == language_id(mapping) != language_id(level2[seed])


TAMPERED_LEVEL3_GEOMETRY = {
    "level 2 positions": lambda second, third: second.formats,
    "another seed's level 3 formats": lambda second, third: build_mapping(1 - third.seed, level=3).formats,
    "R rd and rs1 exchanged": lambda second, third: _exchange(third.formats, "R", "rd", "rs1"),
    "I rd and rs1 exchanged": lambda second, third: _exchange(third.formats, "I", "rd", "rs1"),
    "R rd bits reordered": lambda second, third: _swap_first_bits(third.formats, "R", "rd"),
}


@pytest.mark.parametrize("seed", JSON_SEEDS)
@pytest.mark.parametrize("name", sorted(TAMPERED_LEVEL3_GEOMETRY))
def test_level3_mapping_rejects_positions_other_than_seed_format_maps(
    level2, level3, published, seed, name
):
    """Loading recomputes the seed's per-format maps: unambiguous geometry with matching dispatch
    cubes and language ID is still rejected when any position differs from it."""
    second, third = level2[seed], level3[seed]
    document = json.loads(published[3, seed])
    assert mapping_from_json(json.dumps(_with_geometry(document, third, third.formats))) == third
    formats = TAMPERED_LEVEL3_GEOMETRY[name](second, third)
    assert formats != third.formats
    with pytest.raises(ValueError, match="placement"):
        mapping_from_json(json.dumps(_with_geometry(document, third, formats)))


@pytest.mark.parametrize("seed", JSON_SEEDS)
def test_level3_mapping_rejects_relabelled_level_and_parcel_order(level3, published, seed):
    """Level 3 metadata cannot be relabelled as other levels, level 5 is rejected, and
    parcel order must follow the seed's draw."""
    for claimed in (1, 2, 4):
        doc = json.loads(published[3, seed])
        doc["level"] = claimed
        with pytest.raises(ValueError):
            mapping_from_json(json.dumps(doc))
    doc = json.loads(published[3, seed])
    doc["level"] = 5
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(doc))
    mapping = level3[seed]
    flipped = "little" if mapping.parcel_endian == "big" else "big"
    doc = json.loads(published[3, seed])
    doc.update(parcel_endian=flipped, language_id=language_id(replace(mapping, parcel_endian=flipped)))
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(doc))


@pytest.mark.parametrize("seed", SEEDS)
def test_level4_positions_are_scattered_and_noncontiguous(level3, level4, seed):
    """Level 4 scatters multi-bit selector/register fields genuinely noncontiguously,
    pins length bits at 0,1, keeps dispatch fields shared across groups, and scatters
    numeric immediates across parcels."""
    third, fourth = level3[seed], level4[seed]
    assert fourth.level == 4
    assert fourth.parcel_endian == third.parcel_endian
    assert fourth.units == third.units
    assert fourth.register_codes == third.register_codes
    assert language_id(fourth) != language_id(third)
    assert build_mapping(seed, level=4, used_registers=(0, 1, 2, 31)) == fourth

    for fid, src in FORMATS.items():
        layout4 = fourth.formats[fid]
        if "quadrant" in layout4.fields:
            assert layout4.fields["quadrant"].positions == (0, 1), f"{fid}.quadrant"
        for fs in src.fields:
            if fs.name != "quadrant" and fs.kind != "immediate" and len(fs.positions) > 1:
                positions = layout4.fields[fs.name].positions
                sorted_pos = tuple(sorted(positions))
                assert sorted_pos != tuple(range(min(sorted_pos), min(sorted_pos) + len(sorted_pos))), (
                    f"seed {seed} {fid}.{fs.name}: positions {positions} sorted {sorted_pos} are contiguous"
                )

    for length in (16, 32):
        for name in ("opcode", "funct3", "funct2"):
            positions_set = {
                fourth.formats[fid].fields[name].positions
                for fid, src in FORMATS.items()
                if src.length_bits == length and name in fourth.formats[fid].fields and name in pinned_fields(fid)
            }
            if positions_set:
                assert len(positions_set) == 1, f"pinned {name} of length {length} differs: {positions_set}"
    assert (
        fourth.formats["CI_LUI"].fields["rd"].positions
        == fourth.formats["CI_ADDI16SP"].fields["rd"].positions
    )

    imm_positions = fourth.formats["I"].fields["imm"].positions
    assert any(p < 16 for p in imm_positions) and any(p >= 16 for p in imm_positions), (
        f"seed {seed} I.imm positions {imm_positions} do not cross parcel boundary"
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_level4_words_are_level0_words_with_scattered_bits(level4, source_corpus, seed):
    """Every constructor's Level 4 logical word is its Level 0 word with each bit sent through
    the format's bit map, in the mapping's parcel byte order."""
    mapping = level4[seed]
    bit_maps = format_bit_maps(resolve_policy(4), seed)
    baseline = build_mapping(seed, level=0)
    for record in source_corpus:
        out = encode_scrambled(record.spec_id, record.values, mapping)
        fmt = FORMATS[INSTRUCTION_BY_ID[record.spec_id].format_id]
        level0_word = _logical_word(
            encode_scrambled(record.spec_id, record.values, baseline),
            "little",
        )
        assert _logical_word(out, mapping.parcel_endian) == _move_bits(level0_word, bit_maps[fmt.name])
        back = decode_scrambled(out, 0, len(out), mapping)
        assert (back.spec_id, back.values) == (record.spec_id, record.values)
        assert encode_instruction(back.spec_id, back.values) == record.data


@pytest.mark.parametrize("seed", SEEDS)
def test_level4_dispatch_cubes_read_scattered_selectors_and_stay_disjoint(level4, seed):
    """Constructor cubes fix the length code at bits 0,1 and every fixed selector at its scattered
    bits; cubes of constructors of the same instruction length are pairwise disjoint."""
    mapping = level4[seed]
    patterns = compile_patterns(mapping.formats)
    by_length: dict[int, list[tuple[str, int, int]]] = {}
    for spec in INSTRUCTIONS:
        layout = mapping.formats[spec.format_id]
        fields = {fs.name: fs for fs in FORMATS[spec.format_id].fields}
        fixed = fixed_constraints(spec)
        cubes = patterns[spec.spec_id]
        assert cubes, f"{spec.spec_id} has no cubes"
        for mask, value in cubes:
            assert mask & 3 == 3
            assert (value & 3 == 3) == (layout.length_bits == 32)
            assert mask >> layout.length_bits == 0 and value & ~mask == 0
            for name, semantic in fixed.items():
                fp = layout.fields[name]
                bits = placement_bits(fp)
                assert mask & bits == bits, f"{spec.spec_id} does not read {name}"
                assert value & bits == scatter_field(fp, encode_field(fields[name], semantic))
            by_length.setdefault(layout.length_bits, []).append((spec.spec_id, mask, value))
    for entries in by_length.values():
        for i, (id_a, mask_a, value_a) in enumerate(entries):
            for id_b, mask_b, value_b in entries[i + 1:]:
                assert (value_a ^ value_b) & mask_a & mask_b, f"{id_a} overlaps {id_b}"


@pytest.mark.parametrize("seed", JSON_SEEDS)
def test_level4_mapping_json_round_trips_and_restores(level3, level4, published, seed):
    """Level 4 metadata reloads equal and restores exactly; data bytes stay unchanged and the
    ISA-only language ID differs from Level 3 of the same seed."""
    assert {level4[covered].parcel_endian for covered in JSON_SEEDS} == {"little", "big"}
    mapping = level4[seed]
    data, result, text = _publish(mapping)
    document = json.loads(text)
    assert (document["level"], document["parcel_endian"]) == (4, mapping.parcel_endian)
    loaded = mapping_from_json(text)
    assert loaded == mapping
    assert restore_image(result.data, loaded, document["image"]) == data
    code_end = 4 + len(CODE)
    assert result.data[:4] == data[:4] and result.data[code_end:] == data[code_end:]
    assert document["language_id"] == language_id(mapping) != language_id(level3[seed])


TAMPERED_LEVEL4_GEOMETRY = {
    "level 3 positions": lambda third, fourth: third.formats,
    "another seed's level 4 formats": lambda third, fourth: build_mapping(1 - fourth.seed, level=4).formats,
    "R rd and rs1 exchanged": lambda third, fourth: _exchange(fourth.formats, "R", "rd", "rs1"),
    "I rd and rs1 exchanged": lambda third, fourth: _exchange(fourth.formats, "I", "rd", "rs1"),
    "R rd bits reordered": lambda third, fourth: _swap_first_bits(fourth.formats, "R", "rd"),
}


@pytest.mark.parametrize("seed", JSON_SEEDS)
@pytest.mark.parametrize("name", sorted(TAMPERED_LEVEL4_GEOMETRY))
def test_level4_mapping_rejects_positions_other_than_seed_format_maps(
    level3, level4, published, seed, name
):
    """Loading recomputes the seed's scattered format maps: unambiguous geometry with matching dispatch
    cubes and language ID is still rejected when any position differs from it."""
    third, fourth = level3[seed], level4[seed]
    document = json.loads(published[4, seed])
    assert mapping_from_json(json.dumps(_with_geometry(document, fourth, fourth.formats))) == fourth
    formats = TAMPERED_LEVEL4_GEOMETRY[name](third, fourth)
    assert formats != fourth.formats
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(_with_geometry(document, fourth, formats)))


@pytest.mark.parametrize("seed", JSON_SEEDS)
def test_level4_mapping_rejects_relabelled_level_and_parcel_order(level4, published, seed):
    """Level 4 metadata cannot be relabelled as lower levels, level 5 is rejected, and
    parcel order must follow the seed's draw."""
    for claimed in (1, 2, 3):
        doc = json.loads(published[4, seed])
        doc["level"] = claimed
        with pytest.raises(ValueError):
            mapping_from_json(json.dumps(doc))
    doc = json.loads(published[4, seed])
    doc["level"] = 5
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(doc))
    mapping = level4[seed]
    flipped = "little" if mapping.parcel_endian == "big" else "big"
    doc = json.loads(published[4, seed])
    doc.update(parcel_endian=flipped, language_id=language_id(replace(mapping, parcel_endian=flipped)))
    with pytest.raises(ValueError):
        mapping_from_json(json.dumps(doc))
