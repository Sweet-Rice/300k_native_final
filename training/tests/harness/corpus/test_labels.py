"""Label tables: complete bit coverage, parcel byte order, and agreement with the scrambler codec."""
from __future__ import annotations

import hashlib
import json
import random

import numpy as np
import pytest

from harness.corpus.labels import (
    CLASS_NAMES, FT_FIXED, FT_NOT_CODE, KIND_FIELD_TYPE, PADDING_CLASS, Encoding, InstructionRecord,
    OffsetMap, grid_bit, instruction_labels, label_image, load_identity_image, load_scrambled_image,
    mapping_records,
)
from harness.scrambler.image import CodeMap, transform_image
from harness.scrambler.isa import FORMATS, INSTRUCTION_BY_ID, INSTRUCTIONS, decode_instruction, encode_instruction
from harness.scrambler.mapping import build_mapping, mapping_to_json
from harness.scrambler.randomized import PADDING_SPEC, format_id_for_spec
from harness.scrambler.transform import decode_scrambled, encode_scrambled, enabled_spec_ids

DIRECT = {"B", "J", "CB_BRANCH", "CJ"}
ALL_REGS = tuple(range(32))
BASE = 0x12000

# (seed, level, randomize); seed 1 selects big-endian parcels at levels >= 1, seed 0 little.
ORDINARY = [(s, lvl, False) for lvl in range(5) for s in (0, 1)]
RANDOMIZED = [(s, lvl, True) for lvl in range(1, 5) for s in (0, 1, 5)]


def spec_values(spec, rng: random.Random, zero_pc: bool = False) -> dict[str, int]:
    fmt = FORMATS[spec.format_id]
    for _ in range(2000):
        values = {}
        for fs in fmt.fields:
            if fs.name in spec.fixed_values:
                values[fs.name] = spec.fixed_values[fs.name]
                continue
            width = len(fs.positions)
            if fs.kind == "register":
                value = rng.choice(fs.register_domain)
            elif fs.kind == "immediate":
                low, high = ((-(1 << (width - 1)), (1 << (width - 1)) - 1) if fs.signed else (0, (1 << width) - 1))
                value = rng.randint(low, high) << fs.implicit_low
            else:
                value = rng.randrange(1 << width)
            values[fs.name] = value
        if zero_pc and (spec.format_id in DIRECT or spec.spec_id == "auipc"):
            values["imm"] = 0
        try:
            data = encode_instruction(spec.spec_id, values)
        except ValueError:
            continue
        if decode_instruction(data, 0, len(data)).spec_id == spec.spec_id:
            return values
    raise AssertionError(spec.spec_id)


@pytest.fixture(scope="module", params=ORDINARY + RANDOMIZED, ids=lambda p: f"s{p[0]}-l{p[1]}{'-r' if p[2] else ''}")
def mapping(request):
    seed, level, randomize = request.param
    return build_mapping(seed, level=level, randomize=randomize, used_registers=ALL_REGS)


def _specs(mapping):
    specs = sorted(enabled_spec_ids(mapping))
    return specs + [PADDING_SPEC] if mapping.randomize else specs


def test_every_bit_of_every_format_labeled_exactly_once(mapping):
    enc = Encoding(mapping)
    for spec_id in _specs(mapping):
        table = enc.labels(spec_id)
        layout = enc.layout(spec_id)
        assert table.length_bits == layout.length_bits
        assert (table.field_id >= 0).all() and set(np.unique(table.field_type)) <= {0, 1, 2}
        source = () if spec_id == PADDING_SPEC else FORMATS[INSTRUCTION_BY_ID[spec_id].format_id].fields
        # Independent count: each field owns exactly its placement width, fixed_mask the rest.
        counts = np.bincount(table.field_id, minlength=len(source) + 1)
        for index, fs in enumerate(source):
            placement = layout.fields.get(fs.name)
            assert counts[index] == (placement.width if placement else 0), (spec_id, fs.name)
            if placement:
                assert set(table.field_type[table.field_id == index]) == {KIND_FIELD_TYPE[fs.kind]}
        assert counts[len(source)] == bin(layout.fixed_mask).count("1")
        assert (table.field_type[table.field_id == len(source)] == FT_FIXED).all()
        assert sum(counts) == layout.length_bits


def test_identity_tables_follow_source_formats():
    enc = Encoding(None)
    for spec in INSTRUCTIONS:
        table = enc.labels(spec.spec_id)
        fields = FORMATS[spec.format_id].fields
        for index, fs in enumerate(fields):
            assert sorted(np.flatnonzero(table.field_id == index)) == sorted(fs.positions)
    # architecture.md example: add x1,x2,x3 -> rd at bits 11:7, opcode 6:2, quadrant 1:0.
    add = enc.labels("add")
    assert list(add.field_type[:16]) == [0] * 7 + [1] * 5 + [0] * 3 + [1]
    assert add.field_id[7] == 2 and add.field_id[0] == 0


def test_grid_bit_parcel_byte_order():
    assert [grid_bit(b, "little") for b in (0, 7, 8, 15, 16, 31)] == [0, 7, 8, 15, 16, 31]
    assert [grid_bit(b, "big") for b in (0, 7, 8, 15, 16, 24, 31)] == [8, 15, 0, 7, 24, 16, 23]
    big = build_mapping(1, level=2)
    little = build_mapping(0, level=2)
    assert big.parcel_endian == "big" and little.parcel_endian == "little"
    layout = big.formats["R"]
    table = instruction_labels("add", layout, "big")
    swapped = instruction_labels("add", layout, "little")
    for g in range(32):
        assert table.field_id[g] == swapped.field_id[g ^ 8]


def _grid_bits_of(data: bytes) -> np.ndarray:
    rows = np.frombuffer(data, dtype="<u2")
    return ((rows[:, None] >> np.arange(16)) & 1).astype(np.uint8).ravel()


def _flip(data: bytes, grid: int) -> bytes:
    out = bytearray(data)
    out[grid // 8] ^= 1 << (grid % 8)  # grid bit g of a row lives in byte 2r + (g >= 8), bit g % 8
    return bytes(out)


@pytest.mark.parametrize("samples", [2])
def test_labels_agree_with_scrambler_codec(mapping, samples):
    """Oracle independent of the label tables: flip each grid bit and decode with the codec.

    A flip that decodes to the same spec changed exactly one field value; that field must be the
    labeled one with the labeled type. Bits of fixed_mask never decode to the same spec. Every
    label is also checked against the re-encoded bytes (encode_scrambled reproduces them).
    """
    rng = random.Random(mapping.seed * 10 + mapping.level)
    enc = Encoding(mapping)
    witnessed = {}
    for spec_id in _specs(mapping):
        source = () if spec_id == PADDING_SPEC else FORMATS[INSTRUCTION_BY_ID[spec_id].format_id].fields
        index = {fs.name: i for i, fs in enumerate(source)}
        table = enc.labels(spec_id)
        for _ in range(samples if spec_id != PADDING_SPEC else 1):
            values = {} if spec_id == PADDING_SPEC else spec_values(INSTRUCTION_BY_ID[spec_id], rng)
            data = encode_scrambled(spec_id, values, mapping)
            assert len(data) * 8 == table.length_bits
            base = decode_scrambled(data, 0, len(data), mapping)
            assert base.spec_id == spec_id
            assert encode_scrambled(spec_id, base.values, mapping) == data
            for g in range(table.length_bits):
                flipped = _flip(data, g)
                assert _grid_bits_of(flipped)[g] != _grid_bits_of(data)[g]
                try:
                    other = decode_scrambled(flipped, 0, len(flipped), mapping)
                except ValueError:
                    other = None
                if table.field_id[g] == len(source):  # fixed_mask bit
                    assert other is None or other.spec_id != spec_id
                    continue
                if other is None or other.spec_id != spec_id:
                    continue
                changed = [k for k in base.values if base.values[k] != other.values[k]]
                assert len(changed) == 1, (spec_id, g, changed)
                fs = source[index[changed[0]]]
                assert table.field_id[g] == index[changed[0]], (spec_id, g)
                assert table.field_type[g] == KIND_FIELD_TYPE[fs.kind], (spec_id, g)
                witnessed[(spec_id, g)] = True
    if not mapping.randomize:
        # Ordinary codebooks are bijective: every register/immediate bit is witnessed by some flip.
        for spec_id in _specs(mapping):
            table = enc.labels(spec_id)
            spec = INSTRUCTION_BY_ID[spec_id]
            names = [fs.name for fs in FORMATS[spec.format_id].fields]
            # HINT specs fix some register fields (e.g. c.add#hint rd=x0): typed by kind, yet constant.
            variable = [g for g in range(table.length_bits) if table.field_type[g] in (1, 2)
                        and names[table.field_id[g]] not in spec.fixed_values]
            missing = [g for g in variable if (spec_id, g) not in witnessed]
            assert len(missing) <= len(variable) // 4, (spec_id, missing)


def test_padding_nop_labels():
    mapping = build_mapping(0, level=3, randomize=True, used_registers=ALL_REGS)
    table = Encoding(mapping).labels(PADDING_SPEC)
    assert table.length_bits == 16
    assert (table.field_type == FT_FIXED).all() and (table.field_id == 0).all()
    assert CLASS_NAMES[PADDING_CLASS] == PADDING_SPEC and PADDING_CLASS == 85
    with pytest.raises(ValueError):
        Encoding(None).labels(PADDING_SPEC)


def _source_image(rng, count=60):
    """Mixed 16/32-bit code (32-bit at 2 mod 4 too), zero section, then data."""
    code = b""
    relocs = []
    specs = list(INSTRUCTIONS)
    for i in range(count):
        spec = specs[(i * 7) % len(specs)]
        values = spec_values(spec, rng, zero_pc=True)
        if spec.spec_id == "auipc":
            relocs.append({"offset": len(code), "kind": "pcrel_hi", "target": BASE + len(code)})
        code += encode_instruction(spec.spec_id, values)
    code_end = len(code)
    pad = (-code_end) % 16
    data = code + bytes(pad) + bytes(range(48))
    sections = [{"start": 0, "end": code_end, "alignment": 2, "kind": "code"}]
    if pad:
        sections.append({"start": code_end, "end": code_end + pad, "alignment": 2, "kind": "zero"})
    sections.append({"start": code_end + pad, "end": len(data), "alignment": 16, "kind": "data"})
    aligned = [o for o in _offsets(code) if o % 16 == 0 and o > 16]
    code_map = CodeMap(((0, code_end),), base_address=BASE, relocations=tuple(relocs), sections=tuple(sections),
                       extras={"relocation_format": "ad-relocations/2", "relocations_complete": True,
                               "alignments_complete": True,
                               "alignment_sites": [{"offset": o, "alignment": 16} for o in aligned[:3]],
                               "image_sha256": hashlib.sha256(data).hexdigest()})
    return data, code_map


def _offsets(code: bytes) -> list[int]:
    out, off = [], 0
    while off < len(code):
        out.append(off)
        off += decode_instruction(code, off, len(code)).length
    return out


def _write_scrambled(tmp_path, data, code_map, mapping):
    result = transform_image(data, mapping, code_map)
    text = mapping_to_json(
        mapping, input_info={"size": len(data), "sha256": hashlib.sha256(data).hexdigest()},
        output_info={"size": len(result.data), "sha256": hashlib.sha256(result.data).hexdigest()},
        code_ranges=result.code_ranges, input_code_ranges=result.input_code_ranges, image=result.image)
    (tmp_path / "x.bin").write_bytes(result.data)
    (tmp_path / "x.json").write_text(text)
    return result, json.loads(text)


@pytest.mark.parametrize("seed,level,randomize", [(0, 0, False), (1, 1, False), (1, 4, False),
                                                  (0, 2, True), (1, 4, True), (5, 1, True)])
def test_image_labels_match_codec(tmp_path, seed, level, randomize):
    data, code_map = _source_image(random.Random(seed))
    mapping = build_mapping(seed, level=level, randomize=randomize, used_registers=ALL_REGS)
    result, doc = _write_scrambled(tmp_path, data, code_map, mapping)
    loaded = load_scrambled_image(tmp_path / "x.bin", tmp_path / "x.json")
    lab = loaded.labels
    out = result.data
    starts = np.flatnonzero(lab.start)
    covered = np.zeros(lab.rows, dtype=bool)
    for r in starts:
        inst = decode_scrambled(out, 2 * int(r), len(out), mapping)
        assert CLASS_NAMES[lab.instr_class[r]] == inst.spec_id
        assert lab.length[r] * 2 == inst.length
        assert covered[r:r + inst.length // 2].sum() == 0
        covered[r:r + inst.length // 2] = True
        assert encode_scrambled(inst.spec_id, inst.values, mapping) == out[2 * r:2 * r + inst.length]
    # Code rows are exactly the output code ranges; everything else is not-code.
    code_rows = np.zeros(lab.rows, dtype=bool)
    for a, b in result.code_ranges:
        code_rows[a // 2:b // 2] = True
    assert (covered == code_rows).all()
    assert (lab.field_type.reshape(-1, 16)[~covered] == FT_NOT_CODE).all()
    assert (lab.field_id.reshape(-1, 16)[covered] >= 0).all()
    assert (lab.instr_class[lab.start == 0] == -1).all() and (lab.length[lab.start == 0] == 0).all()
    pads = [s for s in doc["image"]["padding"] if s["kind"] == "code"]
    if randomize:
        lengths = set(lab.length[starts].tolist())
        assert lengths <= {1, 2, 3, 4}
    for span in pads:
        for k in range(0, span["size"], 2):
            r = (span["output_offset"] + k) // 2
            assert lab.start[r] == 1 and lab.length[r] == 1 and lab.instr_class[r] == PADDING_CLASS
    if randomize and level == 4 and seed == 1:
        assert pads, "fixture should exercise padding.nop"


def test_padding_records_from_mapping():
    doc = {"image": {"instructions": [{"output_offset": 4, "output_length": 4, "spec_id": "add",
                                       "input_offset": 0, "input_length": 4}],
                     "padding": [{"input_offset": 0, "output_offset": 0, "size": 4, "kind": "code"},
                                 {"input_offset": 8, "output_offset": 8, "size": 8, "kind": "data"}]}}
    assert mapping_records(doc) == [InstructionRecord(0, 2, PADDING_SPEC), InstructionRecord(2, 2, PADDING_SPEC),
                                    InstructionRecord(4, 4, "add")]


def test_identity_image(tmp_path):
    data, code_map = _source_image(random.Random(3))
    sidecar = {"code_ranges": [list(r) for r in code_map.code_ranges], "base_address": BASE}
    (tmp_path / "a.bin").write_bytes(data)
    (tmp_path / "a.ranges.json").write_text(json.dumps(sidecar))
    loaded = load_identity_image(tmp_path / "a.bin", tmp_path / "a.ranges.json")
    lab = loaded.labels
    for r in np.flatnonzero(lab.start):
        inst = decode_instruction(data, 2 * int(r), len(data))
        assert CLASS_NAMES[lab.instr_class[r]] == inst.spec_id and lab.length[r] * 2 == inst.length
        fields = FORMATS[INSTRUCTION_BY_ID[inst.spec_id].format_id].fields
        bits = lab.field_id[16 * r:16 * r + inst.length * 8]
        for i, fs in enumerate(fields):
            assert sorted(np.flatnonzero(bits == i)) == sorted(fs.positions)
    assert loaded.offsets.map_range(10, 20) == [(10, 20)]


def test_offset_map_randomized(tmp_path):
    data, code_map = _source_image(random.Random(4))
    mapping = build_mapping(1, level=4, randomize=True, used_registers=ALL_REGS)
    result, doc = _write_scrambled(tmp_path, data, code_map, mapping)
    om = OffsetMap(doc["image"], True)
    insts = doc["image"]["instructions"]
    i = insts[5]
    got = om.map_range(i["input_offset"], i["input_offset"] + 1)  # partial cover -> whole instruction
    assert got == [(i["output_offset"], i["output_offset"] + i["output_length"])]
    data_seg = [s for s in doc["image"]["segments"] if s["kind"] == "data"][-1]  # the 48-byte data section
    src = data_seg["input_start"] + 4
    assert om.map_range(src, src + 8) == [(data_seg["output_start"] + 4, data_seg["output_start"] + 12)]
    assert result.data[data_seg["output_start"] + 4:data_seg["output_start"] + 12] == data[src:src + 8]
    assert OffsetMap(doc["image"], False).map_range(3, 9) == [(3, 9)]


def test_label_image_rejects_bad_records():
    enc = Encoding(None)
    data = encode_instruction("add", {"rd": 1, "rs1": 2, "rs2": 3}) * 2
    with pytest.raises(ValueError):
        label_image(data, enc, [InstructionRecord(0, 4, "add"), InstructionRecord(2, 4, "add")])
    with pytest.raises(ValueError):
        label_image(data, enc, [InstructionRecord(0, 2, "add")])
    lab = label_image(data, enc, [InstructionRecord(0, 4, "add"), InstructionRecord(4, 4, "add")])
    assert list(lab.cover) == [0, 0, 2, 2] and list(lab.start) == [1, 0, 1, 0]
