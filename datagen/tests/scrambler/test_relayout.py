"""Relayout proofs use source bytes and final targets, not round trips alone."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from datagen.scrambler.image import (
    CodeMap, analyze_image, load_code_map, restore_image, transform_image,
    validate_image_metadata,
)
from datagen.scrambler.isa import INSTRUCTION_BY_ID, encode_instruction
from datagen.scrambler.mapping import build_mapping, mapping_from_json, mapping_to_json
from datagen.scrambler.relocations import validate_source
from datagen.scrambler.transform import PADDING_SPEC, decode_scrambled, padding_bytes
ROOT = Path(__file__).resolve().parents[2]
BASE = 0x12000


def _parts(value):
    high = (value + 2048) // 4096
    return (high * 4096) & 0xffffffff, value - high * 4096


def _map(data, code_end, relocations=(), *, base=BASE, sections=None, sites=()):
    return CodeMap(
        ((0, code_end),), base_address=base, relocations=tuple(relocations),
        sections=tuple(sections or ({"start": 0, "end": len(data), "alignment": 2, "kind": "code"},)),
        extras={"relocation_format": "ad-relocations/2", "relocations_complete": True,
                "alignments_complete": True, "alignment_sites": list(sites),
                "image_sha256": hashlib.sha256(data).hexdigest()},
    )


def _synthetic():
    instructions = []

    def emit(offset, spec, **values):
        assert sum(map(len, instructions)) == offset
        instructions.append(encode_instruction(spec, values))

    emit(0, "c.addi", rd=8, imm=1)
    emit(2, "c.nop")
    emit(4, "beq", rs1=8, rs2=0, imm=68)
    emit(8, "c.beqz", rs1=8, imm=64)
    emit(10, "c.j", imm=-6)
    emit(12, "auipc", rd=5, imm=_parts(128 - 12)[0])
    emit(16, "addi", rd=6, rs1=0, imm=7)
    emit(20, "lw", rd=6, rs1=5, imm=_parts(128 - 12)[1])
    emit(24, "auipc", rd=7, imm=_parts(132 - 24)[0])
    emit(28, "c.nop")
    emit(30, "sw", rs2=6, rs1=7, imm=_parts(132 - 24)[1])
    emit(34, "auipc", rd=1, imm=_parts(72 - 34)[0])
    emit(38, "c.nop")
    emit(40, "jalr", rd=1, rs1=1, imm=_parts(72 - 34)[1])
    emit(44, "lui", rd=9, imm=_parts(BASE + 128)[0])
    emit(48, "lw", rd=10, rs1=9, imm=_parts(BASE + 128)[1])
    emit(52, "sw", rs2=10, rs1=9, imm=_parts(BASE + 132)[1])
    emit(56, "jal", rd=1, imm=16)
    emit(60, "c.bnez", rs1=8, imm=-56)
    emit(62, "c.jal", imm=10)
    emit(64, "addi", rd=8, rs1=8, imm=-1)
    emit(68, "jal", rd=0, imm=-64)
    emit(72, "ebreak")
    emit(76, "c.nop")
    emit(78, "c.nop")
    data = b"".join(instructions) + bytes(48)
    data += (BASE + 4).to_bytes(4, "little")
    data += ((72 - 128) & 0xffffffff).to_bytes(4, "little")
    data += (0xf0000000).to_bytes(4, "little") + b"KEEP"
    data += (BASE + 160).to_bytes(4, "little") + bytes(12)
    relocs = [
        {"offset": 4, "kind": "branch", "target": BASE + 72},
        {"offset": 8, "kind": "rvc_branch", "target": BASE + 72},
        {"offset": 10, "kind": "rvc_jump", "target": BASE + 4},
        {"offset": 12, "kind": "pcrel_hi", "target": BASE + 128},
        {"offset": 20, "kind": "pcrel_lo_i", "hi": 12, "target": BASE + 128},
        {"offset": 24, "kind": "pcrel_hi", "target": BASE + 132},
        {"offset": 30, "kind": "pcrel_lo_s", "hi": 24, "target": BASE + 132},
        {"offset": 34, "kind": "call", "lo": 40, "target": BASE + 72},
        {"offset": 44, "kind": "abs_hi", "target": BASE + 128},
        {"offset": 48, "kind": "abs_lo_i", "target": BASE + 128},
        {"offset": 52, "kind": "abs_lo_s", "target": BASE + 132},
        {"offset": 56, "kind": "jal", "target": BASE + 72},
        {"offset": 128, "kind": "abs32", "target": BASE + 4},
        {"offset": 132, "kind": "delta32", "target": BASE + 72, "origin": BASE + 128},
        {"offset": 136, "kind": "abs32", "target": 0xf0000000, "external": True},
        {"offset": 144, "kind": "abs32", "target": BASE + 160},
    ]
    sections = [
        {"start": 0, "end": 80, "alignment": 16, "kind": "code"},
        {"start": 80, "end": 128, "alignment": 16, "kind": "zero"},
        {"start": 128, "end": 148, "alignment": 32, "kind": "data"},
        {"start": 148, "end": 160, "alignment": 4, "kind": "zero"},
    ]
    return data, _map(data, 80, relocs, sections=sections,
                      sites=({"offset": 4, "alignment": 4}, {"offset": 64, "alignment": 32}))


@pytest.fixture(scope="module", params=[(1, 0), (2, 18), (3, 94), (4, 0)])
def randomized(request):
    data, code_map = _synthetic()
    level, seed = request.param
    analysis = analyze_image(data, code_map, level=level)
    return build_mapping(seed, level=level, randomize=True, used_registers=analysis.used_registers)


def _mapped(result, source_offset):
    # Independent reconstruction from public image records; instruction labels
    # override prior range ends, including the padding before a continuation.
    for record in result.image["instructions"]:
        if record["input_offset"] == source_offset:
            return record["output_offset"]
    for segment in result.image["segments"]:
        start, size = segment["input_start"], segment["size"]
        if segment["kind"] == "data" and start <= source_offset < start + size:
            return segment["output_start"] + source_offset - start
    if source_offset == sum(s["size"] for s in result.image["segments"]):
        return len(result.data)
    for segment in result.image["segments"]:
        if segment["input_start"] == source_offset:
            return segment["output_start"]
    raise AssertionError(f"unmapped test label {source_offset:#x}")


def _forward_proof(data, code_map, mapping, result):
    records = {r["input_offset"]: r for r in result.image["instructions"]}
    decoded = {source: decode_scrambled(result.data, r["output_offset"],
                r["output_offset"] + r["output_length"], mapping) for source, r in records.items()}
    base = code_map.base_address

    def target(record):
        return record["target"] if record.get("external", False) else base + _mapped(result, record["target"] - base)

    for relocation in code_map.relocations:
        kind, offset = relocation["kind"], relocation["offset"]
        expected = target(relocation)
        if kind in ("abs32", "delta32"):
            if kind == "delta32":
                expected -= base + _mapped(result, relocation["origin"] - base)
            output = _mapped(result, offset)
            assert int.from_bytes(result.data[output:output + 4], "little") == expected & 0xffffffff
        elif kind in ("branch", "jal", "rvc_branch", "rvc_jump"):
            assert base + records[offset]["output_offset"] + decoded[offset].values["imm"] == expected
        else:
            high_offset = relocation.get("hi", offset)
            displacement = expected if kind.startswith("abs_") else expected - (base + records[high_offset]["output_offset"])
            high, low = _parts(displacement)
            assert decoded[offset].values["imm"] == (high if kind.endswith("_hi") or kind == "call" else low)
            if kind == "call":
                assert decoded[relocation["lo"]].values["imm"] == low
    # Direct transfers absent from ELF relocations must also be repaired.
    for source in analyze_image(data, code_map, level=mapping.level).instructions:
        fmt = INSTRUCTION_BY_ID[source.spec_id].format_id
        if fmt in ("B", "J", "CB_BRANCH", "CJ"):
            expected = base + _mapped(result, source.offset + source.values["imm"])
            assert base + records[source.offset]["output_offset"] + decoded[source.offset].values["imm"] == expected
    for section in code_map.sections:
        assert (base + _mapped(result, section["start"])) % section["alignment"] == 0
    for site in code_map.extras["alignment_sites"]:
        assert (base + _mapped(result, site["offset"])) % site["alignment"] == 0
    # Every nonrelocated data byte remains unchanged, including source zero fill.
    patched_data = {r["offset"] + i for r in code_map.relocations
                    if r["kind"] in ("abs32", "delta32") for i in range(4)}
    for segment in result.image["segments"]:
        if segment["kind"] == "data":
            for i in range(segment["size"]):
                source, output = segment["input_start"] + i, segment["output_start"] + i
                if source not in patched_data:
                    assert result.data[output] == data[source]


def test_all_relocations_final_targets_and_exact_inverse(randomized):
    data, code_map = _synthetic()
    expected_kinds = {
        "branch", "jal", "rvc_branch", "rvc_jump",
        "pcrel_hi", "pcrel_lo_i", "pcrel_lo_s",
        "abs_hi", "abs_lo_i", "abs_lo_s",
        "call", "abs32", "delta32",
    }
    assert {r["kind"] for r in code_map.relocations} == expected_kinds
    assert any(r.get("external") for r in code_map.relocations)
    result = transform_image(data, randomized, code_map)
    _forward_proof(data, code_map, randomized, result)
    assert restore_image(result.data, randomized, result.image) == data
    source_nops = [i.offset for i in analyze_image(data, code_map, level=randomized.level).instructions if i.spec_id == "c.nop"]
    assert [r["input_offset"] for r in result.image["instructions"] if r["spec_id"] == "c.nop"] == source_nops
    assert all(r["spec_id"] != PADDING_SPEC for r in result.image["instructions"])
    for span in result.image["padding"]:
        output, size = span["output_offset"], span["size"]
        expected = padding_bytes(randomized) * (size // 2) if span["kind"] == "code" else bytes(size)
        assert result.data[output:output + size] == expected
        if span["kind"] == "code":
            assert decode_scrambled(result.data, output, output + 2, randomized).spec_id == PADDING_SPEC
    document = mapping_to_json(
        randomized, input_info={"size": len(data), "sha256": hashlib.sha256(data).hexdigest()},
        output_info={"size": len(result.data), "sha256": hashlib.sha256(result.data).hexdigest()},
        input_code_ranges=result.input_code_ranges, code_ranges=result.code_ranges, image=result.image,
    )
    loaded = mapping_from_json(document)
    assert restore_image(result.data, loaded, json.loads(document)["image"]) == data


def test_alignment_inserts_executable_nops_and_preserves_source_nop(randomized):
    # c.addi grows; the real source c.nop remains a separate mapped instruction.
    code = encode_instruction("c.addi", {"rd": 8, "imm": 1}) + bytes.fromhex("0100")
    code += encode_instruction("addi", {"rd": 8, "rs1": 8, "imm": 2})
    code_map = _map(code, len(code), sites=({"offset": 4, "alignment": 4},))
    result = transform_image(code, randomized, code_map)
    pads = [s for s in result.image["padding"] if s["kind"] == "code"]
    before = _mapped(result, 2) + 2
    size = (-(BASE + before)) % 4
    expected = [{"input_offset": 4, "output_offset": before, "size": size, "kind": "code"}] if size else []
    assert pads == expected
    assert (BASE + _mapped(result, 4)) % 4 == 0
    assert restore_image(result.data, randomized, result.image) == code
    # An eight-aligned source continuation after c.addi + three source nops
    # needs padding for every possible CI length (4, 6, or 8 bytes).
    code = code[:4] + bytes.fromhex("0100") * 2 + code[4:]
    code_map = _map(code, len(code), sites=({"offset": 8, "alignment": 8},))
    result = transform_image(code, randomized, code_map)
    pads = [s for s in result.image["padding"] if s["kind"] == "code"]
    assert len(pads) == 1 and pads[0]["input_offset"] == 8 and pads[0]["size"] in (2, 4, 6)
    assert (BASE + _mapped(result, 8)) % 8 == 0
    assert restore_image(result.data, randomized, result.image) == code


@pytest.mark.parametrize("name,value", [
    ("image_sha256", "0" * 64), ("relocations_complete", False),
    ("alignments_complete", False), ("relocation_format", None), ("alignment_sites", None),
])
def test_missing_or_wrong_completeness_and_hash(randomized, name, value):
    data, code_map = _synthetic()
    extras = dict(code_map.extras)
    if value is None:
        extras.pop(name)
    else:
        extras[name] = value
    with pytest.raises(ValueError):
        transform_image(data, randomized, replace(code_map, extras=extras))


@pytest.mark.parametrize("case", [
    "abs32_target", "high_target", "low_target", "mismatched_hi", "call_low",
    "duplicate", "call_overlap", "data_over_code", "unsupported", "undefined_external",
    "false_external", "interior_target", "missing_auipc", "bad_section", "bad_alignment",
    "interior_alignment", "duplicate_alignment", "nonzero_zero_section",
])
def test_rejects_wrong_source_relocations_even_with_correct_hash(randomized, case):
    data, code_map = _synthetic()
    relocs = deepcopy(list(code_map.relocations))
    sections = deepcopy(list(code_map.sections))
    extras = deepcopy(code_map.extras)
    pcrel_hi = next(r for r in relocs if r["offset"] == 12)
    pcrel_lo = next(r for r in relocs if r["offset"] == 20)
    abs32_first = next(r for r in relocs if r["offset"] == 128)
    abs32_ext = next(r for r in relocs if r["offset"] == 136)
    if case == "abs32_target":
        abs32_first["target"] = BASE + 8
    elif case == "high_target":
        pcrel_hi["target"] += 4096
        pcrel_hi["external"] = True
        pcrel_lo["target"] += 4096
        pcrel_lo["external"] = True
    elif case == "low_target":
        pcrel_hi["target"] += 4
        pcrel_lo["target"] += 4
    elif case == "mismatched_hi":
        pcrel_lo["hi"] = 24
    elif case == "call_low":
        data = data[:40] + encode_instruction("jalr", {"rd": 1, "rs1": 1, "imm": 39}) + data[44:]
    elif case == "duplicate":
        relocs.append(dict(abs32_first))
    elif case == "call_overlap":
        relocs.append({"offset": 40, "kind": "abs_lo_i", "target": BASE + 38})
    elif case == "data_over_code":
        relocs.append({"offset": 4, "kind": "abs32", "target": BASE + 72})
    elif case == "unsupported":
        relocs[0]["kind"] = "got_hi"
    elif case == "undefined_external":
        abs32_ext.pop("external")
    elif case == "false_external":
        abs32_first["external"] = True
    elif case == "interior_target":
        abs32_first["target"] = BASE + 6
    elif case == "missing_auipc":
        relocs = [r for r in relocs if r["offset"] not in (12, 20)]
    elif case == "bad_section":
        sections[1]["start"] += 2
    elif case == "bad_alignment":
        sections[0]["alignment"] = 3
    elif case == "interior_alignment":
        extras["alignment_sites"] = [{"offset": 6, "alignment": 2}]
    elif case == "duplicate_alignment":
        extras["alignment_sites"] = [extras["alignment_sites"][0]] * 2
    elif case == "nonzero_zero_section":
        data = data[:80] + b"!" + data[81:]
    extras["image_sha256"] = hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError):
        transform_image(data, randomized, replace(code_map, relocations=relocs, sections=sections, extras=extras))


@pytest.mark.parametrize("kind", ["branch", "jal", "rvc_branch", "rvc_jump"])
def test_declared_direct_target_must_match_original_bytes(randomized, kind):
    data, code_map = _synthetic()
    offset = {"branch": 4, "jal": 56, "rvc_branch": 8, "rvc_jump": 10}[kind]
    relocs = [r for r in code_map.relocations if r["offset"] != offset]
    relocs.append({"offset": offset, "kind": kind, "target": BASE + 64})
    with pytest.raises(ValueError):
        transform_image(data, randomized, replace(code_map, relocations=relocs))


def test_branch_overflow_uses_final_section_alignment_before_allocation(randomized):
    base = (1 << 30) - 256
    code = encode_instruction("beq", {"rs1": 0, "rs2": 0, "imm": 256})
    code += encode_instruction("c.addi", {"rd": 8, "imm": 1}) * 126 + encode_instruction("ebreak", {})
    sections = [
        {"start": 0, "end": 256, "alignment": 2, "kind": "code"},
        {"start": 256, "end": 260, "alignment": 1 << 30, "kind": "code"},
    ]
    # Growth crosses the aligned source address, requiring nearly 1GiB of pad.
    with pytest.raises(ValueError):
        transform_image(code, randomized, _map(code, len(code), base=base, sections=sections))


@pytest.mark.parametrize("kind", ["code", "data"])
def test_restore_checks_recorded_padding_contents(randomized, kind):
    prefix = encode_instruction("c.addi", {"rd": 8, "imm": 1}) + bytes.fromhex("0100") * 3
    if kind == "code":
        data = prefix + encode_instruction("ebreak", {})
        code_map = _map(data, len(data), sites=({"offset": 8, "alignment": 8},))
    else:
        data = prefix + b"DATA"
        sections = [{"start": 0, "end": 8, "alignment": 2, "kind": "code"},
                    {"start": 8, "end": 12, "alignment": 8, "kind": "data"}]
        code_map = _map(data, 8, sections=sections)
    result = transform_image(data, randomized, code_map)
    spans = [s for s in result.image["padding"] if s["kind"] == kind]
    assert len(spans) == 1
    changed = bytearray(result.data)
    changed[spans[0]["output_offset"]] ^= 1
    with pytest.raises(ValueError):
        restore_image(bytes(changed), randomized, result.image)


@pytest.mark.parametrize("case", ["offset", "length", "missing_instruction", "hole", "padding",
                                  "field", "value", "data_patch_code", "overlap", "corpus"])
def test_metadata_rejects_arbitrary_writes_and_broken_partitions(randomized, case):
    data, code_map = _synthetic()
    result = transform_image(data, randomized, code_map)
    image = deepcopy(result.image)
    if case == "offset":
        image["instructions"][0]["output_offset"] += 2
    elif case == "length":
        image["instructions"][0]["output_length"] = 2
    elif case == "missing_instruction":
        image["instructions"].pop()
    elif case == "hole":
        image["segments"][1]["output_start"] += 2
    elif case == "padding":
        image["padding"] = [{"input_offset": 6, "output_offset": 0, "size": 2, "kind": "code"}]
    elif case == "field":
        image["relocation_patches"].append({"input_offset": 0, "field": "rd", "value": 8})
    elif case == "value":
        image["relocation_patches"].append({"input_offset": 4, "field": "imm", "value": True})
    elif case == "data_patch_code":
        image["relocation_patches"].append({"input_offset": 0, "original_bytes": "00000000"})
    elif case == "overlap":
        image["relocation_patches"].append(dict(image["relocation_patches"][0]))
    elif case == "corpus":
        image["original_instructions"] = data.hex()
    with pytest.raises(ValueError):
        validate_image_metadata(image, len(data), len(result.data), result.input_code_ranges, result.code_ranges, randomized)
    with pytest.raises(ValueError):
        restore_image(result.data, randomized, image)


@pytest.mark.parametrize("location", ["base", "relocation", "section", "alignment"])
@pytest.mark.parametrize("value", [True, 1.0, None])
def test_known_sidecar_numbers_are_not_coerced(tmp_path, location, value):
    data, code_map = _synthetic()
    document = {"code_ranges": [[0, 80]], "base_address": BASE,
                "relocations": list(code_map.relocations), "sections": list(code_map.sections), **code_map.extras}
    # Normalized CodeMap tuples are valid JSON arrays after json.dumps.
    document = json.loads(json.dumps(document))
    if location == "base":
        document["base_address"] = value
    elif location == "relocation":
        document["relocations"][0]["target"] = value
    elif location == "section":
        document["sections"][0]["alignment"] = value
    else:
        document["alignment_sites"][0]["offset"] = value
    path = tmp_path / "invalid.ranges.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(path)


def test_known_numbers_accept_base_zero_strings_and_unrelated_extras(tmp_path, randomized):
    data, code_map = _synthetic()
    document = {"code_ranges": [[0, 80]], "base_address": hex(BASE),
                "relocations": deepcopy(list(code_map.relocations)),
                "sections": deepcopy(list(code_map.sections)), **code_map.extras,
                "unrelated": {"opaque": True}}
    for record in document["relocations"]:
        for key in ("offset", "target", "hi", "lo", "origin"):
            if key in record:
                record[key] = hex(record[key])
    for section in document["sections"]:
        for key in ("start", "end", "alignment"):
            section[key] = hex(section[key])
    document["alignment_sites"] = [{"offset": "0x4", "alignment": "0x4"}]
    path = tmp_path / "strings.ranges.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    loaded = load_code_map(path)
    assert loaded.extras["unrelated"] == {"opaque": True}
    result = transform_image(data, randomized, loaded)
    assert restore_image(result.data, randomized, result.image) == data
    ordinary = replace(loaded, extras={"unrelated": object()})
    regular = build_mapping(0, level=1)
    result = transform_image(data, regular, ordinary)
    assert restore_image(result.data, regular, result.image) == data


@pytest.fixture(scope="module")
def compiled_source():
    # All compiler/exporter products remain in the repository's ignored tree.
    prebuilt = ROOT / ".tools/tmp/gate-r-fixture"
    prebuilt_bin = prebuilt / "relayout.bin"
    prebuilt_map = prebuilt / "relayout.ranges.json"
    prefix = (
        os.environ.get("RISCV_GNU_PREFIX")
        or os.environ.get("RISCV_TOOLCHAIN_PREFIX")
        or str(ROOT / ".tools/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf-")
    )
    gcc_path = Path(f"{prefix}gcc")
    if not gcc_path.exists() and prebuilt_bin.is_file() and prebuilt_map.is_file():
        yield prebuilt_bin.read_bytes(), load_code_map(prebuilt_map)
        return

    scratch = ROOT / ".tools/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="relayout-test-", dir=scratch) as directory:
        output = Path(directory)
        subprocess.run([sys.executable, str(Path(__file__).parent / "fixtures/build.py"),
                        "--prefix", prefix, "--output", str(output), "--stem", "relayout"],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        yield (output / "relayout.bin").read_bytes(), load_code_map(output / "relayout.ranges.json")

@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_real_source_fixture_forward_targets_and_inverse(compiled_source, level):
    data, code_map = compiled_source
    assert code_map.base_address == BASE
    used = analyze_image(data, code_map, level=level).used_registers
    mapping = build_mapping(0, level=level, randomize=True, used_registers=used)
    result = transform_image(data, mapping, code_map)
    _forward_proof(data, code_map, mapping, result)
    assert restore_image(result.data, mapping, result.image) == data
    kinds = {r["kind"] for r in code_map.relocations}
    assert {"pcrel_hi", "pcrel_lo_i", "pcrel_lo_s", "call", "abs_hi", "abs_lo_i", "abs32", "delta32", "branch", "rvc_branch"} <= kinds


@pytest.mark.parametrize("offset", [44, 48, 52])
def test_absolute_fragments_cross_check_full_declared_target(randomized, offset):
    data, code_map = _synthetic()
    relocs = deepcopy(list(code_map.relocations))
    record = next(r for r in relocs if r["offset"] == offset)
    if offset == 44:
        record["target"] += 4096
        record["external"] = True
    else:
        record["target"] += 4
    with pytest.raises(ValueError):
        transform_image(data, randomized, replace(code_map, relocations=relocs))


def test_call_high_fragment_is_checked_independently(randomized):
    data, code_map = _synthetic()
    data = data[:34] + encode_instruction("auipc", {"rd": 1, "imm": 4096}) + data[38:]
    extras = {**code_map.extras, "image_sha256": hashlib.sha256(data).hexdigest()}
    with pytest.raises(ValueError):
        transform_image(data, randomized, replace(code_map, extras=extras))


def test_absolute_external_high_and_signed_low_remain_fixed(randomized):
    target = 0xf1234ffc
    high, low = _parts(target)
    assert low == -4
    data = encode_instruction("lui", {"rd": 5, "imm": high})
    data += encode_instruction("lw", {"rd": 6, "rs1": 5, "imm": low})
    data += encode_instruction("sw", {"rs2": 6, "rs1": 5, "imm": low})
    relocs = [{"offset": offset, "kind": kind, "target": target, "external": True}
              for offset, kind in ((0, "abs_hi"), (4, "abs_lo_i"), (8, "abs_lo_s"))]
    code_map = _map(data, len(data), relocs)
    result = transform_image(data, randomized, code_map)
    _forward_proof(data, code_map, randomized, result)
    assert result.image["relocation_patches"] == []
    assert restore_image(result.data, randomized, result.image) == data


@pytest.mark.parametrize("prefix_size", [16, 4096])
def test_negative_pcrel_low_uses_original_hi_pc_then_final_hi_pc(randomized, prefix_size):
    high_offset, low_offset = prefix_size + 4, prefix_size + 8
    high, low = _parts(-high_offset)
    data = b"\xa5" * prefix_size
    data += encode_instruction("c.addi", {"rd": 8, "imm": 1}) + bytes.fromhex("0100")
    data += encode_instruction("auipc", {"rd": 5, "imm": high})
    data += encode_instruction("lw", {"rd": 6, "rs1": 5, "imm": low})
    sections = [{"start": 0, "end": prefix_size, "alignment": 8, "kind": "data"},
                {"start": prefix_size, "end": len(data), "alignment": 16, "kind": "code"}]
    relocs = [{"offset": high_offset, "kind": "pcrel_hi", "target": BASE},
              {"offset": low_offset, "kind": "pcrel_lo_i", "hi": high_offset, "target": BASE}]
    code_map = replace(_map(data, len(data), relocs, sections=sections),
                       code_ranges=((prefix_size, len(data)),))
    result = transform_image(data, randomized, code_map)
    _forward_proof(data, code_map, randomized, result)
    record = next(r for r in result.image["instructions"] if r["input_offset"] == low_offset)
    decoded = decode_scrambled(result.data, record["output_offset"],
                               record["output_offset"] + record["output_length"], randomized)
    assert decoded.values["imm"] == _parts(-_mapped(result, high_offset))[1]
    assert decoded.values["imm"] != low
    assert restore_image(result.data, randomized, result.image) == data


def test_overlapping_data_relocations_are_checked_after_original_bytes(randomized):
    data, code_map = _synthetic()
    target = int.from_bytes(data[130:134], "little")
    relocs = [*code_map.relocations, {"offset": 130, "kind": "abs32", "target": target, "external": True}]
    with pytest.raises(ValueError):
        transform_image(data, randomized, replace(code_map, relocations=relocs))


def test_delta32_wrong_target_with_correct_hash(randomized):
    data, code_map = _synthetic()
    relocs = deepcopy(list(code_map.relocations))
    next(r for r in relocs if r["kind"] == "delta32")["target"] = BASE + 76
    with pytest.raises(ValueError):
        transform_image(data, randomized, replace(code_map, relocations=relocs))


def test_delta32_signed_overflow_after_layout(randomized):
    base = 0x80000000 - 32
    code = encode_instruction("c.addi", {"rd": 8, "imm": 1}) * 16
    code += encode_instruction("ebreak", {})
    data = code + (0x80000000).to_bytes(4, "little")
    sections = [{"start": 0, "end": 36, "alignment": 16, "kind": "code"},
                {"start": 36, "end": 40, "alignment": 4, "kind": "data"}]
    relocs = [{"offset": 36, "kind": "delta32", "target": 0,
               "origin": base + 32, "external": True}]
    code_map = _map(data, len(code), relocs, base=base, sections=sections)
    analysis = analyze_image(data, code_map, level=randomized.level)
    declarations, _ = validate_source(data, code_map, analysis.instructions)
    assert declarations
    with pytest.raises(ValueError, match="delta32.*exceeds signed32 width"):
        transform_image(data, randomized, code_map)

def test_outside_direct_target_requires_explicit_declaration(randomized):
    data = encode_instruction("beq", {"rs1": 0, "rs2": 0, "imm": 16})
    code_map = _map(data, len(data))
    with pytest.raises(ValueError):
        transform_image(data, randomized, code_map)
    relocs = ({"offset": 0, "kind": "branch", "target": BASE + 16, "external": True},)
    result = transform_image(data, randomized, replace(code_map, relocations=relocs))
    record = result.image["instructions"][0]
    decoded = decode_scrambled(result.data, 0, record["output_length"], randomized)
    assert decoded.values["imm"] == 16
    assert restore_image(result.data, randomized, result.image) == data


@pytest.mark.parametrize("target_offset", [0, 80, 141, 160])
def test_code_labels_range_ends_and_affine_data_targets(randomized, target_offset):
    data, code_map = _synthetic()
    target = BASE + target_offset
    data = data[:144] + target.to_bytes(4, "little") + data[148:]
    relocs = deepcopy(list(code_map.relocations))
    next(r for r in relocs if r["offset"] == 144)["target"] = target
    extras = {**code_map.extras, "image_sha256": hashlib.sha256(data).hexdigest()}
    code_map = replace(code_map, relocations=relocs, extras=extras)
    result = transform_image(data, randomized, code_map)
    _forward_proof(data, code_map, randomized, result)
    assert restore_image(result.data, randomized, result.image) == data


@pytest.mark.parametrize("missing", ["base_address", "relocations", "sections", "alignment_sites",
                                    "relocations_complete", "alignments_complete", "image_sha256"])
def test_declared_v2_sidecar_cannot_omit_required_metadata(tmp_path, missing):
    _, code_map = _synthetic()
    document = {"code_ranges": [[0, 80]], "base_address": BASE,
                "relocations": list(code_map.relocations), "sections": list(code_map.sections), **code_map.extras}
    document.pop(missing)
    path = tmp_path / "incomplete.ranges.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(path)
