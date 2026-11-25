"""Tests for CodeMap loader, image analysis, Level 0-3 image transforms and CLI --code-map."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
from typing import Any

import pytest

from datagen.scrambler.cli import main
from datagen.scrambler.image import (
    CodeMap,
    ImageAnalysis,
    ImageResult,
    analyze_image,
    load_code_map,
    restore_image,
    transform_image,
)
from datagen.scrambler.mapping import Mapping, build_mapping
from datagen.scrambler.transform import decode_scrambled


def test_load_code_map_valid_strings(tmp_path: Path) -> None:
    """load_code_map parses START:END range strings and preserves extras."""
    map_file = tmp_path / "code_map.json"
    map_file.write_text(
        json.dumps({
            "code_ranges": ["0x0:0x10", "0x20:0x30"],
            "notes": "test ranges",
            "extra_field": 12345,
        }),
        encoding="utf-8",
    )
    code_map = load_code_map(map_file)
    assert isinstance(code_map, CodeMap)
    assert code_map.code_ranges == ((0, 16), (32, 48))
    assert code_map.base_address == 0
    assert code_map.extras["notes"] == "test ranges"
    assert code_map.extras["extra_field"] == 12345


def test_load_code_map_valid_int_pairs(tmp_path: Path) -> None:
    """load_code_map accepts integer pairs [START, END] in code_ranges."""
    map_file = tmp_path / "int_pairs.json"
    map_file.write_text(
        json.dumps({
            "code_ranges": [[0, 16], [32, 48]],
            "base_address": 4096,
        }),
        encoding="utf-8",
    )
    code_map = load_code_map(map_file)
    assert code_map.code_ranges == ((0, 16), (32, 48))
    assert code_map.base_address == 4096


def test_load_code_map_base_address_hex_string(tmp_path: Path) -> None:
    """load_code_map parses base_address specified as hex string."""
    map_file = tmp_path / "base_hex.json"
    map_file.write_text(
        json.dumps({
            "code_ranges": ["0:16"],
            "base_address": "0x80000000",
        }),
        encoding="utf-8",
    )
    code_map = load_code_map(map_file)
    assert code_map.base_address == 0x80000000


def test_load_code_map_boolean_rejection(tmp_path: Path) -> None:
    """load_code_map rejects boolean values in ranges and base_address."""
    # Boolean item in list
    f1 = tmp_path / "bool_item.json"
    f1.write_text(json.dumps({"code_ranges": [True]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(f1)

    # Boolean bound in pair
    f2 = tmp_path / "bool_bound.json"
    f2.write_text(json.dumps({"code_ranges": [[0, True]]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(f2)

    # Boolean base_address
    f3 = tmp_path / "bool_base.json"
    f3.write_text(json.dumps({"code_ranges": ["0:16"], "base_address": True}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(f3)


@pytest.mark.parametrize("bound", [0.0, 2.0, 2.9, None, [], {}])
@pytest.mark.parametrize("index", [0, 1])
def test_load_code_map_rejects_noninteger_bounds(
    tmp_path: Path, bound: Any, index: int
) -> None:
    bounds = [0, 4]
    bounds[index] = bound
    map_file = tmp_path / "bad_bound.json"
    map_file.write_text(json.dumps({"code_ranges": [bounds]}), encoding="utf-8")
    with pytest.raises(ValueError, match="bounds must be integers"):
        load_code_map(map_file)


def test_load_code_map_accepts_base_zero_string_pairs(tmp_path: Path) -> None:
    map_file = tmp_path / "string_pairs.json"
    map_file.write_text(
        json.dumps({"code_ranges": [["0x2", "0x10"], ["0x20", "0x24"]]}),
        encoding="utf-8",
    )
    assert load_code_map(map_file).code_ranges == ((2, 16), (32, 36))


@pytest.mark.parametrize("ranges", [(), [], ((0, 0),), ((2, 2),)])
def test_code_map_rejects_empty_ranges(ranges: Any) -> None:
    with pytest.raises(ValueError):
        CodeMap(code_ranges=ranges)


@pytest.fixture
def mixed_image() -> tuple[bytes, CodeMap]:
    # Independent source encodings: C.NOP, ADDI x5,x0,-1, MUL x6,x5,x5,
    # C.SWSP x5,12(sp), then C.LW x9,4(x10) and C.JAL +2.
    # The header and gap contain unsupported source encodings deliberately.
    header = bytes.fromhex("73100000")
    first_code = bytes.fromhex("0100 9302f0ff 33835202 16c6")
    gap = bytes.fromhex("ffff 73100000")
    second_code = bytes.fromhex("4441 0920")
    trailer = bytes.fromhex("7f00ff")
    return (
        header + first_code + gap + second_code + trailer,
        CodeMap(code_ranges=((4, 16), (22, 26)), base_address=0x80001000),
    )


def test_analyze_image_mixed_boundaries_and_registers(
    mixed_image: tuple[bytes, CodeMap],
) -> None:
    data, code_map = mixed_image
    analysis = analyze_image(data, code_map, level=0)
    assert isinstance(analysis, ImageAnalysis)
    assert [(inst.offset, inst.length, inst.spec_id) for inst in analysis.instructions] == [
        (4, 2, "c.nop"),
        (6, 4, "addi"),
        (10, 4, "mul"),
        (14, 2, "c.swsp"),
        (22, 2, "c.lw"),
        (24, 2, "c.jal"),
    ]
    assert analysis.used_registers == (0, 1, 2, 5, 6, 9, 10)
    for level in (1, 2, 3, 4):
        assert analyze_image(data, code_map, level=level) == analysis


@pytest.mark.parametrize("level", [5, -1, True, False, "1", "2", "3", "4", 1.0, 2.0, 3.0, 4.0, None])
def test_analyze_image_rejects_unsupported_levels(
    mixed_image: tuple[bytes, CodeMap], level: Any
) -> None:
    data, code_map = mixed_image
    with pytest.raises(ValueError):
        analyze_image(data, code_map, level=level)


def test_analyze_image_ignores_fence_nonregister_payload() -> None:
    # FENCE's ignored rd/rs1 bits must be retained without inventing register use.
    word = (0xA5 << 20) | (30 << 15) | (31 << 7) | 0x0F
    data = word.to_bytes(4, "little") + bytes.fromhex("73000000 73001000")
    analysis = analyze_image(data, CodeMap(code_ranges=((0, len(data)),)), level=0)
    assert analysis.used_registers == (0,)
    mapping = build_mapping(19, level=0)
    result = transform_image(data, mapping, CodeMap(code_ranges=((0, len(data)),)))
    assert restore_image(result.data, mapping, result.image) == data


@pytest.mark.parametrize(
    ("level", "seed"),
    [(0, 0), (0, 17), (0, 0xDEADBEEF), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1)],
)
def test_image_mixed_roundtrip_preserves_data(
    mixed_image: tuple[bytes, CodeMap], level: int, seed: int
) -> None:
    data, code_map = mixed_image
    mapping = build_mapping(seed, level=level)
    result = transform_image(data, mapping, code_map)
    assert isinstance(result, ImageResult)
    assert len(result.data) == len(data)
    assert result.input_code_ranges == result.code_ranges == code_map.code_ranges
    for start, end in ((0, 4), (16, 22), (26, len(data))):
        assert result.data[start:end] == data[start:end]
    analysis = analyze_image(data, code_map, level=level)
    for source in analysis.instructions:
        decoded = decode_scrambled(
            result.data, source.offset, source.offset + source.length, mapping
        )
        assert (decoded.spec_id, decoded.length, decoded.values) == (
            source.spec_id, source.length, source.values
        )
    assert restore_image(result.data, mapping, result.image) == data


def test_level1_big_parcels_swap_each_code_parcel_in_place(
    mixed_image: tuple[bytes, CodeMap],
) -> None:
    """Big Level 1 output is the Level 0 output of the same seed with the two bytes of every
    code parcel swapped (32-bit instructions at 2 mod 4 included); data bytes are untouched."""
    data, code_map = mixed_image
    little = build_mapping(1, level=0)
    big = build_mapping(1, level=1)
    assert (little.parcel_endian, big.parcel_endian) == ("little", "big")
    reference = transform_image(data, little, code_map)
    result = transform_image(data, big, code_map)
    assert result.image == reference.image
    analysis = analyze_image(data, code_map, level=1)
    assert {inst.offset % 4 for inst in analysis.instructions if inst.length == 4} == {2}
    expected = bytearray(data)
    for inst in analysis.instructions:
        word = int.from_bytes(reference.data[inst.offset:inst.offset + inst.length], "little")
        parcels = [(word >> 8) & 0xFF, word & 0xFF]
        if inst.length == 4:
            parcels += [(word >> 24) & 0xFF, (word >> 16) & 0xFF]
        expected[inst.offset:inst.offset + inst.length] = bytes(parcels)
    assert result.data == bytes(expected)
    assert restore_image(result.data, big, result.image) == data
    try:
        misread = restore_image(result.data, little, result.image)
    except ValueError:
        misread = None
    assert misread != data


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
@pytest.mark.parametrize(
    ("data", "ranges", "offset"),
    [
        (bytes.fromhex("0100 9302"), ((0, 4),), "0x2"),
        (bytes.fromhex("0100 73100000"), ((0, 6),), "0x2"),
    ],
)
def test_analyze_image_rejects_invalid_source_at_exact_offset(
    data: bytes, ranges: tuple[tuple[int, int], ...], offset: str, level: int
) -> None:
    """Truncated and unsupported (CSR) source code fails at its offset before any output."""
    code_map = CodeMap(code_ranges=ranges)
    with pytest.raises(ValueError, match=offset):
        analyze_image(data, code_map, level=level)
    with pytest.raises(ValueError, match=offset):
        transform_image(data, build_mapping(1, level=level), code_map)


@pytest.fixture
def transformed_image(
    mixed_image: tuple[bytes, CodeMap],
) -> tuple[bytes, Mapping, ImageResult]:
    data, code_map = mixed_image
    mapping = build_mapping(29, level=0)
    return data, mapping, transform_image(data, mapping, code_map)


@pytest.mark.parametrize("change", [{"level": 5}, {"level": True}, {"randomize": True}])
def test_image_pipeline_rejects_unsupported_levels_and_randomization(
    mixed_image: tuple[bytes, CodeMap],
    transformed_image: tuple[bytes, Mapping, ImageResult],
    change: dict[str, Any],
) -> None:
    _, code_map = mixed_image
    data, mapping, result = transformed_image
    unsupported = replace(mapping, **change)
    with pytest.raises(ValueError):
        transform_image(data, unsupported, code_map)
    with pytest.raises(ValueError):
        restore_image(result.data, unsupported, result.image)


@pytest.mark.parametrize("key", ["input_code_ranges", "code_ranges"])
@pytest.mark.parametrize(
    "ranges",
    [
        [],
        [[4, 14], [22, 26]],
        [[4, 16], [20, 26]],
        [[4, 16], [22, 30]],
        [[4, 16], [14, 26]],
        [[4, 16], [23, 26]],
        [[True, 16], [22, 26]],
        [[4.0, 16], [22, 26]],
        [[4, 16], [22, None]],
        [["4", 16], [22, 26]],
    ],
)
def test_restore_image_rejects_corrupt_ranges(
    transformed_image: tuple[bytes, Mapping, ImageResult], key: str, ranges: Any
) -> None:
    _, mapping, result = transformed_image
    metadata = deepcopy(result.image)
    metadata[key] = ranges
    with pytest.raises(ValueError):
        restore_image(result.data, mapping, metadata)


@pytest.mark.parametrize(
    ("collection", "field"),
    [
        ("segments", "input_start"),
        ("segments", "output_start"),
        ("segments", "size"),
        ("instructions", "input_offset"),
        ("instructions", "output_offset"),
        ("instructions", "input_length"),
        ("instructions", "output_length"),
    ],
)
@pytest.mark.parametrize("value", [False, True, 0.0, 2.0, 4.0, None, "4", []])
def test_restore_image_rejects_noninteger_positions(
    transformed_image: tuple[bytes, Mapping, ImageResult],
    collection: str,
    field: str,
    value: Any,
) -> None:
    _, mapping, result = transformed_image
    metadata = deepcopy(result.image)
    metadata[collection][0][field] = value
    with pytest.raises(ValueError):
        restore_image(result.data, mapping, metadata)


@pytest.mark.parametrize("corruption", ["missing", "extra", "overlap", "gap"])
def test_restore_image_rejects_incomplete_segment_coverage(
    transformed_image: tuple[bytes, Mapping, ImageResult], corruption: str
) -> None:
    _, mapping, result = transformed_image
    metadata = deepcopy(result.image)
    segments = metadata["segments"]
    if corruption == "missing":
        del segments[-1]
    elif corruption == "extra":
        segments.append(deepcopy(segments[-1]))
    elif corruption == "overlap":
        segments[1]["input_start"] = segments[1]["output_start"] = 2
    else:
        segments[1]["input_start"] = segments[1]["output_start"] = 6
    with pytest.raises(ValueError):
        restore_image(result.data, mapping, metadata)


@pytest.mark.parametrize(
    ("index", "field", "value"),
    [(0, "kind", "code"), (1, "kind", "data"), (2, "kind", "zero"),
     (0, "size", 6), (1, "output_start", 6), (4, "size", 1)],
)
def test_restore_image_rejects_corrupt_segment_partition(
    transformed_image: tuple[bytes, Mapping, ImageResult],
    index: int,
    field: str,
    value: Any,
) -> None:
    _, mapping, result = transformed_image
    metadata = deepcopy(result.image)
    metadata["segments"][index][field] = value
    with pytest.raises(ValueError):
        restore_image(result.data, mapping, metadata)


@pytest.mark.parametrize(
    "corruption",
    ["missing", "extra", "overlap", "reorder", "wrong_length", "wrong_spec", "data_record"],
)
def test_restore_image_rejects_corrupt_instruction_coverage(
    transformed_image: tuple[bytes, Mapping, ImageResult], corruption: str
) -> None:
    _, mapping, result = transformed_image
    metadata = deepcopy(result.image)
    records = metadata["instructions"]
    if corruption == "missing":
        del records[1]
    elif corruption == "extra":
        records.append(deepcopy(records[-1]))
    elif corruption == "overlap":
        records[1]["input_offset"] = records[1]["output_offset"] = 4
    elif corruption == "reorder":
        records[0], records[1] = records[1], records[0]
    elif corruption == "wrong_length":
        records[0]["input_length"] = records[0]["output_length"] = 4
    elif corruption == "wrong_spec":
        records[1]["spec_id"] = "mul"
    else:
        records[4]["input_offset"] = records[4]["output_offset"] = 16
    with pytest.raises(ValueError):
        restore_image(result.data, mapping, metadata)


def test_restore_image_rejects_relabelled_code_as_data(
    transformed_image: tuple[bytes, Mapping, ImageResult],
) -> None:
    _, mapping, result = transformed_image
    metadata = deepcopy(result.image)
    metadata["input_code_ranges"] = metadata["code_ranges"] = [[4, 16]]
    metadata["instructions"] = metadata["instructions"][:4]
    with pytest.raises(ValueError, match="code_ranges"):
        restore_image(result.data, mapping, metadata)


def test_load_code_map_odd_boundary_rejection(tmp_path: Path) -> None:
    """load_code_map rejects odd (non-2-byte-aligned) range boundaries."""
    f = tmp_path / "odd.json"
    f.write_text(json.dumps({"code_ranges": ["0:15"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(f)


def test_load_code_map_negative_boundary_rejection(tmp_path: Path) -> None:
    """load_code_map rejects negative boundaries."""
    f = tmp_path / "neg.json"
    f.write_text(json.dumps({"code_ranges": [["-2", "16"]]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(f)


def test_load_code_map_inverted_boundary_rejection(tmp_path: Path) -> None:
    """load_code_map rejects ranges where START >= END."""
    f = tmp_path / "inv.json"
    f.write_text(json.dumps({"code_ranges": [[16, 0]]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(f)


def test_load_code_map_overlapping_ranges(tmp_path: Path) -> None:
    """load_code_map rejects overlapping ranges."""
    f = tmp_path / "overlap.json"
    f.write_text(json.dumps({"code_ranges": ["0:16", "8:24"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(f)


def test_load_code_map_missing_file(tmp_path: Path) -> None:
    """Missing map file raises ValueError naming path."""
    missing = tmp_path / "nonexistent.json"
    with pytest.raises(ValueError) as excinfo:
        load_code_map(missing)
    assert str(missing) in str(excinfo.value)


def test_load_code_map_not_a_file(tmp_path: Path) -> None:
    """Directory passed as map file raises ValueError naming path."""
    dir_path = tmp_path / "somedir"
    dir_path.mkdir()
    with pytest.raises(ValueError) as excinfo:
        load_code_map(dir_path)
    assert str(dir_path) in str(excinfo.value)


def test_load_code_map_invalid_json(tmp_path: Path) -> None:
    """Invalid JSON in code-map file raises ValueError naming file."""
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{ unclosed", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_code_map(bad_json)
    assert str(bad_json) in str(excinfo.value)


def test_load_code_map_invalid_utf8(tmp_path: Path) -> None:
    """Invalid UTF-8 content in code-map file raises ValueError naming file."""
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\x80\x81\xff")
    with pytest.raises(ValueError) as excinfo:
        load_code_map(bad_utf8)
    assert str(bad_utf8) in str(excinfo.value)


def test_load_code_map_non_object(tmp_path: Path) -> None:
    """Top-level JSON value not being an object raises ValueError naming file."""
    non_obj = tmp_path / "array.json"
    non_obj.write_text('["0:16"]', encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_code_map(non_obj)
    assert str(non_obj) in str(excinfo.value)


def test_load_code_map_missing_code_ranges_key(tmp_path: Path) -> None:
    """Missing 'code_ranges' key raises ValueError naming file."""
    missing_key = tmp_path / "no_ranges.json"
    missing_key.write_text('{"ranges": ["0:16"]}', encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_code_map(missing_key)
    assert str(missing_key) in str(excinfo.value)


def test_load_code_map_non_list(tmp_path: Path) -> None:
    """'code_ranges' not being a list raises ValueError naming file."""
    non_list = tmp_path / "str_ranges.json"
    non_list.write_text('{"code_ranges": "0:16"}', encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_code_map(non_list)
    assert str(non_list) in str(excinfo.value)


def test_load_code_map_empty_list(tmp_path: Path) -> None:
    """'code_ranges' being empty raises ValueError."""
    empty = tmp_path / "empty_ranges.json"
    empty.write_text('{"code_ranges": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_code_map(empty)


def test_load_code_map_invalid_item(tmp_path: Path) -> None:
    """Invalid item in 'code_ranges' raises ValueError."""
    bad_item = tmp_path / "bad_item.json"
    bad_item.write_text('{"code_ranges": [123]}', encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_code_map(bad_item)
    assert str(bad_item) in str(excinfo.value)


# CLI integration tests for --code-map option


def test_cli_code_map_mutex_both(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Passing both --code-range and --code-map exits with code 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    map_file = tmp_path / "ranges.json"
    map_file.write_text('{"code_ranges": ["0:32"]}', encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        main([
            str(bin_file),
            "--level",
            "0",
            "--seed",
            "42",
            "--out",
            str(tmp_path / "out"),
            "--code-range",
            "0:32",
            "--code-map",
            str(map_file),
        ])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert (
        "not allowed with argument" in captured.err
        or "usage:" in captured.err
        or "--code-map" in captured.err
    )


def test_cli_code_map_mutex_neither(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Passing neither --code-range nor --code-map exits with code 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)

    with pytest.raises(SystemExit) as excinfo:
        main([
            str(bin_file),
            "--level",
            "0",
            "--seed",
            "42",
            "--out",
            str(tmp_path / "out"),
        ])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert (
        "required" in captured.err.lower()
        or "usage:" in captured.err
    )


def test_cli_code_map_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing map file exits with code 2 and reports error."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    missing_map = tmp_path / "does_not_exist.json"
    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(missing_map),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert str(missing_map) in captured.err


def test_cli_code_map_not_a_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Directory passed as --code-map prints error and exits 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    map_dir = tmp_path / "map_dir"
    map_dir.mkdir()

    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(map_dir),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert str(map_dir) in captured.err


def test_cli_code_map_invalid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid JSON in code map file prints error and exits 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    map_file = tmp_path / "invalid.json"
    map_file.write_text("{ not json", encoding="utf-8")

    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(map_file),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert str(map_file) in captured.err


def test_cli_code_map_invalid_utf8(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid UTF-8 in code map file prints error and exits 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    map_file = tmp_path / "invalid_utf8.json"
    map_file.write_bytes(b"\x80\x81\xff")

    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(map_file),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert str(map_file) in captured.err


def test_cli_code_map_non_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Non-object JSON code map prints error and exits 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    map_file = tmp_path / "list.json"
    map_file.write_text('["0:16"]', encoding="utf-8")

    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(map_file),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert str(map_file) in captured.err


def test_cli_code_map_missing_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Code map missing 'code_ranges' key prints error and exits 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    map_file = tmp_path / "missing_key.json"
    map_file.write_text('{"ranges": ["0:16"]}', encoding="utf-8")

    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(map_file),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert str(map_file) in captured.err


def test_cli_code_map_non_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Code map with non-list 'code_ranges' prints error and exits 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    map_file = tmp_path / "not_a_list.json"
    map_file.write_text('{"code_ranges": "0:16"}', encoding="utf-8")

    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(map_file),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert str(map_file) in captured.err


def test_cli_code_map_bad_item(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Code map with invalid item in 'code_ranges' prints error and exits 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    map_file = tmp_path / "bad_item.json"
    map_file.write_text('{"code_ranges": [16]}', encoding="utf-8")

    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(map_file),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert str(map_file) in captured.err


def test_cli_code_map_empty_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Code map with empty 'code_ranges' list fails and exits 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    map_file = tmp_path / "empty.json"
    map_file.write_text('{"code_ranges": []}', encoding="utf-8")

    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(map_file),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert "code range" in captured.err.lower() or "empty" in captured.err.lower()


def test_cli_code_map_unaligned_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Code map with unaligned END fails validation and exits 2."""
    bin_file = tmp_path / "test.bin"
    bin_file.write_bytes(b"\x00" * 32)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")

    map_file = tmp_path / "unaligned.json"
    map_file.write_text('{"code_ranges": ["0:15"]}', encoding="utf-8")

    exit_code = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(tmp_path / "out"),
        "--code-map",
        str(map_file),
    ])
    assert exit_code == 2
    captured = capsys.readouterr()
    assert "align" in captured.err.lower() or "invalid" in captured.err.lower()


def test_cli_code_map_byte_identical_to_code_range(tmp_path: Path) -> None:
    """--code-map and equivalent --code-range produce byte-identical output."""
    compiler_env = os.environ.get("SLEIGH_COMPILER_PATH")
    if not compiler_env or not Path(compiler_env).is_file():
        pytest.skip("SLEIGH_COMPILER_PATH not set or compiler not found")

    # 16 standard RV32I addi instructions: addi x(i), x0, i
    words = [((i << 20) | (i << 7) | 0x13) for i in range(1, 17)]
    code = b"".join(w.to_bytes(4, "little") for w in words)
    data = b"Arbitrary trailing data" * 4
    bin_file = tmp_path / "input.bin"
    bin_file.write_bytes(code + data)

    out_range = tmp_path / "out_range"
    out_map = tmp_path / "out_map"

    map_file = tmp_path / "ranges.json"
    map_file.write_text(
        json.dumps({
            "code_ranges": ["0:64"],
            "extra_ignored": "should be ignored",
        }),
        encoding="utf-8",
    )

    exit_range = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(out_range),
        "--code-range",
        "0:64",
    ])
    assert exit_range == 0

    exit_map = main([
        str(bin_file),
        "--level",
        "0",
        "--seed",
        "42",
        "--out",
        str(out_map),
        "--code-map",
        str(map_file),
    ])
    assert exit_map == 0

    # Verify byte-identical outputs
    scrambled_range = (out_range / "blind" / "scrambled.bin").read_bytes()
    scrambled_map = (out_map / "blind" / "scrambled.bin").read_bytes()
    assert scrambled_range == scrambled_map

    mapping_range = (out_range / "truth" / "mapping.json").read_bytes()
    mapping_map = (out_map / "truth" / "mapping.json").read_bytes()
    assert mapping_range == mapping_map

    sla_range = (out_range / "truth" / "sleigh" / "scrambled.sla").read_bytes()
    sla_map = (out_map / "truth" / "sleigh" / "scrambled.sla").read_bytes()
    assert sla_range == sla_map
