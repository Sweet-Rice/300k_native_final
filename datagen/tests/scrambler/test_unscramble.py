"""Tests for the RV32I/RV32IMC binary unscrambler command and library function.

Covers:
- unscramble_file restores original bytes for mixed code+data binaries.
- Output integrity verification (hash mismatch on scrambled input halts before decoding).
- Input integrity verification (restored hash must match expected original hash).
- Rejection of existing destination files without overwriting (exclusive file creation).
- Missing input and mapping files exit 2 with helpful errors.
- Schema validation for ad-scrambler-mapping/2 format and required fields.
- Code range validation: odd boundaries, out-of-bounds, overlapping, empty, or non-int endpoints.
- load_mapping_ranges helper returns validated code ranges and full metadata dictionary.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from datagen.scrambler.image import CodeMap, analyze_image, transform_image
from datagen.scrambler.mapping import build_mapping, mapping_to_json
from datagen.scrambler.unscramble import load_mapping_ranges, main, unscramble_file


@pytest.fixture
def mixed_binary_setup(tmp_path: Path, source_encoder) -> dict[str, Path | bytes | list[str]]:
    """Create a mixed RV32IMC code+data binary and scramble it using the gate0 pipeline.

    Structure of the 56-byte binary:
      - 0..16: 16 bytes of valid mixed IMC instructions (code region 1)
      - 16..32: 16 bytes of static data
      - 32..48: 16 bytes of valid mixed IMC instructions (code region 2)
      - 48..56: 8 bytes of static data
    """
    encode_source = source_encoder
    code1 = (
        encode_source("addi", rd=1, rs1=0, imm=16)
        + encode_source("c.nop")
        + encode_source("c.li", rd=9, imm=-1)
        + encode_source("mul", rd=11, rs1=1, rs2=9)
        + encode_source("c.addi", rd=9, imm=1)
        + encode_source("c.slli", rd=9, shamt=1)
    )
    code2 = (
        encode_source("addi", rd=2, rs1=0, imm=64)
        + encode_source("c.swsp", rs2=9, imm=0)
        + encode_source("c.lwsp", rd=15, imm=0)
        + encode_source("div", rd=12, rs1=1, rs2=0)
        + encode_source("rem", rd=14, rs1=9, rs2=0)
    )
    assert len(code1) == 16
    data1 = b"STATIC_DATA_1234"
    assert len(data1) == 16
    assert len(code2) == 16
    data2 = b"EXTRA_D!"
    assert len(data2) == 8

    original_bytes = code1 + data1 + code2 + data2
    assert len(original_bytes) == 56

    bin_path = tmp_path / "mixed.bin"
    bin_path.write_bytes(original_bytes)

    code_map = CodeMap(code_ranges=((0, 16), (32, 48)))
    analysis = analyze_image(original_bytes, code_map, level=0)
    mapping = build_mapping(seed=42, level=0, randomize=False, used_registers=analysis.used_registers)
    result = transform_image(original_bytes, mapping, code_map)
    scrambled_bytes = result.data

    scramble_out = tmp_path / "scramble_run"
    blind_dir = scramble_out / "blind"
    blind_dir.mkdir(parents=True, exist_ok=True)
    scrambled_bin = blind_dir / "scrambled.bin"
    scrambled_bin.write_bytes(scrambled_bytes)

    input_info = {
        "sha256": hashlib.sha256(original_bytes).hexdigest(),
        "size": len(original_bytes),
    }
    output_info = {
        "sha256": hashlib.sha256(scrambled_bytes).hexdigest(),
        "size": len(scrambled_bytes),
    }
    mapping_content = mapping_to_json(
        mapping,
        input_info=input_info,
        output_info=output_info,
        code_ranges=result.code_ranges,
        input_code_ranges=result.input_code_ranges,
        image=result.image,
    )
    truth_dir = scramble_out / "truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    mapping_json = truth_dir / "mapping.json"
    mapping_json.write_text(mapping_content, encoding="utf-8")

    # Verify that code regions were scrambled while data regions remained unchanged.
    assert scrambled_bytes[:16] != code1
    assert scrambled_bytes[16:32] == data1
    assert scrambled_bytes[32:48] != code2
    assert scrambled_bytes[48:56] == data2

    return {
        "original_bytes": original_bytes,
        "original_bin": bin_path,
        "scrambled_bin": scrambled_bin,
        "mapping_json": mapping_json,
        "out_dir": scramble_out,
    }


def test_round_trip_restores_original_bytes(
    tmp_path: Path, mixed_binary_setup: dict[str, Path | bytes | list[str]]
) -> None:
    """unscramble_file restores exact original bytes for a mixed code+data binary."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]
    original_bytes: bytes = mixed_binary_setup["original_bytes"]  # type: ignore[assignment]

    restored_out = tmp_path / "restored.bin"
    res = unscramble_file(scrambled_bin, mapping_json, restored_out)

    assert restored_out.is_file()
    assert restored_out.read_bytes() == original_bytes
    assert res["restored"] == str(restored_out)
    assert res["sha256"] == hashlib.sha256(original_bytes).hexdigest()
    assert res["size"] == len(original_bytes)
    assert res["code_ranges"] == [[0, 16], [32, 48]]


def test_cli_main_restores_original_bytes(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI restores the exact original bytes and exits successfully."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]
    original_bytes: bytes = mixed_binary_setup["original_bytes"]  # type: ignore[assignment]

    restored_out = tmp_path / "cli_restored.bin"
    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(mapping_json),
        "--out",
        str(restored_out),
    ])

    assert exit_code == 0
    assert restored_out.read_bytes() == original_bytes


def test_hash_mismatch_input_rejected(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI rejects corrupted scrambled binary with exit 2, writing nothing."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    corrupted_bin = tmp_path / "corrupted.bin"
    scrambled_data = bytearray(scrambled_bin.read_bytes())
    scrambled_data[0] ^= 0xFF
    corrupted_bin.write_bytes(scrambled_data)

    out_file = tmp_path / "out.bin"
    exit_code = main([
        str(corrupted_bin),
        "--mapping",
        str(mapping_json),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_existing_out_rejected(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI rejects existing --out destination with exit 2 without overwriting."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    existing_out = tmp_path / "already_exists.bin"
    sentinel_content = b"DO_NOT_OVERWRITE_ME"
    existing_out.write_bytes(sentinel_content)

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(mapping_json),
        "--out",
        str(existing_out),
    ])

    assert exit_code == 2
    assert existing_out.read_bytes() == sentinel_content


def test_missing_scrambled_file(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 when scrambled binary path does not exist."""
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]
    missing_bin = tmp_path / "nonexistent.bin"
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(missing_bin),
        "--mapping",
        str(mapping_json),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_missing_mapping_file(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 when mapping file path does not exist."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    missing_mapping = tmp_path / "nonexistent.json"
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(missing_mapping),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_malformed_mapping_format(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 when mapping JSON has unsupported format string."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    raw_mapping = json.loads(mapping_json.read_text(encoding="utf-8"))
    raw_mapping["format"] = "ad-scrambler-mapping/999"

    bad_mapping = tmp_path / "bad_format.json"
    bad_mapping.write_text(json.dumps(raw_mapping), encoding="utf-8")
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(bad_mapping),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_malformed_json_syntax(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 when mapping file contains invalid JSON syntax."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    bad_json = tmp_path / "bad_syntax.json"
    bad_json.write_text("{ incomplete json ...", encoding="utf-8")
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(bad_json),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_internal_consistency_failure_exits_1(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 1 and writes nothing if restored binary does not match input hash."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    raw_mapping = json.loads(mapping_json.read_text(encoding="utf-8"))
    # Tamper with the expected input hash.
    raw_mapping["input"]["sha256"] = "0" * 64

    tampered_mapping = tmp_path / "tampered_input_hash.json"
    tampered_mapping.write_text(json.dumps(raw_mapping), encoding="utf-8")
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(tampered_mapping),
        "--out",
        str(out_file),
    ])

    assert exit_code == 1
    assert not out_file.exists()


def test_malformed_mapping_missing_required_field(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 when mapping JSON omits required top-level fields."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    for field in ("seed", "level", "image", "input_code_ranges"):
        raw_mapping = json.loads(mapping_json.read_text(encoding="utf-8"))
        del raw_mapping[field]

        bad_mapping = tmp_path / f"missing_{field}.json"
        bad_mapping.write_text(json.dumps(raw_mapping), encoding="utf-8")
        out_file = tmp_path / f"out_{field}.bin"

        exit_code = main([
            str(scrambled_bin),
            "--mapping",
            str(bad_mapping),
            "--out",
            str(out_file),
        ])

        assert exit_code == 2
        assert not out_file.exists()


def test_code_ranges_null_endpoint_rejected(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 with error when code range endpoints contain null/non-int."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    raw_mapping = json.loads(mapping_json.read_text(encoding="utf-8"))
    raw_mapping["code_ranges"] = [[None, 16]]

    bad_mapping = tmp_path / "null_endpoint.json"
    bad_mapping.write_text(json.dumps(raw_mapping), encoding="utf-8")
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(bad_mapping),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_code_ranges_unaligned_rejected(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 when code range has unaligned (odd) endpoints."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    raw_mapping = json.loads(mapping_json.read_text(encoding="utf-8"))
    raw_mapping["code_ranges"] = [[1, 16]]

    bad_mapping = tmp_path / "unaligned_range.json"
    bad_mapping.write_text(json.dumps(raw_mapping), encoding="utf-8")
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(bad_mapping),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_code_ranges_out_of_bounds_rejected(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 when code range exceeds binary size."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    raw_mapping = json.loads(mapping_json.read_text(encoding="utf-8"))
    raw_mapping["code_ranges"] = [[0, 1000]]

    bad_mapping = tmp_path / "oob_range.json"
    bad_mapping.write_text(json.dumps(raw_mapping), encoding="utf-8")
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(bad_mapping),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_code_ranges_overlapping_rejected(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 when code ranges overlap."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    raw_mapping = json.loads(mapping_json.read_text(encoding="utf-8"))
    raw_mapping["code_ranges"] = [[0, 16], [8, 32]]

    bad_mapping = tmp_path / "overlap_range.json"
    bad_mapping.write_text(json.dumps(raw_mapping), encoding="utf-8")
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(bad_mapping),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_code_ranges_empty_rejected(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 when code ranges list is empty."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    raw_mapping = json.loads(mapping_json.read_text(encoding="utf-8"))
    raw_mapping["code_ranges"] = []

    bad_mapping = tmp_path / "empty_ranges.json"
    bad_mapping.write_text(json.dumps(raw_mapping), encoding="utf-8")
    out_file = tmp_path / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(bad_mapping),
        "--out",
        str(out_file),
    ])

    assert exit_code == 2
    assert not out_file.exists()


def test_dangling_symlink_out_rejected(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI rejects existing dangling symlink destination with exit 2 without writing."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    target_path = tmp_path / "nonexistent_target.bin"
    dangling_symlink = tmp_path / "dangling.bin"
    dangling_symlink.symlink_to(target_path)
    assert os.path.lexists(dangling_symlink)
    assert not dangling_symlink.exists()

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(mapping_json),
        "--out",
        str(dangling_symlink),
    ])

    assert exit_code == 2
    assert not target_path.exists()


def test_parent_is_file_out_rejected(
    tmp_path: Path,
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits 2 without traceback when --out parent directory is a regular file."""
    scrambled_bin: Path = mixed_binary_setup["scrambled_bin"]  # type: ignore[assignment]
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]

    parent_file = tmp_path / "parent_is_file"
    parent_file.write_bytes(b"I_AM_A_FILE")
    bad_out = parent_file / "out.bin"

    exit_code = main([
        str(scrambled_bin),
        "--mapping",
        str(mapping_json),
        "--out",
        str(bad_out),
    ])

    assert exit_code == 2
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err


def test_load_mapping_ranges_helper(
    mixed_binary_setup: dict[str, Path | bytes | list[str]],
    tmp_path: Path,
) -> None:
    """load_mapping_ranges successfully parses valid mapping and rejects invalid files."""
    mapping_json: Path = mixed_binary_setup["mapping_json"]  # type: ignore[assignment]
    original_bytes: bytes = mixed_binary_setup["original_bytes"]  # type: ignore[assignment]

    data, ranges = load_mapping_ranges(mapping_json, len(original_bytes))
    assert ranges == [(0, 16), (32, 48)]

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_mapping_ranges(tmp_path / "missing.json", len(original_bytes))

    # Range exceeding size raises ValueError prefixed with mapping path
    with pytest.raises(ValueError):
        load_mapping_ranges(mapping_json, 20)


@pytest.mark.parametrize("level", [1, 2, 3, 4])
@pytest.mark.parametrize("seed,expected_parcel_endian", [(0, "little"), (1, "big")])
def test_unscramble_level1_and_level2_round_trip(
    tmp_path: Path, source_encoder, level: int, seed: int, expected_parcel_endian: str
) -> None:
    """API and CLI restore exact bytes across nonrandom tiers and parcel orders."""
    encode_source = source_encoder
    code1 = (
        encode_source("addi", rd=1, rs1=0, imm=16)
        + encode_source("c.nop")
        + encode_source("c.li", rd=9, imm=-1)
        + encode_source("mul", rd=11, rs1=1, rs2=9)
        + encode_source("c.addi", rd=9, imm=1)
        + encode_source("c.slli", rd=9, shamt=1)
    )
    code2 = (
        encode_source("addi", rd=2, rs1=0, imm=64)
        + encode_source("c.swsp", rs2=9, imm=0)
        + encode_source("c.lwsp", rd=15, imm=0)
        + encode_source("div", rd=12, rs1=1, rs2=0)
        + encode_source("rem", rd=14, rs1=9, rs2=0)
    )
    data1 = b"STATIC_DATA_1234"
    data2 = b"EXTRA_D!"
    original_bytes = code1 + data1 + code2 + data2

    bin_path = tmp_path / f"mixed_lvl1_{seed}.bin"
    bin_path.write_bytes(original_bytes)

    code_map = CodeMap(code_ranges=((0, 16), (32, 48)))
    analysis = analyze_image(original_bytes, code_map, level=level)
    mapping = build_mapping(seed=seed, level=level, randomize=False, used_registers=analysis.used_registers)
    assert mapping.parcel_endian == expected_parcel_endian

    result = transform_image(original_bytes, mapping, code_map)
    scrambled_bytes = result.data
    assert scrambled_bytes[:16] != code1
    assert scrambled_bytes[16:32] == data1
    assert scrambled_bytes[32:48] != code2
    assert scrambled_bytes[48:56] == data2

    scrambled_bin = tmp_path / f"scrambled_lvl1_{seed}.bin"
    scrambled_bin.write_bytes(scrambled_bytes)

    input_info = {
        "sha256": hashlib.sha256(original_bytes).hexdigest(),
        "size": len(original_bytes),
    }
    output_info = {
        "sha256": hashlib.sha256(scrambled_bytes).hexdigest(),
        "size": len(scrambled_bytes),
    }
    mapping_content = mapping_to_json(
        mapping,
        input_info=input_info,
        output_info=output_info,
        code_ranges=result.code_ranges,
        input_code_ranges=result.input_code_ranges,
        image=result.image,
    )
    mapping_json = tmp_path / f"mapping_lvl1_{seed}.json"
    mapping_json.write_text(mapping_content, encoding="utf-8")

    # 1. Programmatic unscramble_file
    restored_api = tmp_path / f"restored_api_{seed}.bin"
    res = unscramble_file(scrambled_bin, mapping_json, restored_api)
    assert restored_api.is_file()
    assert restored_api.read_bytes() == original_bytes
    assert res["sha256"] == hashlib.sha256(original_bytes).hexdigest()
    assert res["code_ranges"] == [[0, 16], [32, 48]]

    # 2. CLI unscramble
    restored_cli = tmp_path / f"restored_cli_{seed}.bin"
    rc = main([
        str(scrambled_bin),
        "--mapping",
        str(mapping_json),
        "--out",
        str(restored_cli),
    ])
    assert rc == 0
    assert restored_cli.read_bytes() == original_bytes
