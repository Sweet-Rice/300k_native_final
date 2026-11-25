"""Tests for the sleigh-disasm CLI and programmatic disassembler module.

Covers:
- Disassembly of scrambled binaries using truth SLEIGH languages and mapping files.
- Verification that instruction text matches reference disassembly and data gaps
  are reported as comment lines ('; data 0x...-0x...').
- Disassembly without mapping falls through all bytes.
- P-code flag (--pcode) includes indented P-code operations.
- Non-zero base address handling from mapping image.base_address and explicit base flag.
- Two-byte failed decode recovery across variable-length mixed RV32IMC streams.
- Error handling for missing files, invalid language definitions, missing/stale SLAs,
  malformed mappings, and unset GHIDRA_INSTALL_DIR.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import hashlib

import pytest

from datagen.scrambler.cli import scramble_file
from datagen.scrambler.disasm import disassemble, main
from datagen.scrambler.image import CodeMap, analyze_image, transform_image
from datagen.scrambler.mapping import build_mapping, mapping_to_json
from datagen.scrambler.sleigh import compile_sla

_REAL_SLEIGH = os.environ.get("SLEIGH_COMPILER_PATH")
_HAS_SLEIGH = bool(_REAL_SLEIGH and Path(_REAL_SLEIGH).is_file())
_HAS_GHIDRA = bool(os.environ.get("GHIDRA_INSTALL_DIR"))

requires_ghidra_and_compiler = pytest.mark.skipif(
    not (_HAS_GHIDRA and _HAS_SLEIGH),
    reason="Requires GHIDRA_INSTALL_DIR and real SLEIGH compiler",
)


@pytest.fixture(scope="module")
def reference_rv32(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile and prepare reference RV32I language directory."""
    if not (_HAS_GHIDRA and _HAS_SLEIGH):
        pytest.skip("Requires GHIDRA_INSTALL_DIR and real SLEIGH compiler")
    tmp_dir = tmp_path_factory.mktemp("ref_rv32")
    src_dir = Path("workspace/rv32")
    for name in ("rv32.slaspec", "rv32.ldefs", "rv32.pspec", "rv32.cspec"):
        (tmp_dir / name).write_bytes((src_dir / name).read_bytes())
    compiler = Path(os.environ["SLEIGH_COMPILER_PATH"])
    compile_sla(tmp_dir / "rv32.slaspec", tmp_dir / "rv32.sla", compiler)
    return tmp_dir


@pytest.fixture
def mixed_binary(tmp_path: Path, source_encoder) -> tuple[Path, list[str]]:
    """Build a mixed binary with 4 valid RV32I instructions followed by 16 bytes of data."""
    encode_source = source_encoder
    code_bytes = (
        encode_source("add", rd=1, rs1=2, rs2=3)
        + encode_source("addi", rd=4, rs1=5, imm=10)
        + encode_source("lui", rd=6, imm=0x12000)
        + encode_source("jal", rd=0, imm=8)
    )
    assert len(code_bytes) == 16
    data_bytes = b"\xde\xad\xbe\xef\xca\xfe\xba\xbe\x01\x02\x03\x04\x05\x06\x07\x08"
    full_bin = code_bytes + data_bytes
    bin_path = tmp_path / "mixed.bin"
    bin_path.write_bytes(full_bin)
    return bin_path, [f"0:{len(code_bytes)}"]


@pytest.fixture
def mixed_imc_binary(tmp_path: Path, source_encoder) -> tuple[Path, list[str]]:
    """Build a mixed RV32IMC binary with 16-bit and 32-bit instructions and data."""
    encode_source = source_encoder
    code_bytes = (
        encode_source("addi", rd=1, rs1=0, imm=16)
        + encode_source("c.nop")
        + encode_source("c.li", rd=9, imm=-1)
        + encode_source("mul", rd=11, rs1=1, rs2=9)
        + encode_source("addi", rd=2, rs1=0, imm=64)
        + encode_source("c.addi", rd=9, imm=1)
        + encode_source("c.slli", rd=9, shamt=1)
        + encode_source("c.swsp", rs2=9, imm=0)
        + encode_source("c.lwsp", rd=15, imm=0)
        + encode_source("div", rd=12, rs1=1, rs2=0)
        + encode_source("rem", rd=14, rs1=9, rs2=0)
    )
    assert len(code_bytes) == 32
    data_bytes = b"\xde\xad\xbe\xef\xca\xfe\xba\xbe\x01\x02\x03\x04\x05\x06\x07\x08"
    full_bin = code_bytes + data_bytes
    bin_path = tmp_path / "mixed_imc.bin"
    bin_path.write_bytes(full_bin)
    return bin_path, [f"0:{len(code_bytes)}"]


@requires_ghidra_and_compiler
def test_disasm_equivalence_and_data_gap(mixed_binary, reference_rv32, tmp_path):
    """Verify scrambled binary truth disassembly matches original binary reference disassembly."""
    bin_path, code_ranges = mixed_binary
    compiler = Path(os.environ["SLEIGH_COMPILER_PATH"])
    out_dir = tmp_path / "scramble_out"

    res = scramble_file(
        bin_path,
        seed=42,
        out_dir=out_dir,
        code_range_specs=code_ranges,
        compiler=compiler,
        level=0,
    )
    scrambled_bin = Path(res["blind"])
    truth_dir = Path(res["truth"])
    mapping_json = truth_dir / "mapping.json"
    truth_sleigh = truth_dir / "sleigh"

    # Disassemble scrambled binary with truth language and mapping
    scr_lines = disassemble(
        scrambled_bin,
        truth_sleigh,
        mapping_path=mapping_json,
    )

    # Disassemble original binary with reference language and mapping
    orig_lines = disassemble(
        bin_path,
        reference_rv32,
        mapping_path=mapping_json,
    )

    # Verify data gap is reported as exactly one '; data' line
    scr_data_lines = [l for l in scr_lines if l.startswith("; data")]
    assert len(scr_data_lines) == 1
    assert scr_data_lines[0] == "; data 0x10-0x20 (16 bytes)"

    # Verify decoded instruction text matches reference RV32I disassembly line for line
    scr_instr_lines = [l for l in scr_lines if not l.startswith("; data")]
    orig_instr_lines = [l for l in orig_lines if not l.startswith("; data")]
    assert len(scr_instr_lines) == 4
    assert len(orig_instr_lines) == 4

    for scr_line, orig_line in zip(scr_instr_lines, orig_instr_lines):
        # Line format: "{addr:08x}: {consumed.hex()}  {text}"
        scr_parts = scr_line.split("  ", 1)
        orig_parts = orig_line.split("  ", 1)
        assert len(scr_parts) == 2
        assert len(orig_parts) == 2
        assert scr_parts[0].split(":")[0] == orig_parts[0].split(":")[0]  # addresses match
        assert scr_parts[1] == orig_parts[1]  # instruction text matches exactly


@requires_ghidra_and_compiler
def test_disasm_mixed_imc_variable_length_and_nonzero_base(mixed_imc_binary, tmp_path):
    """Use the mapped base by default, while an explicit base takes precedence."""
    bin_path, _ = mixed_imc_binary
    compiler = Path(os.environ["SLEIGH_COMPILER_PATH"])
    res = scramble_file(
        bin_path,
        seed=100,
        out_dir=tmp_path / "scramble_imc",
        code_map=CodeMap(code_ranges=((0, 32),), base_address=0x1000),
        compiler=compiler,
        level=0,
    )
    scrambled_bin = Path(res["blind"])
    truth_dir = Path(res["truth"])
    raw = scrambled_bin.read_bytes()
    boundaries = (
        (0, 4, "addi"), (4, 2, "c.nop"), (6, 2, "c.li"),
        (8, 4, "mul"), (12, 4, "addi"), (16, 2, "c.addi"),
        (18, 2, "c.slli"), (20, 2, "c.swsp"), (22, 2, "c.lwsp"),
        (24, 4, "div"), (28, 4, "rem"),
    )
    for explicit_base, expected_base in ((None, 0x1000), (0x2000, 0x2000)):
        kwargs = {} if explicit_base is None else {"base": explicit_base}
        lines = disassemble(
            scrambled_bin, truth_dir / "sleigh",
            mapping_path=truth_dir / "mapping.json", **kwargs,
        )
        assert lines[-1] == (
            f"; data 0x{expected_base + 32:x}-0x{expected_base + 48:x} (16 bytes)"
        )
        assert len(lines) == len(boundaries) + 1
        for line, (offset, length, mnemonic) in zip(lines[:-1], boundaries):
            prefix, text = line.split("  ", 1)
            assert prefix == f"{expected_base + offset:08x}: {raw[offset:offset + length].hex()}"
            assert text.split()[0] == mnemonic


@requires_ghidra_and_compiler
@pytest.mark.parametrize("level", [1, 2, 3, 4])
@pytest.mark.parametrize("seed,expected_parcel_endian", [(0, "little"), (1, "big")])
def test_disasm_level1_and_level2_stream_with_mapping_and_nonzero_base(
    mixed_imc_binary, tmp_path, capsys, level: int, seed: int, expected_parcel_endian: str
):
    """Truth disassembly respects mapped base and both parcel orders at every tier."""
    bin_path, _ = mixed_imc_binary
    compiler = Path(os.environ["SLEIGH_COMPILER_PATH"])
    res = scramble_file(
        bin_path,
        seed=seed,
        out_dir=tmp_path / f"scramble_imc_lvl1_{seed}",
        code_map=CodeMap(code_ranges=((0, 32),), base_address=0x3000),
        compiler=compiler,
        level=level,
    )
    scrambled_bin = Path(res["blind"])
    truth_dir = Path(res["truth"])
    mapping_path = truth_dir / "mapping.json"
    mapping_doc = json.loads(mapping_path.read_text(encoding="utf-8"))
    assert mapping_doc["level"] == level
    assert mapping_doc["parcel_endian"] == expected_parcel_endian

    raw = scrambled_bin.read_bytes()
    boundaries = (
        (0, 4, "addi"), (4, 2, "c.nop"), (6, 2, "c.li"),
        (8, 4, "mul"), (12, 4, "addi"), (16, 2, "c.addi"),
        (18, 2, "c.slli"), (20, 2, "c.swsp"), (22, 2, "c.lwsp"),
        (24, 4, "div"), (28, 4, "rem"),
    )
    for explicit_base, expected_base in ((None, 0x3000), (0x5000, 0x5000)):
        kwargs = {} if explicit_base is None else {"base": explicit_base}
        lines = disassemble(
            scrambled_bin, truth_dir / "sleigh",
            mapping_path=mapping_path, **kwargs,
        )
        assert lines[-1] == (
            f"; data 0x{expected_base + 32:x}-0x{expected_base + 48:x} (16 bytes)"
        )
        assert len(lines) == len(boundaries) + 1
        for line, (offset, length, mnemonic) in zip(lines[:-1], boundaries):
            prefix, text = line.split("  ", 1)
            assert prefix == f"{expected_base + offset:08x}: {raw[offset:offset + length].hex()}"
            assert text.split()[0] == mnemonic

    # Verify CLI disasm works with --mapping and nonzero base
    rc = main([
        str(scrambled_bin),
        "--language", str(truth_dir / "sleigh"),
        "--mapping", str(mapping_path),
    ])
    assert rc == 0
    cli_out = capsys.readouterr().out
    assert "00003000:" in cli_out
    assert "; data 0x3020-0x3030 (16 bytes)" in cli_out

@requires_ghidra_and_compiler
def test_disasm_without_mapping(mixed_imc_binary, tmp_path):
    """Without a mapping every byte is consumed as code, including trailing data."""
    bin_path, code_ranges = mixed_imc_binary
    res = scramble_file(
        bin_path, seed=123, out_dir=tmp_path / "scramble_no_map",
        code_range_specs=code_ranges,
        compiler=Path(os.environ["SLEIGH_COMPILER_PATH"]), level=0,
    )
    scrambled_bin = Path(res["blind"])
    truth_dir = Path(res["truth"])
    # An odd final byte also exercises the final one-byte failed-decode recovery.
    raw = scrambled_bin.read_bytes() + b"\xff"
    unmarked_bin = tmp_path / "unmarked.bin"
    unmarked_bin.write_bytes(raw)
    lines = disassemble(unmarked_bin, truth_dir / "sleigh")
    cursor = 0
    consumed_code = []
    for line in lines:
        assert not line.startswith("; data")
        prefix, text = line.split("  ", 1)
        address, encoded = prefix.split(": ")
        consumed = bytes.fromhex(encoded)
        assert int(address, 16) == cursor
        assert consumed == raw[cursor:cursor + len(consumed)]
        if text == "(bad)":
            assert len(consumed) == min(2, len(raw) - cursor)
        else:
            assert len(consumed) in (2, 4)
        if cursor < 32:
            consumed_code.append((cursor, len(consumed)))
        cursor += len(consumed)
    assert cursor == len(raw)
    assert consumed_code == [
        (0, 4), (4, 2), (6, 2), (8, 4), (12, 4), (16, 2),
        (18, 2), (20, 2), (22, 2), (24, 4), (28, 4),
    ]
    assert lines[-1] == "00000030: ff  (bad)"

    mapped_lines = disassemble(
        scrambled_bin, truth_dir / "sleigh", mapping_path=truth_dir / "mapping.json",
    )
    assert mapped_lines[:-1] == lines[:len(consumed_code)]
    assert mapped_lines[-1] == "; data 0x20-0x30 (16 bytes)"


@requires_ghidra_and_compiler
def test_disasm_pcode_flag(mixed_binary, tmp_path):
    """Verify --pcode includes indented P-code operation lines."""
    bin_path, code_ranges = mixed_binary
    compiler = Path(os.environ["SLEIGH_COMPILER_PATH"])
    out_dir = tmp_path / "scramble_pcode"

    res = scramble_file(
        bin_path,
        seed=999,
        out_dir=out_dir,
        code_range_specs=code_ranges,
        compiler=compiler,
        level=0,
    )
    scrambled_bin = Path(res["blind"])
    truth_dir = Path(res["truth"])
    mapping_json = truth_dir / "mapping.json"
    truth_sleigh = truth_dir / "sleigh"

    lines = disassemble(
        scrambled_bin,
        truth_sleigh,
        mapping_path=mapping_json,
        pcode=True,
    )

    plain_lines = disassemble(scrambled_bin, truth_sleigh, mapping_path=mapping_json)
    assert [line for line in lines if not line.startswith("    ")] == plain_lines
    pcode_lines = [line for line in lines if line.startswith("    ")]
    assert any("INT_ADD" in line for line in pcode_lines)
    assert any("COPY" in line for line in pcode_lines)


def test_disasm_error_missing_bin(tmp_path, capsys):
    """Verify exit code 2 when binary file does not exist."""
    nonexistent = tmp_path / "missing.bin"
    lang_dir = tmp_path / "lang"
    lang_dir.mkdir()
    (lang_dir / "test.ldefs").write_text("<language_definitions/>")

    rc = main([str(nonexistent), "--language", str(lang_dir)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err != ""


def test_disasm_error_missing_ghidra_env(monkeypatch, tmp_path, capsys):
    """Verify exit code 2 when GHIDRA_INSTALL_DIR is not set."""
    monkeypatch.delenv("GHIDRA_INSTALL_DIR", raising=False)

    dummy_bin = tmp_path / "dummy.bin"
    dummy_bin.write_bytes(b"\x00" * 16)

    lang_dir = tmp_path / "lang"
    lang_dir.mkdir()
    (lang_dir / "test.ldefs").write_text("<language_definitions/>")
    (lang_dir / "test.sla").write_bytes(b"SLA")

    rc = main([str(dummy_bin), "--language", str(lang_dir)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err != ""


def test_disasm_error_no_ldefs(tmp_path, capsys):
    """Verify exit code 2 when language directory contains no .ldefs file."""
    dummy_bin = tmp_path / "dummy.bin"
    dummy_bin.write_bytes(b"\x00" * 16)

    empty_lang = tmp_path / "empty_lang"
    empty_lang.mkdir()

    rc = main([str(dummy_bin), "--language", str(empty_lang)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err != ""


def test_disasm_error_stale_sla(tmp_path, capsys):
    """Verify exit code 2 when .sla file is older than .slaspec."""
    dummy_bin = tmp_path / "dummy.bin"
    dummy_bin.write_bytes(b"\x00" * 16)

    lang_dir = tmp_path / "stale_lang"
    lang_dir.mkdir()
    (lang_dir / "test.ldefs").write_text('<language_definitions><language slafile="test.sla"/></language_definitions>')

    sla_path = lang_dir / "test.sla"
    slaspec_path = lang_dir / "test.slaspec"

    sla_path.write_bytes(b"OLD_SLA")
    slaspec_path.write_bytes(b"NEW_SLASPEC")

    # Ensure slaspec is newer than sla
    os.utime(sla_path, (1000, 1000))
    os.utime(slaspec_path, (2000, 2000))

    rc = main([str(dummy_bin), "--language", str(lang_dir)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err != ""


def test_disasm_error_missing_sla(tmp_path, capsys):
    """Verify exit code 2 when .sla file does not exist."""
    dummy_bin = tmp_path / "dummy.bin"
    dummy_bin.write_bytes(b"\x00" * 16)

    lang_dir = tmp_path / "no_sla_lang"
    lang_dir.mkdir()
    (lang_dir / "test.ldefs").write_text('<language_definitions><language slafile="test.sla"/></language_definitions>')
    (lang_dir / "test.slaspec").write_bytes(b"SLASPEC_WITHOUT_SLA")

    sla_path = lang_dir / "test.sla"
    slaspec_path = lang_dir / "test.slaspec"

    rc = main([str(dummy_bin), "--language", str(lang_dir)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err != ""


def test_disasm_error_multiple_ldefs(tmp_path, capsys):
    """Verify exit code 2 when language directory contains multiple .ldefs files."""
    dummy_bin = tmp_path / "dummy.bin"
    dummy_bin.write_bytes(b"\x00" * 16)

    multi_lang = tmp_path / "multi_lang"
    multi_lang.mkdir()
    (multi_lang / "a.ldefs").write_text("<language_definitions/>")
    (multi_lang / "b.ldefs").write_text("<language_definitions/>")

    rc = main([str(dummy_bin), "--language", str(multi_lang)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err != ""


def test_disasm_error_missing_mapping(tmp_path, capsys):
    """Verify exit code 2 when mapping file does not exist."""
    dummy_bin = tmp_path / "dummy.bin"
    dummy_bin.write_bytes(b"\x00" * 16)

    lang_dir = tmp_path / "valid_lang"
    lang_dir.mkdir()
    (lang_dir / "rv32.ldefs").write_text('<language_definitions><language slafile="rv32.sla"/></language_definitions>')
    (lang_dir / "rv32.sla").write_bytes(b"SLA")

    missing_map = tmp_path / "missing_mapping.json"
    rc = main([str(dummy_bin), "--language", str(lang_dir), "--mapping", str(missing_map)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err != ""


@pytest.mark.parametrize(
    "corruption",
    [
        "syntax",
        "format",
        "null",
        "unaligned",
        "bounds",
    ],
)
def test_disasm_error_malformed_mapping(mixed_binary, tmp_path, capsys, corruption):
    """Reject each corruption of an otherwise valid mapping before loading Ghidra."""
    binary, _ = mixed_binary
    source = binary.read_bytes()
    code_map = CodeMap(code_ranges=((0, 16),))
    analysis = analyze_image(source, code_map, level=0)
    mapping = build_mapping(seed=1, level=0, used_registers=analysis.used_registers)
    image = transform_image(source, mapping, code_map)
    metadata = json.loads(mapping_to_json(
        mapping,
        input_info={"size": len(source), "sha256": hashlib.sha256(source).hexdigest()},
        output_info={"size": len(image.data), "sha256": hashlib.sha256(image.data).hexdigest()},
        code_ranges=image.code_ranges,
        input_code_ranges=image.input_code_ranges,
        image=image.image,
    ))
    if corruption == "format":
        metadata["format"] = "bad"
    elif corruption == "null":
        metadata["code_ranges"] = [[None, 16]]
    elif corruption == "unaligned":
        metadata["code_ranges"] = [[1, 16]]
    elif corruption == "bounds":
        metadata["code_ranges"] = [[0, 1000]]
    bad_mapping = tmp_path / f"{corruption}.json"
    bad_mapping.write_text(
        "{ incomplete json" if corruption == "syntax" else json.dumps(metadata),
        encoding="utf-8",
    )

    lang_dir = tmp_path / "valid_lang"
    lang_dir.mkdir()
    (lang_dir / "rv32.ldefs").write_text(
        '<language_definitions><language slafile="rv32.sla"/></language_definitions>'
    )
    (lang_dir / "rv32.sla").write_bytes(b"SLA")
    rc = main([str(binary), "--language", str(lang_dir), "--mapping", str(bad_mapping)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err != ""
    assert "Traceback" not in captured.err


