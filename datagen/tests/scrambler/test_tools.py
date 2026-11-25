"""Tests for operator-side LLM tools in the RV32I/RV32IMC scrambler harness.

Covers:
- Error handling in call_tool for missing arguments, malformed JSON, invalid seeds,
  missing or invalid code ranges/maps, missing files, and non-empty output directories.
- End-to-end integration: selective scrambling of executable code in a mixed RV32IMC binary
  with untouched trailing data bytes and generation of hidden ground truth.
- Code map path support through call_tool with mutual exclusivity enforcement.
- Validation precedence: ensuring CLI code-range checks run before compiler invocation,
  and compiler execution errors return structured errors without Python tracebacks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from datagen.scrambler.cli import main, scramble_file
from datagen.scrambler.image import restore_image
from datagen.scrambler.mapping import mapping_from_json
from datagen.scrambler.tools import call_tool

# Valid mixed RV32IMC instructions (52 bytes) followed by 8 bytes of trailing data
VALID_MIXED_IMC_CODE = (
    b"\x93\x00\x00\x01"  # addi x1, x0, 16
    b"\x01\x00"          # c.nop
    b"\xfd\x54"          # c.li x9, -1
    b"\x13\x85\x14\x00"  # addi x10, x9, 1
    b"\xb3\x85\x90\x02"  # mul x11, x1, x9
    b"\xb3\x96\x14\x02"  # mulh x13, x9, x1
    b"\x33\xc6\x00\x02"  # div x12, x1, x0
    b"\x33\xe7\x04\x02"  # rem x14, x9, x0
    b"\x13\x01\x00\x04"  # addi x2, x0, 64
    b"\x85\x04"          # c.addi x9, 1
    b"\x86\x04"          # c.slli x9, 1
    b"\x26\xc0"          # c.swsp x9, 0(x2)
    b"\x82\x47"          # c.lwsp x15, 0(x2)
    b"\x63\x84\x07\x00"  # beq x15, x0, done
    b"\x6f\x00\x40\x00"  # jal x0, done
    b"\x73\x00\x10\x00"  # ebreak
)
VALID_DATA_BYTES = b"\xde\xad\xbe\xef\xca\xfe\xba\xbe"
VALID_BINARY_BYTES = VALID_MIXED_IMC_CODE + VALID_DATA_BYTES


def test_call_tool_error_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify error handling in call_tool across invalid tools, formats, and arguments."""
    # 1. Unknown tool
    res = call_tool("unknown_tool", {})
    assert "error" in res

    # 2. Bad JSON string
    res = call_tool("scramble_binary", "{not valid json")
    assert "error" in res

    # 3. Arguments not a dict or valid json object
    res = call_tool("scramble_binary", 123)  # type: ignore[arg-type]
    assert "error" in res

    res = call_tool("scramble_binary", [1, 2, 3])  # type: ignore[arg-type]
    assert "error" in res

    # 3b. RecursionError and TypeError in JSON loads
    monkeypatch.setattr(
        "json.loads", lambda _: (_ for _ in ()).throw(RecursionError("deep recursion"))
    )
    res = call_tool("scramble_binary", "{}")
    assert "error" in res

    monkeypatch.setattr(
        "json.loads", lambda _: (_ for _ in ()).throw(TypeError("type error"))
    )
    res = call_tool("scramble_binary", "{}")
    assert "error" in res
    monkeypatch.undo()

    # 4. Missing required args for scramble_binary
    res = call_tool("scramble_binary", {})
    assert "error" in res

    res = call_tool("scramble_binary", {"bin_path": "x"})
    assert "error" in res

    res = call_tool("scramble_binary", {"bin_path": "x", "seed": 42})
    assert "error" in res

    res = call_tool("scramble_binary", {"bin_path": "x", "seed": 42, "out_dir": "y"})
    assert "error" in res

    res = call_tool(
        "scramble_binary", {"bin_path": "x", "seed": 42, "out_dir": "y", "level": 0}
    )
    assert "error" in res

    # 5. Invalid seed (negative, bool, non-int)
    res = call_tool(
        "scramble_binary",
        {"bin_path": "x", "seed": -1, "out_dir": "y", "level": 0, "code_ranges": ["0:16"]},
    )
    assert "error" in res

    res = call_tool(
        "scramble_binary",
        {"bin_path": "x", "seed": True, "out_dir": "y", "level": 0, "code_ranges": ["0:16"]},
    )
    assert "error" in res

    # 5b. Invalid level (unsupported integer or boolean)
    res = call_tool(
        "scramble_binary",
        {"bin_path": "x", "seed": 42, "out_dir": "y", "level": 99, "code_ranges": ["0:16"]},
    )
    assert "error" in res

    res = call_tool(
        "scramble_binary",
        {"bin_path": "x", "seed": 42, "out_dir": "y", "level": 5, "code_ranges": ["0:16"]},
    )
    assert "error" in res

    res = call_tool(
        "scramble_binary",
        {"bin_path": "x", "seed": 42, "out_dir": "y", "level": True, "code_ranges": ["0:16"]},
    )
    assert "error" in res

    # 5c. Invalid randomize
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": "x",
            "seed": 42,
            "out_dir": "y",
            "level": 0,
            "randomize": "yes",
            "code_ranges": ["0:16"],
        },
    )
    assert "error" in res

    res = call_tool(
        "scramble_binary",
        {
            "bin_path": "x",
            "seed": 42,
            "out_dir": "y",
            "level": 0,
            "randomize": True,
            "code_ranges": ["0:16"],
        },
    )
    assert "error" in res

    res = call_tool(
        "scramble_binary",
        {
            "bin_path": "x",
            "seed": 42,
            "out_dir": "y",
            "level": 1,
            "randomize": True,
            "code_ranges": ["0:16"],
        },
    )
    assert "error" in res

    # 5d. Mutual exclusivity of code_ranges and code_map_path
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": "x",
            "seed": 42,
            "out_dir": "y",
            "level": 0,
            "code_ranges": ["0:16"],
            "code_map_path": "map.json",
        },
    )
    assert "error" in res

    # 6. Invalid code_ranges: not a list, empty list, or bad range items
    res = call_tool(
        "scramble_binary",
        {"bin_path": "x", "seed": 42, "out_dir": "y", "level": 0, "code_ranges": "0:16"},
    )
    assert "error" in res

    res = call_tool(
        "scramble_binary",
        {"bin_path": "x", "seed": 42, "out_dir": "y", "level": 0, "code_ranges": []},
    )
    assert "error" in res

    res = call_tool(
        "scramble_binary",
        {"bin_path": "x", "seed": 42, "out_dir": "y", "level": 0, "code_ranges": [7]},
    )
    assert "error" in res

    res = call_tool(
        "scramble_binary",
        {
            "bin_path": "x",
            "seed": 42,
            "out_dir": "y",
            "level": 0,
            "code_ranges": ["0:64", None],
        },
    )
    assert "error" in res

    # 6b. Invalid code_map_path
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": "x",
            "seed": 42,
            "out_dir": "y",
            "level": 0,
            "code_map_path": str(tmp_path / "nonexistent_map.json"),
        },
    )
    assert "error" in res

    fake_bin = tmp_path / "fake.bin"
    fake_bin.write_bytes(VALID_BINARY_BYTES)
    out_dir_err = tmp_path / "out_err"

    dummy_compiler = tmp_path / "dummy_sleigh"
    dummy_compiler.touch()
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", str(dummy_compiler))

    # Bad range: unaligned start (odd boundary)
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": str(fake_bin),
            "seed": 42,
            "out_dir": str(out_dir_err),
            "level": 0,
            "code_ranges": ["1:8"],
        },
    )
    assert "error" in res

    # Bad range: unaligned end (odd boundary)
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": str(fake_bin),
            "seed": 42,
            "out_dir": str(out_dir_err),
            "level": 0,
            "code_ranges": ["0:7"],
        },
    )
    assert "error" in res

    # 7. Missing binary file
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": str(tmp_path / "nonexistent.bin"),
            "seed": 42,
            "out_dir": str(out_dir_err),
            "level": 0,
            "code_ranges": ["0:16"],
        },
    )
    assert "error" in res

    # 8. Non-empty out_dir
    non_empty_dir = tmp_path / "non_empty"
    non_empty_dir.mkdir()
    (non_empty_dir / "file.txt").write_text("hello", encoding="utf-8")
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": str(fake_bin),
            "seed": 42,
            "out_dir": str(non_empty_dir),
            "level": 0,
            "code_ranges": ["0:16"],
        },
    )
    assert "error" in res

    # 9. Missing SLEIGH_COMPILER_PATH environment variable
    monkeypatch.delenv("SLEIGH_COMPILER_PATH", raising=False)
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": str(fake_bin),
            "seed": 42,
            "out_dir": str(tmp_path / "out_unset_compiler"),
            "level": 0,
            "code_ranges": ["0:16"],
        },
    )
    assert "error" in res


def test_call_tool_end_to_end(tmp_path: Path):
    """Test full scramble_binary tool call on a valid mixed RV32IMC binary with code and data."""
    compiler_env = os.environ.get("SLEIGH_COMPILER_PATH")
    if not compiler_env or not Path(compiler_env).is_file():
        pytest.skip("SLEIGH_COMPILER_PATH not set or compiler not found")

    bin_bytes = VALID_BINARY_BYTES
    bin_file = tmp_path / "program.bin"
    bin_file.write_bytes(bin_bytes)

    out_dir = tmp_path / "scramble_out"
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": str(bin_file),
            "seed": 42,
            "out_dir": str(out_dir),
            "level": 0,
            "code_ranges": ["0:52"],
        },
    )

    assert "error" not in res
    assert "blind" in res
    assert "truth" in res
    assert "input" in res
    assert "output" in res

    # Information hiding boundary: operator tool does not expose mapping internals to blind callers
    assert "units" not in res
    assert "mapping" not in res
    assert "formats" not in res
    assert "dispatch" not in res

    blind_bin = Path(res["blind"])
    assert blind_bin.is_file()
    assert (Path(res["truth"]) / "mapping.json").is_file()
    assert (Path(res["truth"]) / "sleigh" / "scrambled.sla").is_file()

    scrambled_data = blind_bin.read_bytes()
    assert len(scrambled_data) == len(bin_bytes)
    assert scrambled_data[:52] != bin_bytes[:52]
    assert scrambled_data[52:] == bin_bytes[52:]


def test_call_tool_code_map_path(tmp_path: Path):
    """Test scramble_binary tool invocation using code_map_path sidecar."""
    compiler_env = os.environ.get("SLEIGH_COMPILER_PATH")
    if not compiler_env or not Path(compiler_env).is_file():
        pytest.skip("SLEIGH_COMPILER_PATH not set or compiler not found")

    bin_file = tmp_path / "mapped_prog.bin"
    bin_file.write_bytes(VALID_BINARY_BYTES)

    sidecar = tmp_path / "mapped_prog.ranges.json"
    sidecar.write_text(
        json.dumps({"code_ranges": ["0x0:0x34"], "base_address": 4096}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "mapped_out"
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": str(bin_file),
            "seed": 77,
            "out_dir": str(out_dir),
            "level": 0,
            "code_map_path": str(sidecar),
        },
    )

    assert "error" not in res
    blind_bin = Path(res["blind"])
    assert blind_bin.is_file()
    scrambled = blind_bin.read_bytes()
    assert len(scrambled) == len(VALID_BINARY_BYTES)
    assert scrambled[:52] != VALID_BINARY_BYTES[:52]
    assert scrambled[52:] == VALID_BINARY_BYTES[52:]


def test_cli_compiler_and_range_check_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """Test CLI option validation precedence and compiler execution error reporting."""
    bin_file = tmp_path / "valid.bin"
    bin_file.write_bytes(VALID_BINARY_BYTES)

    # 1. SLEIGH_COMPILER_PATH=/nonexistent + bad --code-range -> exit 2 with range error
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/nonexistent_compiler_path")
    out_dir_1 = tmp_path / "out_range"
    exit_code = main([
        str(bin_file),
        "--seed",
        "42",
        "--level",
        "0",
        "--out",
        str(out_dir_1),
        "--code-range",
        "1:8",
    ])
    assert exit_code == 2

    # 2. SLEIGH_COMPILER_PATH=/nonexistent + valid input -> exit 1 on stderr, no traceback
    out_dir_2 = tmp_path / "out_exec"
    exit_code = main([
        str(bin_file),
        "--seed",
        "42",
        "--level",
        "0",
        "--out",
        str(out_dir_2),
        "--code-range",
        "0:52",
    ])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err

    # 3. Tool call returns {"error": ...} without traceback
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": str(bin_file),
            "seed": 42,
            "out_dir": str(tmp_path / "out_tool"),
            "level": 0,
            "code_ranges": ["0:52"],
        },
    )
    assert "error" in res


@pytest.mark.parametrize("artifact", ["missing", "empty"])
@pytest.mark.parametrize("existing_output", [False, True])
def test_call_tool_compiler_success_without_sla_is_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artifact: str, existing_output: bool
):
    """A zero compiler exit status cannot publish missing or empty compiled output."""
    compiler = tmp_path / "incomplete_sleigh"
    script = "#!/bin/sh\n"
    if artifact == "empty":
        script += ': > "$4"\n'
    compiler.write_text(script + "exit 0\n", encoding="utf-8")
    compiler.chmod(0o755)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", str(compiler))
    binary = tmp_path / "program.bin"
    binary.write_bytes(VALID_BINARY_BYTES)
    out_dir = tmp_path / "out"
    if existing_output:
        out_dir.mkdir()

    result = call_tool("scramble_binary", {
        "bin_path": str(binary), "seed": 42, "out_dir": str(out_dir),
        "level": 0, "code_ranges": ["0:52"],
    })

    assert "error" in result
    if existing_output:
        assert out_dir.is_dir()
        assert list(out_dir.iterdir()) == []
    else:
        assert not out_dir.exists()
    assert list(tmp_path.glob(".out.staging-*")) == []


@pytest.mark.parametrize("seed,expected_parcel_endian", [(0, "little"), (1, "big")])
def test_call_tool_level1_end_to_end(tmp_path: Path, seed: int, expected_parcel_endian: str):
    """Test scramble_binary tool call with level 1 for little and big parcel seeds."""
    compiler_env = os.environ.get("SLEIGH_COMPILER_PATH")
    if not compiler_env or not Path(compiler_env).is_file():
        pytest.skip("SLEIGH_COMPILER_PATH not set or compiler not found")

    bin_bytes = VALID_BINARY_BYTES
    bin_file = tmp_path / f"prog_lvl1_{seed}.bin"
    bin_file.write_bytes(bin_bytes)

    out_dir = tmp_path / f"tool_out_{seed}"
    res = call_tool(
        "scramble_binary",
        {
            "bin_path": str(bin_file),
            "seed": seed,
            "out_dir": str(out_dir),
            "level": 1,
            "code_ranges": ["0:52"],
        },
    )

    assert "error" not in res
    assert "blind" in res
    assert "truth" in res

    blind_bin = Path(res["blind"])
    truth_dir = Path(res["truth"])
    assert blind_bin.is_file()
    assert (truth_dir / "mapping.json").is_file()
    assert (truth_dir / "sleigh" / "scrambled.sla").is_file()

    scrambled_data = blind_bin.read_bytes()
    assert len(scrambled_data) == len(bin_bytes)
    assert scrambled_data[:52] != bin_bytes[:52]
    assert scrambled_data[52:] == bin_bytes[52:]

    mapping_doc = json.loads((truth_dir / "mapping.json").read_text(encoding="utf-8"))
    assert mapping_doc["level"] == 1
    assert mapping_doc["randomize"] is False
    assert mapping_doc["parcel_endian"] == expected_parcel_endian

    mapping_obj = mapping_from_json((truth_dir / "mapping.json").read_text(encoding="utf-8"))
    restored = restore_image(scrambled_data, mapping_obj, mapping_doc["image"])
    assert restored == bin_bytes


@pytest.mark.parametrize("level", [1, 2, 3, 4])
@pytest.mark.parametrize("seed,expected_parcel_endian", [(0, "little"), (1, "big")])
def test_scramble_file_api_and_cli_level1_and_level2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], level: int, seed: int, expected_parcel_endian: str
):
    """Single-file API and CLI invert every nonrandom tier in both parcel orders."""
    compiler_env = os.environ.get("SLEIGH_COMPILER_PATH")
    if not compiler_env or not Path(compiler_env).is_file():
        pytest.skip("SLEIGH_COMPILER_PATH not set or compiler not found")

    bin_bytes = VALID_BINARY_BYTES
    bin_file = tmp_path / f"cli_bin_{seed}.bin"
    bin_file.write_bytes(bin_bytes)

    # 1. Programmatic API
    api_out = tmp_path / f"api_out_{seed}"
    res = scramble_file(
        bin_path=bin_file,
        seed=seed,
        out_dir=api_out,
        level=level,
        code_range_specs=["0:52"],
    )
    assert Path(res["blind"]).is_file()
    map_doc = json.loads((Path(res["truth"]) / "mapping.json").read_text(encoding="utf-8"))
    assert map_doc["level"] == level
    assert map_doc["parcel_endian"] == expected_parcel_endian
    restored = restore_image(
        Path(res["blind"]).read_bytes(),
        mapping_from_json((Path(res["truth"]) / "mapping.json").read_text(encoding="utf-8")),
        map_doc["image"],
    )
    assert restored == bin_bytes

    # 2. CLI
    cli_out = tmp_path / f"cli_out_{seed}"
    rc = main([
        str(bin_file),
        "--seed",
        str(seed),
        "--level",
        str(level),
        "--out",
        str(cli_out),
        "--code-range",
        "0:52",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "blind:" in captured.out
    assert "truth:" in captured.out
    assert (cli_out / "blind" / "scrambled.bin").is_file()
    assert (cli_out / "truth" / "sleigh" / "scrambled.sla").is_file()

    # CLI rejects the unimplemented tier and randomized geometry.
    with pytest.raises(SystemExit) as bad_level:
        main([
            str(bin_file),
            "--seed",
            str(seed),
            "--level",
            "5",
            "--out",
            str(tmp_path / f"bad_lvl_{seed}"),
            "--code-range",
            "0:52",
        ])
    assert bad_level.value.code == 2
    assert not (tmp_path / f"bad_lvl_{seed}").exists()

    rc_bad_rand = main([
        str(bin_file),
        "--seed",
        str(seed),
        "--level",
        "1",
        "--randomize",
        "--out",
        str(tmp_path / f"bad_rand_{seed}"),
        "--code-range",
        "0:52",
    ])
    assert rc_bad_rand == 2

    # Programmatic rejection of unsupported requests.
    with pytest.raises(ValueError):
        scramble_file(
            bin_path=bin_file,
            seed=seed,
            out_dir=tmp_path / f"prog_err_lvl3_{seed}",
            level=5,
            code_range_specs=["0:52"],
        )
    with pytest.raises(ValueError):
        scramble_file(
            bin_path=bin_file,
            seed=seed,
            out_dir=tmp_path / f"prog_err_rand_{seed}",
            level=1,
            randomize=True,
            code_range_specs=["0:52"],
        )
