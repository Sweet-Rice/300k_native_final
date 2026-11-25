"""Tests for the RV32I/RV32IMC batch scrambler (harness.scrambler.batch).

Covers:
- Directory discovery: collecting direct *.bin files non-recursively.
- Input deduplication: resolving paths so identical files given multiple times are processed once.
- Determinism and equivalence: batch scrambling matches single scramble_file results.
- Single SLEIGH compilation: one shared language directory and compiled SLA for all binaries.
- Manifest provenance: source and output paths, sizes, and SHA-256 digests.
- Pre-validation atomicity: errors in any file halt execution before any output directory is created.
- Sidecar vs override: explicit --code-range overrides apply to all files and bypass sidecars.
- Error handling: missing inputs, negative seeds, unsupported level/randomize, non-empty out_dir,
  unset compiler, unreadable inputs, duplicate stems across folders, and compile failures.
- Cleanup: temporary staging directories are cleaned up on failure without touching the output path.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from harness.scrambler.batch import main, scramble_batch
from harness.scrambler.cli import scramble_file
from harness.scrambler.image import restore_image
from harness.scrambler.mapping import mapping_from_json
_REAL_SLEIGH = os.environ.get("SLEIGH_COMPILER_PATH")
_HAS_SLEIGH = bool(_REAL_SLEIGH and Path(_REAL_SLEIGH).is_file())

requires_sleigh = pytest.mark.skipif(
    not _HAS_SLEIGH,
    reason="Requires SLEIGH compiler executable (set SLEIGH_COMPILER_PATH)",
)


@pytest.fixture(autouse=True)
def _ensure_sleigh_env_for_validation(monkeypatch: pytest.MonkeyPatch):
    """Ensure tests that fail during argument validation pass compiler-check step."""
    if not os.environ.get("SLEIGH_COMPILER_PATH"):
        monkeypatch.setenv("SLEIGH_COMPILER_PATH", "/bin/true")




def _make_sample_binary(path: Path, code_len: int = 32, data_len: int = 16) -> bytes:
    """Create a test RV32IMC binary with deterministic instruction sequence followed by data."""
    stream = (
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
        b"\x63\x84\x07\x00"  # beq x15, x0, +8
        b"\x6f\x00\x80\x00"  # jal x0, +8
    )
    repeats = (code_len // len(stream)) + 1
    code = (stream * repeats)[:code_len]
    data = code + (b"\xde\xad\xbe\xef" * ((data_len + 3) // 4))[:data_len]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _make_sidecar(bin_path: Path, code_ranges: list[str]) -> Path:
    """Create a sidecar ranges JSON file for a given binary."""
    sidecar_path = bin_path.parent / f"{bin_path.stem}.ranges.json"
    sidecar_path.write_text(
        json.dumps({"code_ranges": code_ranges}, indent=2) + "\n",
        encoding="utf-8",
    )
    return sidecar_path


@requires_sleigh
def test_batch_directory_input_picks_up_only_bin_non_recursively(tmp_path: Path):
    """Directory input must collect only direct *.bin files non-recursively."""
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()

    bin_a = in_dir / "a.bin"
    bin_b = in_dir / "b.bin"
    _make_sample_binary(bin_a, 32)
    _make_sample_binary(bin_b, 32)
    _make_sidecar(bin_a, ["0x0:0x20"])
    _make_sidecar(bin_b, ["0x0:0x20"])

    # Non-.bin file in directory should be ignored
    (in_dir / "ignored.txt").write_text("not a binary", encoding="utf-8")

    # Subdirectory with .bin file should NOT be picked up non-recursively
    sub_dir = in_dir / "subdir"
    sub_dir.mkdir()
    sub_bin = sub_dir / "nested.bin"
    _make_sample_binary(sub_bin, 32)
    _make_sidecar(sub_bin, ["0x0:0x20"])

    out_dir = tmp_path / "out"
    manifest = scramble_batch(inputs=[in_dir], seed=42, out_dir=out_dir, level=0)

    blind_files = sorted(p.name for p in (out_dir / "blind").iterdir())
    assert blind_files == ["a.bin", "b.bin"]

    manifest_names = sorted(b["name"] for b in manifest["binaries"])
    assert manifest_names == ["a", "b"]


@requires_sleigh
def test_batch_mixed_file_and_directory_inputs_with_dedup(tmp_path: Path):
    """Mixed file and directory inputs must de-duplicate files by resolved path."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    bin1 = dir_a / "prog1.bin"
    bin2 = dir_a / "prog2.bin"
    bin3 = dir_b / "prog3.bin"

    _make_sample_binary(bin1, 32)
    _make_sample_binary(bin2, 32)
    _make_sample_binary(bin3, 32)

    _make_sidecar(bin1, ["0x0:0x20"])
    _make_sidecar(bin2, ["0x0:0x20"])
    _make_sidecar(bin3, ["0x0:0x20"])

    # Provide dir_a AND bin1 explicitly (duplicate of dir_a/prog1.bin)
    inputs = [dir_a, bin1, bin3]

    out_dir = tmp_path / "out"
    manifest = scramble_batch(inputs=inputs, seed=12, out_dir=out_dir, level=0)

    manifest_names = sorted(b["name"] for b in manifest["binaries"])
    assert manifest_names == ["prog1", "prog2", "prog3"]
    assert (out_dir / "blind" / "prog1.bin").is_file()
    assert (out_dir / "blind" / "prog2.bin").is_file()
    assert (out_dir / "blind" / "prog3.bin").is_file()


@requires_sleigh
def test_batch_byte_identical_to_single_scramble_file(tmp_path: Path):
    """Batch scrambled binaries and mappings must be byte-identical to single scramble_file."""
    bin_alpha = tmp_path / "alpha.bin"
    bin_beta = tmp_path / "beta.bin"
    _make_sample_binary(bin_alpha, 48)
    _make_sample_binary(bin_beta, 48)
    _make_sidecar(bin_alpha, ["0x0:0x10", "0x18:0x30"])
    _make_sidecar(bin_beta, ["0x0:0x30"])

    seed = 77
    batch_out = tmp_path / "batch_out"
    scramble_batch(inputs=[bin_alpha, bin_beta], seed=seed, out_dir=batch_out, level=0)

    single_alpha = tmp_path / "single_alpha"
    scramble_file(
        bin_path=bin_alpha,
        seed=seed,
        out_dir=single_alpha,
        code_range_specs=["0x0:0x10", "0x18:0x30"],
        level=0,
    )

    single_beta = tmp_path / "single_beta"
    scramble_file(
        bin_path=bin_beta,
        seed=seed,
        out_dir=single_beta,
        code_range_specs=["0x0:0x30"],
        level=0,
    )

    # Compare alpha binary and mapping
    batch_alpha_bin = (batch_out / "blind" / "alpha.bin").read_bytes()
    single_alpha_bin = (single_alpha / "blind" / "scrambled.bin").read_bytes()
    assert batch_alpha_bin == single_alpha_bin

    batch_alpha_map = (batch_out / "truth" / "mappings" / "alpha.json").read_bytes()
    single_alpha_map = (single_alpha / "truth" / "mapping.json").read_bytes()
    assert batch_alpha_map == single_alpha_map

    # Compare beta binary and mapping
    batch_beta_bin = (batch_out / "blind" / "beta.bin").read_bytes()
    single_beta_bin = (single_beta / "blind" / "scrambled.bin").read_bytes()
    assert batch_beta_bin == single_beta_bin

    batch_beta_map = (batch_out / "truth" / "mappings" / "beta.json").read_bytes()
    single_beta_map = (single_beta / "truth" / "mapping.json").read_bytes()
    assert batch_beta_map == single_beta_map


@requires_sleigh
def test_batch_one_sleigh_dir(tmp_path: Path):
    """Truth directory must contain exactly one sleigh directory with compiled artifacts."""
    bin_p = tmp_path / "test.bin"
    _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x20"])

    out_dir = tmp_path / "out"
    scramble_batch(inputs=[bin_p], seed=3, out_dir=out_dir, level=0)

    truth_subdirs = sorted(p.name for p in (out_dir / "truth").iterdir() if p.is_dir())
    assert truth_subdirs == ["mappings", "sleigh"]

    sleigh_files = sorted(p.name for p in (out_dir / "truth" / "sleigh").iterdir())
    assert sleigh_files == [
        "scrambled.cspec",
        "scrambled.ldefs",
        "scrambled.pspec",
        "scrambled.sla",
        "scrambled.slaspec",
    ]


@requires_sleigh
def test_batch_manifest_provenance(tmp_path: Path):
    """Published manifest paths and digests identify the actual batch artifacts."""
    bin_p = tmp_path / "sample.bin"
    raw_data = _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x20"])

    seed = 99
    out_dir = tmp_path / "out"
    returned_manifest = scramble_batch(inputs=[bin_p], seed=seed, out_dir=out_dir, level=0)

    manifest_path = out_dir / "truth" / "manifest.json"
    assert manifest_path.is_file()
    disk_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert disk_manifest == returned_manifest

    binaries = disk_manifest["binaries"]
    assert len(binaries) == 1
    entry = binaries[0]

    assert entry["name"] == "sample"
    assert entry["source"] == str(bin_p)
    assert entry["blind"] == "blind/sample.bin"
    assert entry["mapping"] == "truth/mappings/sample.json"
    assert entry["code_ranges"] == [[0, 32]]

    # Check input checksum
    assert entry["input"]["sha256"] == hashlib.sha256(raw_data).hexdigest()
    assert entry["input"]["size"] == len(raw_data)

    # Check output checksum
    scrambled_data = (out_dir / "blind" / "sample.bin").read_bytes()
    assert entry["output"]["sha256"] == hashlib.sha256(scrambled_data).hexdigest()
    assert entry["output"]["size"] == len(scrambled_data)


def test_batch_missing_sidecar_exit_2_and_dir_not_created_or_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Missing sidecar map must exit 2, print helpful error, and leave output directory untouched."""
    bin_p = tmp_path / "nosidecar.bin"
    _make_sample_binary(bin_p, 32)

    # Case A: Output directory does not exist initially
    out_uncreated = tmp_path / "out_uncreated"
    rc = main([str(bin_p), "--seed", "1", "--level", "0", "--out", str(out_uncreated)])
    assert rc == 2
    assert not out_uncreated.exists()
    captured = capsys.readouterr()
    assert captured.err != ""

    # Case B: Output directory exists but is empty
    out_empty = tmp_path / "out_empty"
    out_empty.mkdir()
    rc = main([str(bin_p), "--seed", "1", "--level", "0", "--out", str(out_empty)])
    assert rc == 2
    assert list(out_empty.iterdir()) == []


def test_batch_duplicate_stems_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Inputs with duplicate stems across directories must exit 2 before any writes."""
    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    bin1 = dir1 / "dup.bin"
    bin2 = dir2 / "dup.bin"
    _make_sample_binary(bin1, 32)
    _make_sample_binary(bin2, 32)
    _make_sidecar(bin1, ["0x0:0x20"])
    _make_sidecar(bin2, ["0x0:0x20"])

    out_dir = tmp_path / "out"
    rc = main([str(bin1), str(bin2), "--seed", "1", "--level", "0", "--out", str(out_dir)])
    assert rc == 2
    assert not out_dir.exists()
    captured = capsys.readouterr()
    assert captured.err != ""


def test_batch_no_bin_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Empty input directory or set with no .bin files must exit 2."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / "notes.txt").write_text("no binaries here", encoding="utf-8")

    out_dir = tmp_path / "out"
    rc = main([str(empty_dir), "--seed", "1", "--level", "0", "--out", str(out_dir)])
    assert rc == 2
    assert not out_dir.exists()
    captured = capsys.readouterr()
    assert captured.err != ""


def test_batch_bad_range_in_one_file_exit_2_and_nothing_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Validation must be atomic: invalid range in any file halts before anything is written."""
    bin_good = tmp_path / "good.bin"
    bin_bad = tmp_path / "bad.bin"
    _make_sample_binary(bin_good, 32)
    _make_sample_binary(bin_bad, 32)
    _make_sidecar(bin_good, ["0x0:0x20"])
    # Unaligned range: START is odd
    _make_sidecar(bin_bad, ["0x1:0x20"])

    out_dir = tmp_path / "out"
    rc = main([str(bin_good), str(bin_bad), "--seed", "1", "--level", "0", "--out", str(out_dir)])
    assert rc == 2
    assert not out_dir.exists()
    captured = capsys.readouterr()
    assert captured.err != ""


@requires_sleigh
def test_batch_code_range_override_ignores_sidecars(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Explicit --code-range must apply to all files and bypass sidecars completely."""
    bin1 = tmp_path / "first.bin"
    bin2 = tmp_path / "second.bin"
    _make_sample_binary(bin1, 32)
    _make_sample_binary(bin2, 32)

    out_dir = tmp_path / "out"
    rc = main([
        str(bin1),
        str(bin2),
        "--seed",
        "50",
        "--level",
        "0",
        "--out",
        str(out_dir),
        "--code-range",
        "0x0:0x10",
        "--code-range",
        "0x10:0x20",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert f"blind: {out_dir / 'blind'}" in captured.out
    assert f"truth: {out_dir / 'truth'}" in captured.out
    assert "binaries: 2" in captured.out

    manifest = json.loads((out_dir / "truth" / "manifest.json").read_text(encoding="utf-8"))
    for b in manifest["binaries"]:
        assert b["code_ranges"] == [[0, 16], [16, 32]]


@requires_sleigh
def test_batch_determinism_two_runs_identical(tmp_path: Path):
    """Running batch scramble twice with identical seed and inputs must produce identical bytes."""
    bin1 = tmp_path / "det1.bin"
    bin2 = tmp_path / "det2.bin"
    _make_sample_binary(bin1, 32)
    _make_sample_binary(bin2, 48)
    _make_sidecar(bin1, ["0x0:0x20"])
    _make_sidecar(bin2, ["0x0:0x30"])

    seed = 88
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    scramble_batch(inputs=[bin1, bin2], seed=seed, out_dir=out1, level=0)
    scramble_batch(inputs=[bin1, bin2], seed=seed, out_dir=out2, level=0)

    files1 = sorted(p.relative_to(out1) for p in out1.rglob("*") if p.is_file())
    files2 = sorted(p.relative_to(out2) for p in out2.rglob("*") if p.is_file())
    assert files1 == files2

    for rel in files1:
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes(), f"Mismatch in {rel}"


def test_batch_missing_input_file_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Missing input file path must exit 2 with '<path> not found' error."""
    missing = tmp_path / "nonexistent.bin"
    rc = main([str(missing), "--seed", "1", "--level", "0", "--out", str(tmp_path / "out")])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.err != ""


def test_batch_negative_seed_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Negative seed must exit 2 with error."""
    bin_p = tmp_path / "sample.bin"
    _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x20"])

    rc = main([str(bin_p), "--seed", "-1", "--level", "0", "--out", str(tmp_path / "out")])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.err != ""


def test_batch_missing_or_invalid_level_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Missing or unsupported --level must exit 2."""
    bin_p = tmp_path / "sample.bin"
    _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x20"])

    # Missing level
    with pytest.raises(SystemExit) as exc_info:
        main([str(bin_p), "--seed", "1", "--out", str(tmp_path / "out")])
    assert exc_info.value.code == 2

    # Unsupported level (level 5+)
    with pytest.raises(SystemExit) as exc_info:
        main([str(bin_p), "--seed", "1", "--level", "5", "--out", str(tmp_path / "out")])
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info:
        main([str(bin_p), "--seed", "1", "--level", "-1", "--out", str(tmp_path / "out")])
    assert exc_info.value.code == 2

    # Programmatic rejection
    with pytest.raises(ValueError):
        scramble_batch(inputs=[bin_p], seed=1, out_dir=tmp_path / "out_p5", level=5)
    with pytest.raises(ValueError):
        scramble_batch(inputs=[bin_p], seed=1, out_dir=tmp_path / "out_p_neg", level=-1)


def test_batch_randomize_rejected_at_levels_0_and_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """CLI flag --randomize and programmatic randomize=True must be rejected at levels 0 and 1 with exit 2 / ValueError."""
    bin_p = tmp_path / "sample.bin"
    _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x20"])

    # Level 0 CLI
    rc0 = main([
        str(bin_p),
        "--seed",
        "1",
        "--level",
        "0",
        "--randomize",
        "--out",
        str(tmp_path / "out0"),
    ])
    assert rc0 == 2
    captured = capsys.readouterr()
    assert captured.err != ""

    # Level 1 CLI
    rc1 = main([
        str(bin_p),
        "--seed",
        "1",
        "--level",
        "1",
        "--randomize",
        "--out",
        str(tmp_path / "out1"),
    ])
    assert rc1 == 2
    captured = capsys.readouterr()
    assert captured.err != ""

    # Programmatic rejection
    with pytest.raises(ValueError):
        scramble_batch(inputs=[bin_p], seed=1, out_dir=tmp_path / "out_prog0", level=0, randomize=True)
    with pytest.raises(ValueError):
        scramble_batch(inputs=[bin_p], seed=1, out_dir=tmp_path / "out_prog1", level=1, randomize=True)

def test_batch_non_empty_dir_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Non-empty output directory must exit 2 with error."""
    bin_p = tmp_path / "sample.bin"
    _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x20"])

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "preexisting.txt").write_text("data", encoding="utf-8")

    rc = main([str(bin_p), "--seed", "1", "--level", "0", "--out", str(out_dir)])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.err != ""


def test_batch_unset_sleigh_compiler_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """Unset SLEIGH_COMPILER_PATH must exit 2 with configuration hint."""
    monkeypatch.delenv("SLEIGH_COMPILER_PATH", raising=False)

    bin_p = tmp_path / "sample.bin"
    _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x20"])

    rc = main([str(bin_p), "--seed", "1", "--level", "0", "--out", str(tmp_path / "out")])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.err != ""


@requires_sleigh
def test_batch_code_range_specs_empty_sequence_uses_sidecar(tmp_path: Path):
    """Empty code_range_specs sequence must behave like None and use sidecars."""
    bin_p = tmp_path / "sidecar_fallback.bin"
    _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x10", "0x10:0x20"])

    out_dir = tmp_path / "out"
    manifest = scramble_batch(
        inputs=[bin_p],
        seed=15,
        out_dir=out_dir,
        code_range_specs=[],
        level=0,
    )
    assert len(manifest["binaries"]) == 1
    assert manifest["binaries"][0]["code_ranges"] == [[0, 16], [16, 32]]


def test_batch_code_range_specs_empty_sequence_missing_sidecar_raises(
    tmp_path: Path,
):
    """Empty code_range_specs with missing sidecar must raise ValueError."""
    bin_p = tmp_path / "nosidecar.bin"
    _make_sample_binary(bin_p, 32)

    out_dir = tmp_path / "out"
    with pytest.raises(ValueError):
        scramble_batch(
            inputs=[bin_p],
            seed=15,
            out_dir=out_dir,
            code_range_specs=[],
            level=0,
        )


def test_batch_unreadable_input_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Unreadable binary input (PermissionError) must exit 2, print error, and write nothing."""
    bin_p = tmp_path / "unreadable.bin"
    _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x20"])

    out_dir = tmp_path / "out"
    bin_p.chmod(0)
    try:
        rc = main([str(bin_p), "--seed", "1", "--level", "0", "--out", str(out_dir)])
    finally:
        bin_p.chmod(0o644)

    assert rc == 2
    assert not out_dir.exists()
    captured = capsys.readouterr()
    assert captured.err != ""


@pytest.mark.parametrize("artifact", ["failure", "missing", "empty"])
def test_batch_compile_failure_leaves_dir_untouched_and_no_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    artifact: str,
):
    """Failed compilation or absent compiled output must never publish staged artifacts."""
    fake_compiler = tmp_path / "fake_sleigh.sh"
    script = "#!/bin/sh\n"
    if artifact == "empty":
        script += ': > "$4"\n'
    script += "exit 1\n" if artifact == "failure" else "exit 0\n"
    fake_compiler.write_text(script, encoding="utf-8")
    fake_compiler.chmod(0o755)
    monkeypatch.setenv("SLEIGH_COMPILER_PATH", str(fake_compiler))

    bin_p = tmp_path / "sample.bin"
    _make_sample_binary(bin_p, 32)
    _make_sidecar(bin_p, ["0x0:0x20"])

    # Case A: Output directory does not exist initially
    out_uncreated = tmp_path / "out_uncreated"
    rc = main([str(bin_p), "--seed", "42", "--level", "0", "--out", str(out_uncreated)])
    assert rc == 1
    assert not out_uncreated.exists()
    staging_dirs_a = [
        p
        for p in tmp_path.iterdir()
        if p.name.startswith(f".{out_uncreated.name}.staging-")
    ]
    assert staging_dirs_a == []
    captured = capsys.readouterr()
    assert captured.err != ""

    # Case B: Output directory exists but is empty
    out_empty = tmp_path / "out_empty"
    out_empty.mkdir()
    rc = main([str(bin_p), "--seed", "42", "--level", "0", "--out", str(out_empty)])
    assert rc == 1
    assert out_empty.exists()
    assert list(out_empty.iterdir()) == []
    staging_dirs_b = [
        p
        for p in tmp_path.iterdir()
        if p.name.startswith(f".{out_empty.name}.staging-")
    ]
    assert staging_dirs_b == []



@requires_sleigh
@pytest.mark.parametrize("level", [1, 2, 3, 4])
@pytest.mark.parametrize("seed,expected_parcel_endian", [(0, "little"), (1, "big")])
def test_batch_level1_and_level2_shared_mapping_and_per_binary_restore(
    tmp_path: Path, level: int, seed: int, expected_parcel_endian: str
):
    """Nonrandom tiers share one mapping, compile SLA once, and restore each binary."""
    bin_alpha = tmp_path / "alpha.bin"
    bin_beta = tmp_path / "beta.bin"
    orig_alpha = _make_sample_binary(bin_alpha, 32, 16)
    orig_beta = _make_sample_binary(bin_beta, 48, 16)
    _make_sidecar(bin_alpha, ["0x0:0x20"])
    _make_sidecar(bin_beta, ["0x0:0x30"])

    batch_out = tmp_path / f"batch_out_{seed}"
    manifest = scramble_batch(
        inputs=[bin_alpha, bin_beta],
        seed=seed,
        out_dir=batch_out,
        level=level,
    )

    assert manifest["level"] == level
    assert manifest["randomize"] is False
    assert manifest["seed"] == seed
    assert len(manifest["binaries"]) == 2

    sla_file = batch_out / "truth" / "sleigh" / "scrambled.sla"
    assert sla_file.is_file() and sla_file.stat().st_size > 0

    # Compare with single scramble_file equivalence
    single_alpha = tmp_path / f"single_alpha_{seed}"
    scramble_file(
        bin_path=bin_alpha,
        seed=seed,
        out_dir=single_alpha,
        code_range_specs=["0x0:0x20"],
        level=level,
    )
    batch_alpha_bin = (batch_out / "blind" / "alpha.bin").read_bytes()
    assert batch_alpha_bin == (single_alpha / "blind" / "scrambled.bin").read_bytes()
    batch_alpha_map_bytes = (batch_out / "truth" / "mappings" / "alpha.json").read_bytes()
    assert batch_alpha_map_bytes == (single_alpha / "truth" / "mapping.json").read_bytes()

    # Per-binary validation and restore
    for entry in manifest["binaries"]:
        stem = entry["name"]
        orig_data = orig_alpha if stem == "alpha" else orig_beta
        code_len = 32 if stem == "alpha" else 48
        scr_path = batch_out / entry["blind"]
        map_path = batch_out / entry["mapping"]
        assert scr_path.is_file()
        assert map_path.is_file()

        scr_data = scr_path.read_bytes()
        assert len(scr_data) == len(orig_data)
        # Code ranges scrambled, trailing data bytes untouched
        assert scr_data[:code_len] != orig_data[:code_len]
        assert scr_data[code_len:] == orig_data[code_len:]

        map_doc = json.loads(map_path.read_text(encoding="utf-8"))
        assert map_doc["level"] == level
        assert map_doc["randomize"] is False
        assert map_doc["parcel_endian"] == expected_parcel_endian

        mapping_obj = mapping_from_json(map_path.read_text(encoding="utf-8"))
        restored = restore_image(scr_data, mapping_obj, map_doc["image"])
        assert restored == orig_data


@requires_sleigh
@pytest.mark.parametrize("level", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", [0, 1])
def test_batch_cli_level1_and_level2_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], level: int, seed: int
):
    """CLI batch generation supports both parcel orders at every nonrandom tier."""
    bin_p = tmp_path / "sample.bin"
    _make_sample_binary(bin_p, 32, 16)
    _make_sidecar(bin_p, ["0x0:0x20"])
 
    out_dir = tmp_path / f"cli_out_{level}_{seed}"
    rc = main([
        str(bin_p),
        "--seed",
        str(seed),
        "--level",
        str(level),
        "--out",
        str(out_dir),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "blind:" in captured.out
    assert "truth:" in captured.out
    assert (out_dir / "blind" / "sample.bin").is_file()
    assert (out_dir / "truth" / "manifest.json").is_file()
    assert (out_dir / "truth" / "mappings" / "sample.json").is_file()
    assert (out_dir / "truth" / "sleigh" / "scrambled.sla").is_file()
