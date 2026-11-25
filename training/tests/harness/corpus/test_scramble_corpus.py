"""Tests for scripts/scramble_corpus.py (corpus -> one scrambled encoding per directory).

Test images are built in-test with ``harness.scrambler.encode_instruction`` and range-only
sidecars. The SLEIGH comparison runs only with ``SLEIGH_COMPILER_PATH`` set; the randomized
run on the relocation fixture runs only when the RISC-V toolchain is present.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from harness.scrambler import encode_instruction, mapping_from_json, restore_image, unscramble_file
from harness.scrambler.isa import FORMATS, INSTRUCTION_BY_ID

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "scramble_corpus.py"
TOOLCHAIN = ROOT / ".tools" / "xpack-riscv-none-elf-gcc-15.2.0-1" / "bin" / "riscv-none-elf-"
FIXTURE_BUILD = ROOT / "tests" / "harness" / "scrambler" / "fixtures" / "build.py"
_SLEIGH = os.environ.get("SLEIGH_COMPILER_PATH")
HAS_SLEIGH = bool(_SLEIGH and Path(_SLEIGH).is_file())
HAS_TOOLCHAIN = Path(f"{TOOLCHAIN}gcc").is_file()


def _load_script():
    sys.path.insert(0, str(SCRIPT.parent))  # lets --jobs workers re-import the module
    spec = importlib.util.spec_from_file_location("scramble_corpus", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["scramble_corpus"] = module
    spec.loader.exec_module(module)
    return module


sc = _load_script()


# --------------------------------------------------------------------------- helpers


def enc(spec_id: str, **operands: int) -> bytes:
    """Encode one source instruction; fixed fields from the spec, unnamed fields zero."""
    spec = INSTRUCTION_BY_ID[spec_id]
    values = {f.name: spec.fixed_values.get(f.name, operands.get(f.name, 0))
              for f in FORMATS[spec.format_id].fields}
    return encode_instruction(spec_id, values)


RV32I_CODE = b"".join([
    enc("addi", rd=1, rs1=0, imm=16),
    enc("add", rd=5, rs1=1, rs2=1),
    enc("sub", rd=6, rs1=5, rs2=1),
    enc("lw", rd=7, rs1=2, imm=8),
    enc("sw", rs1=2, rs2=7, imm=12),
    enc("beq", rs1=7, rs2=0, imm=8),
    enc("jal", rd=0, imm=-8),
])
RV32IMC_CODE = b"".join([
    enc("addi", rd=10, rs1=0, imm=3),
    enc("c.li", rd=9, imm=-1),
    enc("mul", rd=11, rs1=10, rs2=9),
    enc("c.addi", rd=9, imm=1),
    enc("c.mv", rd=12, rs2=9),
    enc("xor", rd=13, rs1=12, rs2=11),
    enc("c.nop"),
    enc("jal", rd=1, imm=-16),
])
CSR_READ = (0xC00 << 20 | 2 << 12 | 10 << 7 | 0x73).to_bytes(4, "little")  # csrrs a0, cycle, x0


def make_image(corpus: Path, stem: str, code: bytes, *, isa: str | None, variant: int = 0,
               group: str | None = None) -> None:
    """Write ``<stem>.bin`` (code then data) and a range-only sidecar with corpus metadata."""
    code = code * (2 + variant)
    data = bytes((variant * 7 + i) & 0xFF for i in range(24))
    corpus.mkdir(parents=True, exist_ok=True)
    (corpus / f"{stem}.bin").write_bytes(code + data)
    sidecar: dict = {"code_ranges": [f"0x0:{len(code):#x}"], "base_address": 0x1000}
    if isa is not None:
        sidecar["corpus"] = {"group": group or stem, "project": "test", "isa": isa, "opt": "O2",
                             "excluded_ranges": [], "regions": [], "randomize_ok": False,
                             "provenance": {}}
    (corpus / f"{stem}.ranges.json").write_text(json.dumps(sidecar, indent=2) + "\n")


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    d = tmp_path / "images"
    make_image(d, "alpha_imc", RV32IMC_CODE, isa="rv32imc", variant=0)
    make_image(d, "alpha_i", RV32I_CODE, isa="rv32i", variant=1, group="alpha_imc")
    make_image(d, "beta_imc", RV32IMC_CODE, isa="rv32imc", variant=2)
    make_image(d, "gamma_i", RV32I_CODE, isa="rv32i", variant=3)
    make_image(d, "untagged", RV32IMC_CODE, isa=None, variant=4)
    return d


def run(corpus: Path, out: Path, *extra: str) -> int:
    return sc.main(["--corpus", str(corpus), "--out", str(out), *extra])


def tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def index(out: Path) -> dict:
    return json.loads((out / "index.json").read_text())


# --------------------------------------------------------------------------- tests


def test_layout_and_index(corpus: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert run(corpus, out, "--seeds", "0:2", "--levels", "0,1,2,3,4", "--include-identity") == 0
    dirs = sorted(p.name for p in out.iterdir())
    expected = sorted(["identity", "index.json"] + [f"s{s}-l{lv}" for s in (0, 1) for lv in range(5)])
    assert dirs == expected
    stems = sorted(p.stem for p in corpus.glob("*.bin"))

    for s in (0, 1):
        for lv in range(5):
            d = out / f"s{s}-l{lv}"
            assert sorted(p.stem for p in (d / "blind").iterdir()) == stems
            assert sorted(p.stem for p in (d / "truth" / "mappings").iterdir()) == stems
            assert not (d / "truth" / "sleigh").exists()
            manifest = json.loads((d / "truth" / "manifest.json").read_text())
            assert set(manifest) == {"binaries", "format", "language_id", "level", "randomize", "seed"}
            assert manifest["format"] == "ad-scrambler-batch/2"
            assert (manifest["seed"], manifest["level"], manifest["randomize"]) == (s, lv, False)
            for b in manifest["binaries"]:
                assert set(b) == {"blind", "code_ranges", "input", "mapping", "name", "output", "source"}
                src = (corpus / f"{b['name']}.bin").read_bytes()
                assert b["input"]["sha256"] == hashlib.sha256(src).hexdigest()
                blind = (d / b["blind"]).read_bytes()
                assert len(blind) == len(src) and blind != src

    for stem in stems:
        assert (out / "identity/blind" / f"{stem}.bin").read_bytes() == (corpus / f"{stem}.bin").read_bytes()
        assert ((out / "identity/truth/ranges" / f"{stem}.ranges.json").read_bytes()
                == (corpus / f"{stem}.ranges.json").read_bytes())

    idx = index(out)
    assert idx["format"] == "ad-corpus-scrambled/1"
    assert idx["scrambler_rev"]
    hashes = sorted(hashlib.sha256((corpus / f"{s}.bin").read_bytes()).hexdigest() for s in stems)
    assert idx["corpus_sha256"] == hashlib.sha256("".join(h + "\n" for h in hashes).encode()).hexdigest()
    encs = {e["dir"]: e for e in idx["encodings"]}
    assert set(encs) == set(expected) - {"index.json"}
    assert encs["identity"] == {"dir": "identity", "seed": None, "scrambler_level": None,
                                "randomize": False, "level": "L0", "language_id": None, "images": stems}
    design = {0: "L1", 1: "L1", 2: "L2", 3: "L3", 4: "L4"}
    for lv in range(5):
        e = encs[f"s1-l{lv}"]
        manifest = json.loads((out / f"s1-l{lv}/truth/manifest.json").read_text())
        assert e == {"dir": f"s1-l{lv}", "seed": 1, "scrambler_level": lv, "randomize": False,
                     "level": design[lv], "language_id": manifest["language_id"], "images": stems}
    assert idx["encodings"][0]["dir"] == "identity"
    assert sorted(idx["images"]) == stems
    assert idx["images"]["untagged"]["corpus"] is None
    assert idx["images"]["alpha_i"]["corpus"]["isa"] == "rv32i"
    assert idx["images"]["alpha_i"]["size"] == (corpus / "alpha_i.bin").stat().st_size


def test_deterministic_and_jobs_independent(corpus: Path, tmp_path: Path) -> None:
    args = ("--seeds", "3:5", "--levels", "1,2,4", "--include-identity", "--images-per-seed", "3")
    a, b = tmp_path / "a", tmp_path / "b"
    assert run(corpus, a, *args) == 0
    assert run(corpus, b, *args, "--jobs", "3") == 0
    ta, tb = tree(a), tree(b)
    assert ta == tb
    assert len(ta) > 10


def test_round_trip(corpus: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert run(corpus, out, "--seeds", "7", "--levels", "0,1,2,3,4") == 0
    for lv in range(5):
        d = out / f"s7-l{lv}"
        for blind in sorted((d / "blind").iterdir()):
            mapping_path = d / "truth/mappings" / f"{blind.stem}.json"
            restored = tmp_path / f"r-{lv}-{blind.stem}.bin"
            unscramble_file(blind, mapping_path, restored)
            src = (corpus / blind.name).read_bytes()
            assert restored.read_bytes() == src
            doc = json.loads(mapping_path.read_text())
            mapping = mapping_from_json(mapping_path.read_text())
            assert restore_image(blind.read_bytes(), mapping, doc["image"]) == src


def test_images_per_seed(corpus: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert run(corpus, out, "--seeds", "0:6", "--levels", "1,3", "--images-per-seed", "2") == 0
    encs = index(out)["encodings"]
    subsets = {}
    for e in encs:
        assert len(e["images"]) == 2
        subsets.setdefault(e["seed"], set()).add(tuple(e["images"]))
    assert sorted(subsets) == list(range(6))
    assert all(len(v) == 1 for v in subsets.values()), "same subset for every level of a seed"
    assert len({next(iter(v)) for v in subsets.values()}) > 1, "subset varies across seeds"


def test_isa_filter(corpus: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert run(corpus, out, "--seeds", "0", "--levels", "2", "--isa", "rv32i", "--include-identity") == 0
    for e in index(out)["encodings"]:
        assert e["images"] == ["alpha_i", "gamma_i", "untagged"]
    assert sorted(p.stem for p in (out / "identity/blind").iterdir()) == ["alpha_i", "gamma_i", "untagged"]


def test_skip_existing_force_and_randomize_notes(corpus: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "out"
    assert run(corpus, out, "--seeds", "0", "--levels", "0,1", "--randomize", "both") == 0
    text = capsys.readouterr().out
    assert "level 0" in text and "s0-l1-r: no randomize-eligible" in text
    assert sorted(e["dir"] for e in index(out)["encodings"]) == ["s0-l0", "s0-l1"]

    marker = out / "s0-l1" / "marker"
    marker.write_text("x")
    assert run(corpus, out, "--seeds", "0", "--levels", "1", "--images-per-seed", "1") == 0
    text = capsys.readouterr().out
    assert "skip s0-l1" in text and "different image set" in text
    assert marker.exists()
    assert len(index(out)["encodings"][1]["images"]) == 5  # index reflects disk, not the request

    assert run(corpus, out, "--seeds", "0", "--levels", "1", "--images-per-seed", "1", "--force") == 0
    assert not marker.exists()
    encs = {e["dir"]: e for e in index(out)["encodings"]}
    assert len(encs["s0-l1"]["images"]) == 1 and len(encs["s0-l0"]["images"]) == 5
    assert not [p for p in out.iterdir() if p.name.startswith(".")]


def test_unsupported_instruction_fails_encoding_with_image_name(corpus: Path, tmp_path: Path, capsys) -> None:
    make_image(corpus, "zz_csr", RV32I_CODE[:8] + CSR_READ, isa="rv32i")
    out = tmp_path / "out"
    assert run(corpus, out, "--seeds", "0", "--levels", "2", "--include-identity") == 1
    err = capsys.readouterr().err
    assert "s0-l2" in err and "zz_csr" in err
    assert not (out / "s0-l2").exists()
    assert [e["dir"] for e in index(out)["encodings"]] == ["identity"]
    assert not [p for p in out.iterdir() if p.name.startswith(".")]
    # Excluding the bad image via --isa makes the encoding succeed.
    assert run(corpus, out, "--seeds", "0", "--levels", "2", "--isa", "rv32imc") == 0
    assert (out / "s0-l2/blind/beta_imc.bin").is_file()


def test_usage_errors(corpus: Path, tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "out"
    assert run(corpus, out, "--seeds", "5:5") == 2
    assert run(corpus, out, "--seeds", "0", "--levels", "9") == 2
    for p in corpus.glob("untagged.*"):
        p.unlink()  # an untagged image passes every --isa filter
    assert run(corpus, out, "--seeds", "0", "--isa", "rv64gc") == 2
    monkeypatch.delenv("SLEIGH_COMPILER_PATH", raising=False)
    assert run(corpus, out, "--seeds", "0", "--sleigh") == 2
    seed_file = tmp_path / "seeds.txt"
    seed_file.write_text("# seeds\n4\n2\n\n4\n")
    assert sc.parse_seeds(None, seed_file) == [2, 4]
    assert sc.parse_seeds("0:3,10", None) == [0, 1, 2, 10]


@pytest.mark.skipif(not HAS_SLEIGH, reason="SLEIGH_COMPILER_PATH unset or not a file")
def test_default_path_matches_scramble_batch(corpus: Path, tmp_path: Path) -> None:
    plain, sleigh = tmp_path / "plain", tmp_path / "sleigh"
    args = ("--seeds", "11", "--levels", "0,1,2,3,4")
    assert run(corpus, plain, *args) == 0
    assert run(corpus, sleigh, *args, "--sleigh", "--jobs", "2") == 0
    for lv in range(5):
        a, b = plain / f"s11-l{lv}", sleigh / f"s11-l{lv}"
        assert (b / "truth/sleigh/scrambled.sla").stat().st_size > 0
        ta = tree(a)
        tb = {k: v for k, v in tree(b).items() if not k.startswith("truth/sleigh/")}
        assert ta == tb  # blind bytes, mapping JSON and manifest identical
    ia, ib = index(plain), index(sleigh)
    assert ia == ib


@pytest.fixture(scope="module")
def relayout_corpus(tmp_path_factory) -> Path:
    if not HAS_TOOLCHAIN:
        pytest.skip(f"RISC-V toolchain not found at {TOOLCHAIN}gcc")
    build = tmp_path_factory.mktemp("relayout-build")
    subprocess.run([sys.executable, str(FIXTURE_BUILD), "--prefix", str(TOOLCHAIN), "--output", str(build)],
                   check=True, capture_output=True, cwd=ROOT)
    corpus = tmp_path_factory.mktemp("relayout-corpus")
    for name in ("relayout.bin", "relayout.ranges.json"):
        (corpus / name).write_bytes((build / name).read_bytes())
    return corpus


def test_randomized_fixture(relayout_corpus: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert run(relayout_corpus, out, "--seeds", "0:2", "--levels", "0,1,2,3,4", "--randomize", "both",
               "--jobs", "4") == 0
    encs = {e["dir"]: e for e in index(out)["encodings"]}
    expected = {f"s{s}-l{lv}" for s in (0, 1) for lv in range(5)}
    expected |= {f"s{s}-l{lv}-r" for s in (0, 1) for lv in range(1, 5)}
    assert set(encs) == expected
    src = (relayout_corpus / "relayout.bin").read_bytes()
    for name, e in encs.items():
        assert e["randomize"] == name.endswith("-r")
        d = out / name
        restored = tmp_path / f"{name}.bin"
        unscramble_file(d / "blind/relayout.bin", d / "truth/mappings/relayout.json", restored)
        assert restored.read_bytes() == src
    assert encs["s0-l2-r"]["language_id"] != encs["s0-l2"]["language_id"]
    assert index(out)["images"]["relayout"]["corpus"] is None
