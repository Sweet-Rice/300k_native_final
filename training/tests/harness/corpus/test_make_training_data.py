"""End-to-end tests of scripts/make_training_data.py over a hand-built scrambled tree.

The tree is written with the scrambler's public API (``encode_instruction``, ``analyze_image``,
``build_mapping``, ``transform_image``, ``mapping_to_json``) in the layout scramble_corpus.py
produces, so these tests do not depend on that script.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from harness.scrambler.image import CodeMap, analyze_image, load_code_map, transform_image
from harness.scrambler.isa import FORMATS, INSTRUCTIONS, decode_instruction, encode_instruction
from harness.scrambler.mapping import build_mapping, mapping_to_json

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "make_training_data.py"
BASE = 0x12000
DIRECT = {"B", "J", "CB_BRANCH", "CJ"}
DESIGN_LEVEL = {0: "L1", 1: "L1", 2: "L2", 3: "L3", 4: "L4"}


def _load_script():
    spec = importlib.util.spec_from_file_location("make_training_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # so a worker pool can pickle the script's functions by name
    spec.loader.exec_module(module)
    return module


mtd = _load_script()


# --------------------------------------------------------------------------- tree builder

def spec_values(spec, rng: random.Random) -> tuple[dict[str, int], bytes]:
    """Random legal operands; PC-relative immediates are 0 (self-targets need no relocation)."""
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
        if spec.format_id in DIRECT or spec.spec_id == "auipc":
            values["imm"] = 0
        try:
            data = encode_instruction(spec.spec_id, values)
        except ValueError:
            continue
        if decode_instruction(data, 0, len(data)).spec_id == spec.spec_id:
            return values, data
    raise AssertionError(f"no operands found for {spec.spec_id}")


def make_image(seed: int, reps: int = 2, data_bytes: int = 64, align_site: bool = True):
    """All 85 specs ``reps`` times in shuffled order, then a data section. Returns (bytes, sidecar)."""
    rng = random.Random(seed)
    code = b""
    relocs = []
    sites = []
    for _ in range(reps):
        specs = list(INSTRUCTIONS)
        rng.shuffle(specs)
        for spec in specs:
            _, enc = spec_values(spec, rng)
            if spec.spec_id == "auipc":
                relocs.append({"offset": len(code), "kind": "pcrel_hi", "target": BASE + len(code)})
            if align_site and not sites and len(code) % 8 == 0 and len(code) > 40:
                sites.append({"offset": len(code), "alignment": 8})
            code += enc
    code_end = len(code)
    pad = (-code_end) % 16
    data = code + bytes(pad) + bytes(rng.randrange(256) for _ in range(data_bytes))
    sections = [{"start": 0, "end": code_end, "alignment": 2, "kind": "code"}]
    if pad:
        sections.append({"start": code_end, "end": code_end + pad, "alignment": 2, "kind": "zero"})
    sections.append({"start": code_end + pad, "end": len(data), "alignment": 16, "kind": "data"})
    sidecar = {
        "code_ranges": [[0, code_end]], "base_address": BASE,
        "relocation_format": "ad-relocations/2", "relocations": relocs, "relocations_complete": True,
        "image_sha256": hashlib.sha256(data).hexdigest(), "sections": sections,
        "alignment_sites": sites, "alignments_complete": True,
    }
    return data, sidecar


def write_tree(root: Path, images: dict[str, tuple[bytes, dict, dict | None]],
               encodings: list[tuple[int, int, bool]], include_identity: bool = True) -> Path:
    """Write ``index.json`` + identity + per-encoding blind/truth dirs for ``images``.

    ``images`` maps stem -> (bytes, sidecar dict, corpus metadata or None).
    """
    root.mkdir(parents=True, exist_ok=True)
    maps = {}
    for stem, (data, sidecar, corpus) in images.items():
        doc = dict(sidecar)
        if corpus is not None:
            doc["corpus"] = corpus
        path = root / "_sidecars" / f"{stem}.ranges.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc))
        maps[stem] = (data, load_code_map(path), doc)
    rows = []
    if include_identity:
        for stem, (data, _, doc) in maps.items():
            (root / "identity" / "blind").mkdir(parents=True, exist_ok=True)
            (root / "identity" / "truth" / "ranges").mkdir(parents=True, exist_ok=True)
            (root / "identity" / "blind" / f"{stem}.bin").write_bytes(data)
            (root / "identity" / "truth" / "ranges" / f"{stem}.ranges.json").write_text(json.dumps(doc))
        rows.append({"dir": "identity", "seed": None, "scrambler_level": None, "randomize": False,
                     "level": "L0", "language_id": None, "images": sorted(maps)})
    for seed, level, randomize in encodings:
        name = f"s{seed}-l{level}" + ("-r" if randomize else "")
        used = sorted({r for data, cm, _ in maps.values()
                       for r in analyze_image(data, cm, level=level).used_registers})
        mapping = build_mapping(seed, level=level, randomize=randomize, used_registers=used)
        for stem, (data, cm, _) in maps.items():
            result = transform_image(data, mapping, cm)
            (root / name / "blind").mkdir(parents=True, exist_ok=True)
            (root / name / "truth" / "mappings").mkdir(parents=True, exist_ok=True)
            (root / name / "blind" / f"{stem}.bin").write_bytes(result.data)
            text = mapping_to_json(
                mapping,
                input_info={"size": len(data), "sha256": hashlib.sha256(data).hexdigest()},
                output_info={"size": len(result.data), "sha256": hashlib.sha256(result.data).hexdigest()},
                code_ranges=result.code_ranges, input_code_ranges=result.input_code_ranges,
                image=result.image)
            (root / name / "truth" / "mappings" / f"{stem}.json").write_text(text)
        rows.append({"dir": name, "seed": seed, "scrambler_level": level, "randomize": randomize,
                     "level": DESIGN_LEVEL[level], "language_id": json.loads(text)["language_id"],
                     "images": sorted(maps)})
    index = {
        "format": "ad-corpus-scrambled/1", "scrambler_rev": "test", "corpus_sha256": "0" * 64,
        "encodings": rows,
        "images": {stem: {"sha256": hashlib.sha256(d).hexdigest(), "size": len(d), "corpus": c}
                   for stem, (d, _, c) in images.items()},
    }
    (root / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True))
    return root


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True,
                          cwd=ROOT)


def load_all(out: Path) -> dict[str, list[dict[str, np.ndarray]]]:
    doc = json.loads((out / "dataset.json").read_text())
    result = {}
    for split, shards in doc["shards"].items():
        records = []
        for name in shards:
            with np.load(out / split / name) as z:
                arrays = {k: z[k] for k in z.files}
            records.extend({k: v[i] for k, v in arrays.items()} for i in range(len(arrays["bytes"])))
        result[split] = records
    return result


# --------------------------------------------------------------------------- fixtures

ENCODINGS = [(0, 0, False), (1, 1, False), (0, 2, False), (1, 3, False), (2, 4, False),
             (0, 2, True), (1, 4, True)]


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("scrambled")
    images = {}
    for i in range(4):
        data, sidecar = make_image(10 + i)
        group = f"proj{i // 2}"  # two images per program group
        corpus = {"group": group, "isa": "rv32imc", "opt": "O2", "excluded_ranges": [],
                  "regions": [{"start": 0, "end": len(data), "origin": "project", "object": "a.o"}]}
        images[f"img{i}"] = (data, sidecar, corpus)
    images["img4"] = (*make_image(20)[:2], None)  # no corpus metadata: group = stem
    return write_tree(root, images, ENCODINGS)


COMMON = ["--window-bytes", "64", "--align", "8", "--min-code-rows", "0.25", "--shard-size", "7"]


@pytest.fixture(scope="module")
def built(tree, tmp_path_factory):
    out = tmp_path_factory.mktemp("train") / "out"
    proc = run("--scrambled", tree, "--out", out, *COMMON, "--windows-per-image", "6", "--max-chunks", "3",
               "--heldout-seeds", "0.34", "--heldout-programs", "0.34", "--split-seed", "3", "--verify")
    assert proc.returncode == 0, proc.stderr
    return out


# --------------------------------------------------------------------------- tests

def test_dataset_json_describes_contract(built):
    doc = json.loads((built / "dataset.json").read_text())
    assert doc["format"] == "ad-training-windows/1"
    assert doc["labels"]["field_type"]["3"] == "other_variable"
    assert "unused" in doc["labels"]["field_type_notes"]
    assert len(doc["labels"]["instr_class"]) == 86 and doc["labels"]["instr_class"][85] == "padding.nop"
    assert doc["record_format"]["field_id"] == {"dtype": "int16", "shape": [512]}
    assert doc["record_format"]["head_rows"] == {"dtype": "uint8", "shape": [3]}
    assert doc["source"]["scrambler_rev"] == "test"
    assert {e["dir"] for e in doc["encodings"]} == {"identity", *(
        f"s{s}-l{l}" + ("-r" if r else "") for s, l, r in ENCODINGS)}
    assert [img["stem"] for img in doc["images"]] == [f"img{i}" for i in range(5)]
    cov = doc["ladder_coverage"]
    assert cov["limits"] and cov["rungs"]
    assert all(cov["observed"]["windows_by_level"][f"L{i}"] > 0 for i in range(5))
    lengths = cov["observed"]["start_rows_by_length_parcels"]
    assert lengths["1"] and lengths["2"]
    assert set(cov["observed"]["randomized_register_counts"]) == {"s0-l2-r", "s1-l4-r"}
    total = sum(c["windows"] for c in doc["counts"].values())
    assert total == sum(len(v) for v in load_all(built).values())


def test_split_disjointness_by_seed_and_group(built):
    doc = json.loads((built / "dataset.json").read_text())
    held_seeds = set(doc["splits"]["seeds"]["heldout"])
    held_groups = set(doc["splits"]["groups"]["heldout"])
    assert held_seeds and doc["splits"]["seeds"]["seen"]
    assert held_groups and doc["splits"]["groups"]["seen"]
    groups = {img["image_id"]: img["group"] for img in doc["images"]}
    records = load_all(built)
    for split, recs in records.items():
        for r in recs:
            seed, group = int(r["seed"]), groups[int(r["image_id"])]
            seed_out = seed in held_seeds
            group_out = group in held_groups
            if split in ("train", "seen"):
                assert not seed_out and not group_out
            elif split == "heldout_encodings":
                assert seed_out and not group_out and seed != -1
            elif split == "heldout_programs":
                assert group_out and not seed_out
            else:
                assert seed_out and group_out
    # A held-out seed is held out at every scrambler level and randomize setting.
    train_seeds = {int(r["seed"]) for r in records["train"] + records["seen"]}
    assert not train_seeds & held_seeds
    # Identity windows never land in an encoding hold-out.
    for split in ("heldout_encodings", "heldout_both"):
        assert all(int(r["seed"]) != -1 for r in records[split])
    assert any(int(r["seed"]) == -1 for r in records["train"] + records["seen"])
    assert all(records[s] for s in ("train", "heldout_encodings", "heldout_programs", "heldout_both"))


def test_held_out_lists_from_files(tree, tmp_path):
    seeds = tmp_path / "seeds.json"
    seeds.write_text("[1]")
    groups = tmp_path / "groups.txt"
    groups.write_text("img4\n")
    out = tmp_path / "out"
    proc = run("--scrambled", tree, "--out", out, *COMMON, "--windows-per-image", "2",
               "--heldout-seeds", seeds, "--heldout-programs", groups)
    assert proc.returncode == 0, proc.stderr
    doc = json.loads((out / "dataset.json").read_text())
    assert doc["splits"]["seeds"]["heldout"] == [1]
    assert doc["splits"]["groups"]["heldout"] == ["img4"]
    stems = {img["image_id"]: img["stem"] for img in doc["images"]}
    for r in load_all(out)["heldout_both"]:
        assert int(r["seed"]) == 1 and stems[int(r["image_id"])] == "img4"


def test_deterministic_shards(tree, built, tmp_path):
    out = tmp_path / "again"
    proc = run("--scrambled", tree, "--out", out, *COMMON, "--windows-per-image", "6", "--max-chunks", "3",
               "--heldout-seeds", "0.34", "--heldout-programs", "0.34", "--split-seed", "3", "--jobs", "3")
    assert proc.returncode == 0, proc.stderr
    files = sorted(p.relative_to(built) for p in built.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    for rel in files:
        assert (built / rel).read_bytes() == (out / rel).read_bytes(), rel


def test_record_shapes_levels_and_chunks(built):
    records = [r for recs in load_all(built).values() for r in recs]
    assert records
    multi = 0
    for r in records:
        assert r["bytes"].shape == (64,) and r["field_type"].shape == (512,)
        assert r["field_id"].dtype == np.int16 and r["instr_class"].dtype == np.int32
        k = int(r["chunk_id"].max()) + 1
        multi += k > 1
        assert (r["offset"][:k] % 8 == 0).all() and (r["offset"][k:] == -1).all()
        if int(r["seed"]) == -1:
            assert int(r["level"]) == 0 and int(r["scrambler_level"]) == -1
        else:
            assert int(r["level"]) == {0: 1, 1: 1, 2: 2, 3: 3, 4: 4}[int(r["scrambler_level"])]
    assert multi


def _corrupt_first_code_bit(out: Path) -> None:
    doc = json.loads((out / "dataset.json").read_text())
    split = next(s for s, shards in doc["shards"].items() if shards)
    path = out / split / doc["shards"][split][0]
    with np.load(path) as z:
        arrays = {k: z[k].copy() for k in z.files}
    ft = arrays["field_type"][0]
    bit = int(np.flatnonzero(ft != 4)[0])
    ft[bit] = 1 if ft[bit] != 1 else 2
    np.savez(path, **arrays)


def test_verify_passes_then_detects_corrupted_label(tree, tmp_path):
    out = tmp_path / "out"
    proc = run("--scrambled", tree, "--out", out, *COMMON, "--windows-per-image", "3", "--max-chunks", "2")
    assert proc.returncode == 0, proc.stderr
    proc = run("--scrambled", tree, "--out", out, *COMMON, "--verify-only")
    assert proc.returncode == 0, proc.stderr
    _corrupt_first_code_bit(out)
    proc = run("--scrambled", tree, "--out", out, *COMMON, "--verify-only")
    assert proc.returncode == 1
    assert "per-bit labels disagree" in proc.stderr or "mixes field types" in proc.stderr


def test_verify_detects_corrupted_start(tree, tmp_path):
    out = tmp_path / "out"
    assert run("--scrambled", tree, "--out", out, *COMMON, "--windows-per-image", "2").returncode == 0
    doc = json.loads((out / "dataset.json").read_text())
    path = out / "train" / doc["shards"]["train"][0]
    with np.load(path) as z:
        arrays = {k: z[k].copy() for k in z.files}
    starts = np.flatnonzero(arrays["start"][0])
    arrays["start"][0][starts[len(starts) // 2]] = 0
    np.savez(path, **arrays)
    proc = run("--scrambled", tree, "--out", out, *COMMON, "--verify-only")
    assert proc.returncode == 1 and "verify:" in proc.stderr


def _corrupt_several_shards(out: Path) -> list[str]:
    """Corrupt records in several shards of several splits; return the corrupted shard paths."""
    doc = json.loads((out / "dataset.json").read_text())
    targets = [("train", 0, "field_type"), ("train", -1, "start"), ("heldout_programs", 0, "bytes"),
               ("heldout_both", 0, "field_id")]
    touched = []
    for split, index, field in targets:
        rel = f"{split}/{doc['shards'][split][index]}"
        with np.load(out / rel) as z:
            arrays = {k: z[k].copy() for k in z.files}
        for i in range(0, len(arrays["bytes"]), 2):  # every other record of the shard
            values = arrays[field][i]
            if field == "start":
                values[np.flatnonzero(values)[-1]] = 0
            elif field == "bytes":
                values[5] ^= 0x5A
            else:
                bit = int(np.flatnonzero(arrays["field_type"][i] != 4)[0])
                values[bit] = values[bit] + 1 if values[bit] < 3 else 0
        np.savez(out / rel, **arrays)
        touched.append(rel)
    assert len(set(touched)) == len(targets)
    return touched


def _copy_dataset(src: Path, dst: Path) -> Path:
    for path in src.rglob("*"):
        if path.is_file():
            target = dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    return dst


def test_parallel_verify_matches_serial_on_clean_data(tree, built):
    serial = run("--scrambled", tree, "--out", built, "--verify-only")
    parallel = run("--scrambled", tree, "--out", built, "--verify-only", "--jobs", "3")
    assert serial.returncode == parallel.returncode == 0, serial.stderr + parallel.stderr
    assert serial.stderr == parallel.stderr == "verify: ok\n"


def test_parallel_verify_matches_serial_on_corrupted_shards(tree, built, tmp_path, monkeypatch):
    out = _copy_dataset(built, tmp_path / "corrupt")
    _corrupt_several_shards(out)
    serial = run("--scrambled", tree, "--out", out, "--verify-only")
    assert serial.returncode == 1
    lines = serial.stderr.splitlines()
    assert lines[-1] == f"verify: FAILED ({len(lines) - 1} errors)"
    assert len({line.split("[")[0] for line in lines[:-1]}) >= 3, "errors must come from several shards"
    for jobs in ("2", "5"):
        parallel = run("--scrambled", tree, "--out", out, "--verify-only", "--jobs", jobs)
        assert (parallel.returncode, parallel.stderr) == (1, serial.stderr)
    # Slices smaller than a shard and than one (encoding, image) run: same list, same order.
    expected = mtd.verify(out, tree)
    monkeypatch.setattr(mtd, "VERIFY_SLICE_RECORDS", 2)
    assert mtd.verify(out, tree, jobs=4) == expected
    # The error limit cuts the parallel list where it cuts the serial one.
    monkeypatch.setattr(mtd, "VERIFY_ERROR_LIMIT", 5)
    limited = mtd.verify(out, tree)
    assert 5 < len(limited) < len(expected) and limited == expected[:len(limited)]
    assert mtd.verify(out, tree, jobs=3) == limited


def test_verify_slices_cut_at_image_changes(built, monkeypatch):
    doc = json.loads((built / "dataset.json").read_text())
    path = built / "train" / doc["shards"]["train"][0]
    with np.load(path) as z:
        pairs = list(zip(z["encoding_id"].tolist(), z["image_id"].tolist()))
    n = len(pairs)
    assert mtd._slices(path) == [(0, None)]  # shard_size 7 < VERIFY_SLICE_RECORDS
    for target in (1, 2, 3):
        monkeypatch.setattr(mtd, "VERIFY_SLICE_RECORDS", target)
        ranges = mtd._slices(path)
        ends = [n if e is None else e for _, e in ranges]
        assert [a for a, _ in ranges] == [0, *ends[:-1]] and ends[-1] == n and ranges[-1][1] is None
        assert all(0 < e - a <= target for (a, _), e in zip(ranges, ends))
        # A cut inside a run only where the run alone exceeds the target.
        for a in [a for a, _ in ranges[1:]]:
            if pairs[a] == pairs[a - 1]:
                run_start = max(i for i in range(a) if i == 0 or pairs[i] != pairs[i - 1])
                assert a - run_start >= target
    assert mtd._slices(built / "train" / "missing.npz") == [(0, None)]


def test_excluded_ranges_and_origin(tmp_path):
    data, sidecar = make_image(31, reps=3)
    code_end = sidecar["code_ranges"][0][1]
    excluded = [[64, 96]]
    corpus = {"group": "g", "excluded_ranges": excluded,
              "regions": [{"start": 0, "end": 160, "origin": "toolchain-lib", "object": "libc.a"},
                          {"start": 160, "end": len(data), "origin": "project", "object": "main.o"}]}
    tree = write_tree(tmp_path / "scr", {"a": (data, sidecar, corpus)}, [(0, 3, False), (0, 3, True)])
    out = tmp_path / "out"
    proc = run("--scrambled", tree, "--out", out, "--window-bytes", "32", "--align", "8", "--stride", "8",
               "--min-code-rows", "0", "--exclude-origin", "toolchain-lib", "--verify")
    assert proc.returncode == 0, proc.stderr
    doc = json.loads((out / "dataset.json").read_text())
    encs = {e["encoding_id"]: e for e in doc["encodings"]}
    records = [r for recs in load_all(out).values() for r in recs]
    assert records
    # Source->output map for each lane, from the mapping's own records.
    for r in records:
        enc = encs[int(r["encoding_id"])]
        off = int(r["offset"][0])
        if enc["randomize"]:
            mapping = json.loads((tree / enc["dir"] / "truth" / "mappings" / "a.json").read_text())
            inst = mapping["image"]["instructions"]
            blocked = [(i["output_offset"], i["output_offset"] + i["output_length"]) for i in inst
                       if i["input_offset"] < 96 and i["input_offset"] + i["input_length"] > 64]
            lo, hi = min(b[0] for b in blocked), max(b[1] for b in blocked)
            lib_end = min(i["output_offset"] for i in inst if i["input_offset"] >= 160)
        else:
            lo, hi, lib_end = 64, 96, 160
        assert off + 32 <= lo or off >= hi, (enc["dir"], off)
        # Windows mostly made of toolchain-lib code are skipped.
        assert off + 32 > lib_end
    assert doc["skipped"]["excluded_range"] > 0 and doc["skipped"]["excluded_origin"] > 0
    assert code_end > 160


def test_usage_errors(tree, tmp_path):
    assert run("--scrambled", tree, "--out", tmp_path / "o", "--window-bytes", "60").returncode == 2
    assert run("--scrambled", tmp_path / "missing", "--out", tmp_path / "o2").returncode == 2
    out = tmp_path / "nonempty"
    out.mkdir()
    (out / "x").write_text("x")
    assert run("--scrambled", tree, "--out", out, *COMMON).returncode == 2


def test_in_process_main_matches_cli(tree, built, tmp_path):
    out = tmp_path / "inproc"
    rc = mtd.main(["--scrambled", str(tree), "--out", str(out), *COMMON, "--windows-per-image", "6",
                   "--max-chunks", "3", "--heldout-seeds", "0.34", "--heldout-programs", "0.34",
                   "--split-seed", "3"])
    assert rc == 0
    assert (out / "dataset.json").read_bytes() == (built / "dataset.json").read_bytes()


def test_stride_covers_padding_nop_and_all_lengths(tmp_path):
    data, sidecar = make_image(41, reps=1)
    tree = write_tree(tmp_path / "scr", {"a": (data, sidecar, None)}, [(1, 4, True), (0, 2, True)],
                      include_identity=False)
    pads = [p for d in ("s1-l4-r", "s0-l2-r")
            for p in json.loads((tree / d / "truth" / "mappings" / "a.json").read_text())["image"]["padding"]
            if p["kind"] == "code"]
    assert pads, "fixture must insert executable padding"
    out = tmp_path / "out"
    proc = run("--scrambled", tree, "--out", out, "--window-bytes", "64", "--align", "8", "--stride", "8",
               "--min-code-rows", "0", "--verify")
    assert proc.returncode == 0, proc.stderr
    records = load_all(out)["train"] + load_all(out)["seen"]
    classes = np.concatenate([r["instr_class"] for r in records])
    assert (classes == 85).any()
    lengths = np.concatenate([r["length"] for r in records])
    assert set(np.unique(lengths).tolist()) == {0, 1, 2, 3, 4}
    heads = np.concatenate([r["head_rows"] for r in records])
    assert set(np.unique(heads).tolist()) == {0, 1, 2, 3}


TOOLCHAIN = ROOT / ".tools" / "xpack-riscv-none-elf-gcc-15.2.0-1" / "bin" / "riscv-none-elf-"


@pytest.mark.skipif(not Path(str(TOOLCHAIN) + "gcc").exists(), reason="RISC-V toolchain not installed")
def test_real_compiled_fixture_randomized_and_ordinary(tmp_path):
    """Ronald's compiled RV32IMC fixture (full relocation sidecar) through every lane."""
    build = ROOT / "tests" / "harness" / "scrambler" / "fixtures" / "build.py"
    proc = subprocess.run([sys.executable, str(build), "--prefix", str(TOOLCHAIN), "--output", str(tmp_path / "fx")],
                          capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr
    data = (tmp_path / "fx" / "relayout.bin").read_bytes()
    sidecar = json.loads((tmp_path / "fx" / "relayout.ranges.json").read_text())
    tree = write_tree(tmp_path / "scr", {"relayout": (data, sidecar, None)},
                      [(0, 0, False), (1, 1, False), (1, 3, True), (2, 4, True)])
    out = tmp_path / "out"
    proc = run("--scrambled", tree, "--out", out, "--window-bytes", "128", "--align", "8", "--stride", "8",
               "--min-code-rows", "0", "--verify")
    assert proc.returncode == 0, proc.stderr
    doc = json.loads((out / "dataset.json").read_text())
    assert all(doc["ladder_coverage"]["observed"]["windows_by_lane"].get(lane) for lane in
               ("identity", "scrambler-l0", "scrambler-l1", "scrambler-l3-r", "scrambler-l4-r"))


def test_duplicate_language_id_is_counted_once(tmp_path):
    """Seed 0's level-1 parcel order is little-endian, so s0-l1 is the same ISA as s0-l0."""
    images = {"a": (*make_image(51, reps=1)[:2], None), "b": (*make_image(52, reps=1)[:2], None)}
    tree = write_tree(tmp_path / "scr", images, [(0, 0, False), (0, 1, False), (1, 1, False)],
                      include_identity=False)
    index = json.loads((tree / "index.json").read_text())
    lang = {e["dir"]: e["language_id"] for e in index["encodings"]}
    assert lang["s0-l0"] == lang["s0-l1"] != lang["s1-l1"], "fixture precondition"
    assert (tree / "s0-l0" / "blind" / "a.bin").read_bytes() == (tree / "s0-l1" / "blind" / "a.bin").read_bytes()
    out = tmp_path / "out"
    proc = run("--scrambled", tree, "--out", out, "--window-bytes", "64", "--align", "8", "--stride", "8",
               "--min-code-rows", "0", "--verify")
    assert proc.returncode == 0, proc.stderr
    doc = json.loads((out / "dataset.json").read_text())
    assert [e["dir"] for e in doc["encodings"]] == ["s0-l0", "s1-l1"]
    assert [e["encoding_id"] for e in doc["encodings"]] == [0, 1]
    assert doc["skipped"]["duplicate_language_id"] == 2
    (skip,) = doc["skipped_encodings"]
    assert skip["dir"] == "s0-l1" and skip["duplicate_of"] == "s0-l0" and skip["skipped_images"] == 2
    assert skip["kept_images"] == 0 and skip["reason"] == "duplicate_language_id"
    records = [r for recs in load_all(out).values() for r in recs]
    assert records
    assert {(int(r["seed"]), int(r["scrambler_level"])) for r in records} == {(0, 0), (1, 1)}


def test_duplicate_language_id_keeps_lowest_level_and_uncovered_images():
    args = mtd.parse_args(["--scrambled", "x", "--out", "y"])
    index = {"images": {s: {"sha256": "0", "size": 1, "corpus": None} for s in ("a", "b", "c")},
             "encodings": [
                 {"dir": "s3-l1", "seed": 3, "scrambler_level": 1, "randomize": False, "level": "L1",
                  "language_id": "X", "images": ["a", "b", "c"]},
                 {"dir": "s3-l0", "seed": 3, "scrambler_level": 0, "randomize": False, "level": "L1",
                  "language_id": "X", "images": ["a", "b"]},
                 {"dir": "s3-l2", "seed": 3, "scrambler_level": 2, "randomize": False, "level": "L2",
                  "language_id": "Y", "images": ["a"]}]}
    planned = mtd.plan(index, args)
    encs = {e["dir"]: e for e in planned["encodings"]}
    assert encs["s3-l0"]["images"] == ["a", "b"]
    assert encs["s3-l1"]["images"] == ["c"]  # only the image s3-l0 does not cover
    assert [e["encoding_id"] for e in planned["encodings"]] == [0, 1, 2]
    (skip,) = planned["skipped_encodings"]
    assert (skip["dir"], skip["duplicate_of"], skip["skipped_images"], skip["kept_images"]) == ("s3-l1", "s3-l0", 2, 1)
    assert sorted((t["encoding"]["dir"], t["image"]["stem"]) for t in planned["tasks"]) == [
        ("s3-l0", "a"), ("s3-l0", "b"), ("s3-l1", "c"), ("s3-l2", "a")]
