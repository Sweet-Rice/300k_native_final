#!/usr/bin/env python3
"""Scramble a directory of corpus firmware images, one encoding per output directory.

Input: ``--corpus DIR`` holding ``<stem>.bin`` + ``<stem>.ranges.json`` pairs. The sidecar
carries ``code_ranges``/``base_address`` (and optionally the scrambler's complete relocation
keys) plus corpus metadata under one ``corpus`` key (``isa``, ``randomize_ok``, ...).

Output (``--out DIR``)::

    index.json
    identity/blind/<stem>.bin                  verbatim copies          (--include-identity)
    identity/truth/ranges/<stem>.ranges.json   verbatim sidecar copies
    s<seed>-l<level>[-r]/blind/<stem>.bin      scrambled images (``-r``: randomized geometry)
    s<seed>-l<level>[-r]/truth/mappings/<stem>.json   ad-scrambler-mapping/2
    s<seed>-l<level>[-r]/truth/manifest.json          ad-scrambler-batch/2
    s<seed>-l<level>[-r]/truth/sleigh/...             only with --sleigh

Each directory is one fixed batch under one shared mapping, staged in a temporary sibling
and published atomically. Without ``--sleigh`` the public scrambler pipeline is used
directly (same files as ``scramble_batch`` minus ``truth/sleigh/``); with ``--sleigh`` the
directory is produced by ``harness.scrambler.scramble_batch`` itself.

Exit codes: 0 success, 1 at least one encoding failed, 2 usage/input error.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence

import harness.scrambler as scrambler
from harness.scrambler import (
    analyze_image,
    build_mapping,
    language_id,
    load_code_map,
    mapping_to_json,
    scramble_batch,
    transform_image,
)
from harness.scrambler.layout import SUPPORTED_LEVELS

INDEX_FORMAT = "ad-corpus-scrambled/1"
BATCH_FORMAT = "ad-scrambler-batch/2"
IDENTITY_DIR = "identity"
DIR_RE = re.compile(r"^s(\d+)-l(\d+)(-r)?$")
DESIGN_LEVEL = {0: "L1", 1: "L1", 2: "L2", 3: "L3", 4: "L4"}


class UsageError(Exception):
    """Invalid arguments or corpus contents (exit code 2)."""


@dataclass(frozen=True)
class Image:
    """One corpus image and its sidecar."""

    stem: str
    bin_path: str
    sidecar_path: str
    sha256: str
    size: int
    corpus: dict[str, Any] | None
    isa: str | None
    randomize_ok: bool


@dataclass(frozen=True)
class Task:
    """One output directory to produce."""

    dir: str
    seed: int | None
    level: int | None
    randomize: bool
    images: tuple[Image, ...]


# --------------------------------------------------------------------------- corpus


def load_corpus(corpus_dir: Path) -> list[Image]:
    """Discover ``<stem>.bin`` + sidecar pairs, sorted by stem."""
    if not corpus_dir.is_dir():
        raise UsageError(f"--corpus {corpus_dir} is not a directory")
    bins = sorted((p for p in corpus_dir.iterdir() if p.is_file() and p.suffix == ".bin"),
                  key=lambda p: p.stem)
    if not bins:
        raise UsageError(f"no .bin images in {corpus_dir}")
    images: list[Image] = []
    for bin_p in bins:
        sidecar = bin_p.with_name(f"{bin_p.stem}.ranges.json")
        if not sidecar.is_file():
            raise UsageError(f"{bin_p}: missing sidecar {sidecar}")
        try:
            doc = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise UsageError(f"{sidecar}: cannot read sidecar: {exc}") from exc
        if not isinstance(doc, dict):
            raise UsageError(f"{sidecar}: sidecar is not a JSON object")
        meta = doc.get("corpus")
        if meta is not None and not isinstance(meta, dict):
            raise UsageError(f"{sidecar}: 'corpus' key is not an object")
        if meta is None:
            isa = None
            randomize_ok = doc.get("relocation_format") == "ad-relocations/2"
        else:
            isa = meta.get("isa")
            randomize_ok = meta.get("randomize_ok") is True
        data = bin_p.read_bytes()
        images.append(Image(
            stem=bin_p.stem,
            bin_path=str(bin_p),
            sidecar_path=str(sidecar),
            sha256=hashlib.sha256(data).hexdigest(),
            size=len(data),
            corpus=meta,
            isa=isa,
            randomize_ok=randomize_ok,
        ))
    return images


def corpus_hash(images: Sequence[Image]) -> str:
    """SHA-256 over the sorted per-image SHA-256 digests."""
    h = hashlib.sha256()
    for digest in sorted(img.sha256 for img in images):
        h.update(digest.encode("ascii") + b"\n")
    return h.hexdigest()


def subset_for_seed(images: Sequence[Image], seed: int, k: int | None) -> list[Image]:
    """Deterministic per-seed subset of size ``k`` (all images when ``k`` is None)."""
    if k is None or k >= len(images):
        return list(images)
    ranked = sorted(images, key=lambda img: hashlib.sha256(f"{seed}\0{img.stem}".encode()).digest())
    return sorted(ranked[:k], key=lambda img: img.stem)


def scrambler_rev() -> str:
    """Last commit touching the scrambler package (``+dirty`` if it has local changes)."""
    pkg = Path(scrambler.__file__).resolve().parent
    try:
        rev = subprocess.run(["git", "-C", str(pkg), "log", "-1", "--format=%H", "--", "."],
                             check=True, capture_output=True, text=True).stdout.strip()
        if not rev:
            return "unknown"
        dirty = subprocess.run(["git", "-C", str(pkg), "status", "--porcelain", "--", "."],
                               check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return rev + ("+dirty" if dirty else "")


# --------------------------------------------------------------------------- arguments


def _int(text: str, label: str) -> int:
    try:
        value = int(text, 0)
    except ValueError as exc:
        raise UsageError(f"{label}: not an integer: {text!r}") from exc
    if value < 0:
        raise UsageError(f"{label}: must be non-negative, got {value}")
    return value


def parse_seeds(spec: str | None, seed_file: Path | None) -> list[int]:
    """Seeds from ``START:END`` (half-open), a comma list, or a file (one per line)."""
    seeds: list[int] = []
    if seed_file is not None:
        try:
            lines = seed_file.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise UsageError(f"--seed-file: {exc}") from exc
        for line in lines:
            line = line.split("#", 1)[0].strip()
            if line:
                seeds.append(_int(line, "--seed-file"))
    else:
        for part in spec.split(","):
            part = part.strip()
            if ":" in part:
                start_s, end_s = part.split(":", 1)
                start, end = _int(start_s, "--seeds"), _int(end_s, "--seeds")
                if end <= start:
                    raise UsageError(f"--seeds: empty range {part!r}")
                seeds.extend(range(start, end))
            elif part:
                seeds.append(_int(part, "--seeds"))
    out = sorted(set(seeds))
    if not out:
        raise UsageError("no seeds given")
    return out


def parse_levels(spec: str) -> list[int]:
    levels = sorted({_int(p.strip(), "--levels") for p in spec.split(",") if p.strip()})
    bad = [lv for lv in levels if lv not in SUPPORTED_LEVELS]
    if bad or not levels:
        raise UsageError(f"--levels: supported levels are {list(SUPPORTED_LEVELS)}, got {spec!r}")
    return levels


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scramble_corpus.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--corpus", type=Path, required=True, metavar="DIR",
                   help="directory of <stem>.bin + <stem>.ranges.json")
    p.add_argument("--out", type=Path, required=True, metavar="DIR", help="output root")
    seeds = p.add_mutually_exclusive_group(required=True)
    seeds.add_argument("--seeds", help="START:END (half-open) and/or comma-separated seeds")
    seeds.add_argument("--seed-file", type=Path, help="file with one seed per line")
    p.add_argument("--levels", default="0,1,2,3,4", help="scrambler levels (default 0,1,2,3,4)")
    p.add_argument("--randomize", choices=("off", "on", "both"), default="off",
                   help="randomized geometry: off, on (randomized only) or both (default off)")
    p.add_argument("--isa", default="rv32imc,rv32i", help="corpus ISA variants to include")
    p.add_argument("--images-per-seed", default="all", metavar="all|K",
                   help="deterministic per-seed image subset (default all)")
    p.add_argument("--include-identity", action="store_true", help="also emit the identity (L0) lane")
    p.add_argument("--sleigh", action="store_true",
                   help="compile the truth SLEIGH language (uses scramble_batch; needs SLEIGH_COMPILER_PATH)")
    p.add_argument("--jobs", type=int, default=1, help="parallel encodings (default 1)")
    p.add_argument("--force", action="store_true", help="regenerate existing output directories")
    return p


# --------------------------------------------------------------------------- planning


def dir_name(seed: int, level: int, randomize: bool) -> str:
    return f"s{seed}-l{level}" + ("-r" if randomize else "")


def plan_tasks(images: Sequence[Image], seeds: Sequence[int], levels: Sequence[int],
               randomize_mode: str, k: int | None, include_identity: bool,
               log=print) -> list[Task]:
    """All encodings to produce, in a fixed order."""
    tasks: list[Task] = []
    if include_identity:
        tasks.append(Task(IDENTITY_DIR, None, None, False, tuple(images)))
    variants = {"off": (False,), "on": (True,), "both": (False, True)}[randomize_mode]
    if True in variants and 0 in levels:
        log("note: randomized geometry is not available at level 0; skipping s*-l0-r")
    for seed in seeds:
        chosen = subset_for_seed(images, seed, k)
        for level in levels:
            for randomize in variants:
                if randomize and level == 0:
                    continue
                batch = [img for img in chosen if img.randomize_ok] if randomize else chosen
                name = dir_name(seed, level, randomize)
                if not batch:
                    log(f"note: {name}: no randomize-eligible images in this seed's subset; skipped")
                    continue
                tasks.append(Task(name, seed, level, randomize, tuple(batch)))
    return tasks


# --------------------------------------------------------------------------- execution


def _write(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)


def _publish(staged: Path, dest: Path) -> None:
    """Atomically move ``staged`` to ``dest``, replacing an existing ``dest``."""
    if dest.exists():
        trash = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{dest.name}.old-"))
        os.replace(dest, trash / "old")
        try:
            os.replace(staged, dest)
        except OSError:
            os.replace(trash / "old", dest)
            raise
        finally:
            shutil.rmtree(trash, ignore_errors=True)
    else:
        os.replace(staged, dest)


def _stage_identity(task: Task, stage: Path) -> None:
    for img in task.images:
        _write(stage / "blind" / f"{img.stem}.bin", Path(img.bin_path).read_bytes())
        _write(stage / "truth" / "ranges" / f"{img.stem}.ranges.json",
               Path(img.sidecar_path).read_bytes())


def _analyze(task: Task) -> list[tuple[Image, bytes, Any, Any]]:
    """Load and analyze every image of the batch, naming the image that fails."""
    out = []
    for img in task.images:
        data = Path(img.bin_path).read_bytes()
        try:
            cm = load_code_map(img.sidecar_path)
            analysis = analyze_image(data, cm, level=task.level)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"image {img.stem} ({img.bin_path}): {exc}") from exc
        out.append((img, data, cm, analysis))
    return out


def _stage_scrambled(task: Task, stage: Path) -> None:
    """Reproduce scramble_batch's files (minus truth/sleigh) via the public pipeline."""
    analyzed = _analyze(task)
    used: set[int] = set()
    for _, _, _, analysis in analyzed:
        used.update(analysis.used_registers)
    mapping = build_mapping(task.seed, level=task.level, randomize=task.randomize,
                            used_registers=tuple(sorted(used)))
    binaries = []
    for img, data, cm, _ in analyzed:
        try:
            result = transform_image(data, mapping, cm)
        except ValueError as exc:
            raise ValueError(f"image {img.stem} ({img.bin_path}): {exc}") from exc
        _write(stage / "blind" / f"{img.stem}.bin", result.data)
        input_info = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        output_info = {"sha256": hashlib.sha256(result.data).hexdigest(), "size": len(result.data)}
        _write(stage / "truth" / "mappings" / f"{img.stem}.json", mapping_to_json(
            mapping,
            input_info=input_info,
            output_info=output_info,
            code_ranges=result.code_ranges,
            input_code_ranges=result.input_code_ranges,
            image=result.image,
        ))
        binaries.append({
            "blind": f"blind/{img.stem}.bin",
            "code_ranges": [list(r) for r in result.code_ranges],
            "input": input_info,
            "mapping": f"truth/mappings/{img.stem}.json",
            "name": img.stem,
            "output": output_info,
            "source": img.bin_path,
        })
    manifest = {
        "binaries": binaries,
        "format": BATCH_FORMAT,
        "language_id": language_id(mapping),
        "level": task.level,
        "randomize": task.randomize,
        "seed": task.seed,
    }
    _write(stage / "truth" / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def run_task(task: Task, out_root: str, sleigh: bool) -> tuple[str, str | None]:
    """Produce one output directory. Returns ``(dir, error message or None)``."""
    dest = Path(out_root) / task.dir
    stage_root = Path(tempfile.mkdtemp(dir=out_root, prefix=f".{task.dir}.staging-"))
    stage = stage_root / "out"
    try:
        if task.dir == IDENTITY_DIR:
            _stage_identity(task, stage)
        elif sleigh:
            _analyze(task)  # name the failing image before scramble_batch's unattributed error
            scramble_batch([img.bin_path for img in task.images], task.seed, stage,
                           level=task.level, randomize=task.randomize)
        else:
            _stage_scrambled(task, stage)
        _publish(stage, dest)
    except Exception as exc:  # report and continue with other encodings
        return task.dir, f"{type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    return task.dir, None


# --------------------------------------------------------------------------- index


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def build_index(out_root: Path, images: Sequence[Image], rev: str) -> dict[str, Any]:
    """Index of every complete encoding directory currently on disk."""
    by_stem = {img.stem: img for img in images}
    encodings: list[tuple[tuple, dict[str, Any]]] = []
    image_rows: dict[str, dict[str, Any]] = {}

    def note(stem: str, sha: str | None, size: int | None) -> None:
        if stem in image_rows:
            return
        img = by_stem.get(stem)
        if img is not None:
            image_rows[stem] = {"sha256": img.sha256, "size": img.size, "corpus": img.corpus}
        else:
            image_rows[stem] = {"sha256": sha, "size": size, "corpus": None}

    for child in sorted(out_root.iterdir()) if out_root.is_dir() else ():
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name == IDENTITY_DIR:
            blind = child / "blind"
            stems = sorted(p.stem for p in blind.glob("*.bin")) if blind.is_dir() else []
            if not stems:
                continue
            for stem in stems:
                data = (blind / f"{stem}.bin").read_bytes()
                note(stem, hashlib.sha256(data).hexdigest(), len(data))
            encodings.append(((0,), {"dir": IDENTITY_DIR, "seed": None, "scrambler_level": None,
                                      "randomize": False, "level": "L0", "language_id": None,
                                      "images": stems}))
            continue
        m = DIR_RE.match(child.name)
        manifest = _load_json(child / "truth" / "manifest.json") if m else None
        if not isinstance(manifest, dict) or manifest.get("format") != BATCH_FORMAT:
            continue
        stems = sorted(b["name"] for b in manifest["binaries"])
        for b in manifest["binaries"]:
            note(b["name"], b["input"]["sha256"], b["input"]["size"])
        seed, level, randomize = manifest["seed"], manifest["level"], manifest["randomize"]
        encodings.append(((1, seed, level, randomize), {
            "dir": child.name, "seed": seed, "scrambler_level": level, "randomize": randomize,
            "level": DESIGN_LEVEL[level], "language_id": manifest["language_id"], "images": stems,
        }))
    encodings.sort(key=lambda e: e[0])
    return {
        "format": INDEX_FORMAT,
        "scrambler_rev": rev,
        "corpus_sha256": corpus_hash(images),
        "encodings": [e for _, e in encodings],
        "images": {stem: image_rows[stem] for stem in sorted(image_rows)},
    }


def write_index(out_root: Path, index: dict[str, Any]) -> None:
    tmp = out_root / ".index.json.tmp"
    tmp.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_root / "index.json")


def _stale(dest: Path, task: Task) -> str | None:
    """Describe how an existing directory differs from what this run would produce."""
    if task.dir == IDENTITY_DIR:
        have = {p.stem for p in (dest / "blind").glob("*.bin")}
        want = {img.stem for img in task.images}
        return None if have == want else "different image set"
    manifest = _load_json(dest / "truth" / "manifest.json")
    if not isinstance(manifest, dict):
        return "no readable truth/manifest.json"
    have = {b["name"]: b["input"]["sha256"] for b in manifest.get("binaries", [])}
    want = {img.stem: img.sha256 for img in task.images}
    if set(have) != set(want):
        return "different image set"
    if have != want:
        return "different source image contents"
    return None


# --------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds, args.seed_file)
        levels = parse_levels(args.levels)
        isas = {s.strip() for s in args.isa.split(",") if s.strip()}
        if args.images_per_seed == "all":
            k = None
        else:
            k = _int(args.images_per_seed, "--images-per-seed")
            if k == 0:
                raise UsageError("--images-per-seed must be 'all' or a positive integer")
        if args.jobs < 1:
            raise UsageError("--jobs must be >= 1")
        if args.sleigh and not os.environ.get("SLEIGH_COMPILER_PATH"):
            raise UsageError("--sleigh needs SLEIGH_COMPILER_PATH; run: set -a; . ./.env; set +a")
        all_images = load_corpus(args.corpus)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    images = [img for img in all_images if img.isa is None or img.isa in isas]
    print(f"corpus: {len(all_images)} images, {len(images)} after --isa {','.join(sorted(isas))}")
    if not images:
        print("error: no images match --isa", file=sys.stderr)
        return 2

    tasks = plan_tasks(images, seeds, levels, args.randomize, k, args.include_identity)
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    todo: list[Task] = []
    for task in tasks:
        dest = out_root / task.dir
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())) and not args.force:
            why = _stale(dest, task)
            extra = f" (WARNING: {why}; use --force to regenerate)" if why else ""
            print(f"skip {task.dir}: exists{extra}")
            continue
        todo.append(task)

    failures: list[tuple[str, str]] = []
    out_s = str(out_root)
    if args.jobs == 1 or len(todo) <= 1:
        results = (run_task(t, out_s, args.sleigh) for t in todo)
        for name, err in results:
            _report(name, err, failures)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_task, t, out_s, args.sleigh) for t in todo]
            for fut in futures:
                name, err = fut.result()
                _report(name, err, failures)

    write_index(out_root, build_index(out_root, all_images, scrambler_rev()))
    print(f"wrote {len(todo) - len(failures)} of {len(todo)} encodings; "
          f"skipped {len(tasks) - len(todo)}; index: {out_root / 'index.json'}")
    if failures:
        print(f"error: {len(failures)} encoding(s) failed:", file=sys.stderr)
        for name, err in failures:
            print(f"  {name}: {err}", file=sys.stderr)
        return 1
    return 0


def _report(name: str, err: str | None, failures: list[tuple[str, str]]) -> None:
    if err is None:
        print(f"ok   {name}")
    else:
        print(f"FAIL {name}: {err}", file=sys.stderr)
        failures.append((name, err))


if __name__ == "__main__":
    raise SystemExit(main())
