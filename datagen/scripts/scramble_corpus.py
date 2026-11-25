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
    s<seed>-l<level>[-r]/truth/mappings/<stem>.json.gz  ad-scrambler-mapping/2, gzip-compressed
                                                        (``.json`` with --mapping-compression none)
    s<seed>-l<level>[-r]/truth/manifest.json          ad-scrambler-batch/2
    s<seed>-l<level>[-r]/truth/sleigh/...             only with --sleigh
    <dir>/truth/skipped_nolibc_twins.json             only when --skip-nolibc-twins dropped images

Each directory is one fixed batch under one shared mapping, staged in a temporary sibling
and published atomically. Without ``--sleigh`` the public scrambler pipeline is used
directly (same files as ``scramble_batch`` minus ``truth/sleigh/``); with ``--sleigh`` the
directory is produced by ``harness.scrambler.scramble_batch`` itself, so its mappings are
always uncompressed ``.json``. Readers locate a mapping through ``binaries[].mapping`` of the
manifest, which names whichever form was written.

A gzip mapping holds exactly the text ``mapping_to_json`` produces, compressed at level
``MAPPING_GZIP_LEVEL`` with mtime 0 and no file name, so it is byte-reproducible.

Exit codes: 0 success, 1 at least one encoding failed, 2 usage/input error.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gzip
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
MAPPING_GZIP_LEVEL = 6
MAPPING_SUFFIX = {"gzip": ".json.gz", "none": ".json"}
SKIPPED_TWINS_FILE = "truth/skipped_nolibc_twins.json"
UNTIERED = "untiered"
DEFAULT_PROFILE = "gcc-base"  # sidecars written before build profiles existed
DEFAULT_COMPILER = "gcc"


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

    @property
    def tier(self) -> str:
        """Corpus tier; images without one are ``untiered``."""
        tier = (self.corpus or {}).get("tier")
        return tier if isinstance(tier, str) and tier else UNTIERED

    @property
    def profile(self) -> str:
        """Build profile; sidecars without one predate profiles and are ``gcc-base``."""
        profile = (self.corpus or {}).get("profile")
        return profile if isinstance(profile, str) and profile else DEFAULT_PROFILE

    @property
    def compiler(self) -> str:
        """Compiler that built the image; sidecars without one are ``gcc``."""
        compiler = (self.corpus or {}).get("compiler")
        return compiler if isinstance(compiler, str) and compiler else DEFAULT_COMPILER

    @property
    def lane(self) -> str | None:
        """Corpus lane (``ordinary`` or ``nolibc``); None when the sidecar has none."""
        return (self.corpus or {}).get("lane")


@dataclass(frozen=True)
class Task:
    """One output directory to produce.

    ``skipped_twins`` lists ``(nolibc image, hosted twin)`` stems dropped by
    ``--skip-nolibc-twins``.
    """

    dir: str
    seed: int | None
    level: int | None
    randomize: bool
    images: tuple[Image, ...]
    skipped_twins: tuple[tuple[str, str], ...] = ()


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


def select_for_seed(images: Sequence[Image], seed: int,
                    spec: int | None | dict[str, int | None]) -> list[Image]:
    """Per-seed subset: ``spec`` is a whole-corpus ``k`` or a per-tier ``{tier: k}``.

    A per-tier spec ranks each tier separately with ``subset_for_seed``; unlisted tiers keep
    every image.
    """
    if not isinstance(spec, dict):
        return subset_for_seed(images, seed, spec)
    chosen: list[Image] = []
    for tier in sorted({img.tier for img in images}):
        members = [img for img in images if img.tier == tier]
        chosen.extend(subset_for_seed(members, seed, spec.get(tier)))
    return sorted(chosen, key=lambda img: img.stem)


def _twin_key(img: Image) -> tuple:
    meta = img.corpus or {}
    return (meta.get("group"), meta.get("isa"), meta.get("opt"), meta.get("profile"))


def drop_nolibc_twins(images: Sequence[Image]) -> tuple[list[Image], list[tuple[str, str]]]:
    """Drop each ``lane == "nolibc"`` image whose hosted (``ordinary``) twin is also in ``images``.

    Twins share ``group``, ``isa``, ``opt`` and ``profile`` (absent on both counts as equal).
    Images without a lane are never dropped. Returns the kept images and the
    ``(dropped, twin)`` stem pairs, both sorted by stem.
    """
    hosted: dict[tuple, str] = {}
    for img in sorted(images, key=lambda i: i.stem):
        if img.lane == "ordinary" and (img.corpus or {}).get("group") is not None:
            hosted.setdefault(_twin_key(img), img.stem)
    kept, skipped = [], []
    for img in images:
        twin = hosted.get(_twin_key(img)) if img.lane == "nolibc" else None
        if twin is not None:
            skipped.append((img.stem, twin))
        else:
            kept.append(img)
    return kept, sorted(skipped)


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


def parse_images_per_seed(spec: str) -> int | None | dict[str, int | None]:
    """``all``, ``K``, or ``tier=VALUE,...`` (VALUE ``all`` or ``K``) into ``None``, ``K`` or a dict."""
    def one(text: str, label: str) -> int | None:
        text = text.strip()
        if text == "all":
            return None
        value = _int(text, label)
        if value == 0:
            raise UsageError(f"{label} must be 'all' or a positive integer")
        return value

    if "=" not in spec:
        return one(spec, "--images-per-seed")
    per_tier: dict[str, int | None] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        tier, sep, value = part.partition("=")
        tier = tier.strip()
        if not sep or not tier:
            raise UsageError(f"--images-per-seed: expected tier=VALUE, got {part!r}")
        if tier in per_tier:
            raise UsageError(f"--images-per-seed: tier {tier!r} given twice")
        per_tier[tier] = one(value, f"--images-per-seed {tier}")
    if not per_tier:
        raise UsageError("--images-per-seed: empty per-tier list")
    return per_tier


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
    p.add_argument("--images", default=None, metavar="STEM,...",
                   help="only these image stems (after the other filters; each must exist), e.g. to "
                        "write one image of a fresh encoding of make_training_data.py --fresh-encodings")
    p.add_argument("--profiles", default=None, metavar="NAME,...",
                   help="build profiles to include (default: all; a sidecar without one is gcc-base)")
    p.add_argument("--compilers", default=None, metavar="NAME,...",
                   help="compilers to include, e.g. clang,gcc (default: all; a sidecar without one is gcc)")
    p.add_argument("--images-per-seed", default="all", metavar="all|K|TIER=VALUE,...",
                   help="deterministic per-seed image subset: all, K over the whole corpus, or "
                        "per tier (e.g. pretraining=all,purposeful=40; unlisted tiers keep all; "
                        "images without a tier are 'untiered') (default all)")
    p.add_argument("--skip-nolibc-twins", action="store_true",
                   help="in non-randomized encodings and the identity lane, drop a nolibc-lane image "
                        "whose hosted twin (same group, isa, opt, profile) is in the selected set")
    p.add_argument("--mapping-compression", choices=("gzip", "none"), default=None,
                   help="truth/mappings form: gzip (<stem>.json.gz) or none (<stem>.json); default "
                        "gzip, and none with --sleigh, which cannot compress")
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
               randomize_mode: str, k: int | None | dict[str, int | None], include_identity: bool,
               log=print, skip_nolibc_twins: bool = False) -> list[Task]:
    """All encodings to produce, in a fixed order.

    ``k`` is the ``--images-per-seed`` value (see ``select_for_seed``). With
    ``skip_nolibc_twins`` the plain (non-randomized) batches and the identity lane drop nolibc
    images whose hosted twin is in the same batch; randomized batches are unchanged.
    """
    tasks: list[Task] = []

    def plain(batch: Sequence[Image]) -> tuple[list[Image], tuple[tuple[str, str], ...]]:
        if not skip_nolibc_twins:
            return list(batch), ()
        kept, skipped = drop_nolibc_twins(batch)
        return kept, tuple(skipped)

    if include_identity:
        kept, skipped = plain(images)
        tasks.append(Task(IDENTITY_DIR, None, None, False, tuple(kept), skipped))
    variants = {"off": (False,), "on": (True,), "both": (False, True)}[randomize_mode]
    if True in variants and 0 in levels:
        log("note: randomized geometry is not available at level 0; skipping s*-l0-r")
    for seed in seeds:
        chosen = select_for_seed(images, seed, k)
        plain_batch, plain_skipped = plain(chosen)
        for level in levels:
            for randomize in variants:
                if randomize and level == 0:
                    continue
                if randomize:
                    batch, skipped = [img for img in chosen if img.randomize_ok], ()
                else:
                    batch, skipped = plain_batch, plain_skipped
                name = dir_name(seed, level, randomize)
                if not batch:
                    log(f"note: {name}: no randomize-eligible images in this seed's subset; skipped")
                    continue
                tasks.append(Task(name, seed, level, randomize, tuple(batch), skipped))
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


def _stage_skipped_twins(task: Task, stage: Path) -> None:
    if task.skipped_twins:
        rows = [{"image": stem, "twin": twin} for stem, twin in task.skipped_twins]
        _write(stage / SKIPPED_TWINS_FILE, json.dumps(rows, indent=2, sort_keys=True) + "\n")


def compress_mapping(text: str) -> bytes:
    """Reproducible gzip of a mapping document (fixed level, mtime 0, no file name)."""
    return gzip.compress(text.encode("utf-8"), compresslevel=MAPPING_GZIP_LEVEL, mtime=0)


def analyze_source(stem: str, data: bytes, code_map: Any, level: int) -> Any:
    """``analyze_image`` of one source image, naming the image when it fails."""
    try:
        return analyze_image(data, code_map, level=level)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"image {stem}: {exc}") from exc


def _analyze(task: Task) -> list[tuple[Image, bytes, Any, frozenset[int]]]:
    """Load and analyze every image of the batch, naming the image that fails.

    Returns ``(image, bytes, code map, used registers)`` per image. Only the used registers of
    each analysis are kept: the full analysis (decoded instructions, about 9 MB per corpus
    image) is not needed afterwards, and holding it for a whole batch took ~6.6 GB per worker.
    """
    out = []
    for img in task.images:
        data = Path(img.bin_path).read_bytes()
        try:
            cm = load_code_map(img.sidecar_path)
            analysis = analyze_image(data, cm, level=task.level)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"image {img.stem} ({img.bin_path}): {exc}") from exc
        out.append((img, data, cm, frozenset(analysis.used_registers)))
    return out


def encoding_mapping(seed: int, level: int, randomize: bool, used_registers: Any) -> Any:
    """The mapping of one encoding directory: ``used_registers`` is the union over its batch
    (ignored by ordinary geometry; a randomized encoding selects its registers from it)."""
    return build_mapping(seed, level=level, randomize=randomize,
                         used_registers=tuple(sorted(set(used_registers))))


@dataclass(frozen=True)
class ScrambledImage:
    """One image under one mapping: what ``_stage_scrambled`` writes for it.

    ``data`` is ``blind/<stem>.bin``; ``mapping_text()`` is the ``truth/mappings`` document
    (before compression); ``result`` is the ``transform_image`` result it is made from.
    """

    stem: str
    data: bytes
    mapping: Any
    result: Any
    input_info: dict[str, Any]
    output_info: dict[str, Any]

    @property
    def language_id(self) -> str:
        return language_id(self.mapping)

    def mapping_text(self) -> str:
        return mapping_to_json(
            self.mapping,
            input_info=self.input_info,
            output_info=self.output_info,
            code_ranges=self.result.code_ranges,
            input_code_ranges=self.result.input_code_ranges,
            image=self.result.image,
        )


def transform_one(stem: str, data: bytes, code_map: Any, mapping: Any, *, analysis: Any = None,
                  where: str | None = None) -> ScrambledImage:
    """Transform one source image under ``mapping`` (``where`` names it in errors)."""
    try:
        result = transform_image(data, mapping, code_map, analysis=analysis)
    except ValueError as exc:
        raise ValueError(f"image {stem} ({where or stem}): {exc}") from exc
    return ScrambledImage(
        stem=stem, data=result.data, mapping=mapping, result=result,
        input_info={"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)},
        output_info={"sha256": hashlib.sha256(result.data).hexdigest(), "size": len(result.data)})


def scramble_image(stem: str, data: bytes, code_map: Any, seed: int, level: int, randomize: bool, *,
                   analysis: Any = None) -> ScrambledImage:
    """Scramble one image as the one-image encoding ``s<seed>-l<level>[-r]`` would.

    The result's bytes and mapping text are those ``scramble_corpus.py --seeds SEED --levels
    LEVEL --randomize on|off --images STEM`` writes (the batch is this image alone, so a
    randomized encoding's registers come from this image's used registers). ``analysis`` (of
    ``data`` with ``code_map``; the analysis does not depend on the level) may be passed to
    reuse it across encodings.
    """
    if analysis is None:
        analysis = analyze_source(stem, data, code_map, level)
    mapping = encoding_mapping(seed, level, randomize, analysis.used_registers)
    return transform_one(stem, data, code_map, mapping, analysis=analysis)


def _stage_scrambled(task: Task, stage: Path, compression: str = "gzip") -> None:
    """Reproduce scramble_batch's files (minus truth/sleigh) via the public pipeline.

    With ``compression="none"`` the files are identical to scramble_batch's; with ``"gzip"``
    each mapping is ``compress_mapping`` of the same text, at ``<stem>.json.gz``.
    """
    analyzed = _analyze(task)
    used: set[int] = set()
    for _, _, _, image_used in analyzed:
        used.update(image_used)
    mapping = encoding_mapping(task.seed, task.level, task.randomize, used)
    binaries = []
    for img, data, cm, _ in analyzed:
        scrambled = transform_one(img.stem, data, cm, mapping, where=img.bin_path)
        _write(stage / "blind" / f"{img.stem}.bin", scrambled.data)
        text = scrambled.mapping_text()
        rel = f"truth/mappings/{img.stem}{MAPPING_SUFFIX[compression]}"
        _write(stage / rel, compress_mapping(text) if compression == "gzip" else text)
        binaries.append({
            "blind": f"blind/{img.stem}.bin",
            "code_ranges": [list(r) for r in scrambled.result.code_ranges],
            "input": scrambled.input_info,
            "mapping": rel,
            "name": img.stem,
            "output": scrambled.output_info,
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


def run_task(task: Task, out_root: str, sleigh: bool,
             compression: str = "gzip") -> tuple[str, str | None]:
    """Produce one output directory. Returns ``(dir, error message or None)``.

    ``compression`` applies to the public pipeline only; ``sleigh`` always writes ``.json``.
    """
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
            _stage_scrambled(task, stage, compression)
        _stage_skipped_twins(task, stage)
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
            row = {"dir": IDENTITY_DIR, "seed": None, "scrambler_level": None,
                   "randomize": False, "level": "L0", "language_id": None, "images": stems}
            encodings.append(((0,), _with_skipped_twins(row, child)))
            continue
        m = DIR_RE.match(child.name)
        manifest = _load_json(child / "truth" / "manifest.json") if m else None
        if not isinstance(manifest, dict) or manifest.get("format") != BATCH_FORMAT:
            continue
        stems = sorted(b["name"] for b in manifest["binaries"])
        for b in manifest["binaries"]:
            note(b["name"], b["input"]["sha256"], b["input"]["size"])
        seed, level, randomize = manifest["seed"], manifest["level"], manifest["randomize"]
        encodings.append(((1, seed, level, randomize), _with_skipped_twins({
            "dir": child.name, "seed": seed, "scrambler_level": level, "randomize": randomize,
            "level": DESIGN_LEVEL[level], "language_id": manifest["language_id"], "images": stems,
        }, child)))
    encodings.sort(key=lambda e: e[0])
    return {
        "format": INDEX_FORMAT,
        "scrambler_rev": rev,
        "corpus_sha256": corpus_hash(images),
        "encodings": [e for _, e in encodings],
        "images": {stem: image_rows[stem] for stem in sorted(image_rows)},
    }


def _with_skipped_twins(row: dict[str, Any], enc_dir: Path) -> dict[str, Any]:
    """Add ``skipped_nolibc_twins`` to an index row when the directory recorded any."""
    skipped = _load_json(enc_dir / SKIPPED_TWINS_FILE)
    if isinstance(skipped, list) and skipped:
        row["skipped_nolibc_twins"] = skipped
    return row


def write_index(out_root: Path, index: dict[str, Any]) -> None:
    tmp = out_root / ".index.json.tmp"
    tmp.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_root / "index.json")


def _mapping_form(manifest: dict[str, Any]) -> str | None:
    """``gzip``/``none`` when every manifest mapping has that form, else None (mixed/unknown)."""
    forms = set()
    for b in manifest.get("binaries", []):
        path = str(b.get("mapping", ""))
        forms.add("gzip" if path.endswith(".json.gz") else "none" if path.endswith(".json") else None)
    return forms.pop() if len(forms) == 1 else None


def _stale(dest: Path, task: Task, compression: str | None = None) -> str | None:
    """Describe how an existing directory differs from what this run would produce.

    ``compression`` (when given) is the mapping form this run would write.
    """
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
    if compression is not None:
        form = _mapping_form(manifest)
        if form != compression:
            return f"mapping compression {form or 'mixed/unknown'} on disk, {compression} requested"
    return None


# --------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds, args.seed_file)
        levels = parse_levels(args.levels)
        isas = {s.strip() for s in args.isa.split(",") if s.strip()}
        k = parse_images_per_seed(args.images_per_seed)
        if args.sleigh and args.mapping_compression == "gzip":
            raise UsageError("--sleigh writes scramble_batch's uncompressed mappings; "
                             "it cannot be combined with --mapping-compression gzip")
        compression = args.mapping_compression or ("none" if args.sleigh else "gzip")
        if args.jobs < 1:
            raise UsageError("--jobs must be >= 1")
        if args.sleigh and not os.environ.get("SLEIGH_COMPILER_PATH"):
            raise UsageError("--sleigh needs SLEIGH_COMPILER_PATH; run: set -a; . ./.env; set +a")
        all_images = load_corpus(args.corpus)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    images = [img for img in all_images if img.isa is None or img.isa in isas]
    filters = [f"--isa {','.join(sorted(isas))}"]
    for flag, value, attr in (("--profiles", args.profiles, "profile"),
                              ("--compilers", args.compilers, "compiler")):
        if value is None:
            continue
        wanted = {s.strip() for s in value.split(",") if s.strip()}
        images = [img for img in images if getattr(img, attr) in wanted]
        filters.append(f"{flag} {','.join(sorted(wanted))}")
    if args.images is not None:
        wanted = {s.strip() for s in args.images.split(",") if s.strip()}
        unknown = sorted(wanted - {img.stem for img in all_images})
        if unknown or not wanted:
            print(f"error: --images: unknown stem(s) {unknown}" if unknown else "error: --images: empty list",
                  file=sys.stderr)
            return 2
        images = [img for img in images if img.stem in wanted]
        filters.append(f"--images {','.join(sorted(wanted))}")
    print(f"corpus: {len(all_images)} images, {len(images)} after {' '.join(filters)}")
    if not images:
        print(f"error: no images match {' '.join(f.split()[0] for f in filters)}", file=sys.stderr)
        return 2

    if isinstance(k, dict):
        tiers = {img.tier for img in images}
        unknown = sorted(t for t in k if t not in tiers)
        if unknown:
            print(f"error: --images-per-seed: tier(s) {', '.join(unknown)} match no image "
                  f"(tiers present: {', '.join(sorted(tiers))})", file=sys.stderr)
            return 2

    tasks = plan_tasks(images, seeds, levels, args.randomize, k, args.include_identity,
                       skip_nolibc_twins=args.skip_nolibc_twins)
    if args.skip_nolibc_twins:
        dropped = [t for t in tasks if t.skipped_twins]
        total = sum(len(t.skipped_twins) for t in dropped)
        print(f"skip-nolibc-twins: dropped {total} image slot(s) across {len(dropped)} "
              f"of {len(tasks)} planned encoding(s)", file=sys.stderr)
        for t in dropped:
            print(f"  {t.dir}: {len(t.skipped_twins)} nolibc image(s) with a hosted twin "
                  f"(listed in {t.dir}/{SKIPPED_TWINS_FILE} and index.json)", file=sys.stderr)
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    todo: list[Task] = []
    for task in tasks:
        dest = out_root / task.dir
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())) and not args.force:
            why = _stale(dest, task, None if task.dir == IDENTITY_DIR else compression)
            extra = f" (WARNING: {why}; use --force to regenerate)" if why else ""
            print(f"skip {task.dir}: exists{extra}")
            continue
        todo.append(task)

    failures: list[tuple[str, str]] = []
    out_s = str(out_root)
    if args.jobs == 1 or len(todo) <= 1:
        results = (run_task(t, out_s, args.sleigh, compression) for t in todo)
        for name, err in results:
            _report(name, err, failures)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_task, t, out_s, args.sleigh, compression) for t in todo]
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
