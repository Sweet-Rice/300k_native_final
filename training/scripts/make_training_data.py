#!/usr/bin/env python3
"""Turn scrambled corpus images into labeled training windows for the ViT encoder.

Input is the tree written by ``scramble_corpus.py`` (``index.json`` format
``ad-corpus-scrambled/1``); output is ``OUT/<split>/shard-NNNNN.npz`` plus ``OUT/dataset.json``.
Record arrays and label rules are documented in ``harness.corpus.windows`` and
``harness.corpus.labels``; ``dataset.json`` repeats them with every parameter, the split
assignment of seeds and program groups, per-split counts and the ladder coverage.

Splits (evaluation.md) are decided before any window is sampled:

- A held-out seed is held out at every scrambler level and randomize setting (levels of one
  seed share codebooks). A held-out program group is held out in every encoding.
- ``heldout_both``: held-out seed and group. ``heldout_encodings``: held-out seed only.
  ``heldout_programs``: held-out group only. Windows of seen seeds and groups go to ``train``,
  except a ``--seen-frac`` share drawn per window that goes to ``seen``.
- The identity lane (L0, seed null) is real RV32IMC, not a scrambler encoding, so it is never an
  encoding hold-out: its windows go to ``train``/``seen``, or to ``heldout_programs`` when the
  image's group is held out.

Exit status: 0 on success, 1 when ``--verify`` finds errors, 2 on bad arguments or inputs.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import multiprocessing
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from harness.corpus.labels import (
    CLASS_NAMES, FIELD_TYPE_NAMES, PADDING_CLASS, LoadedImage, load_identity_image,
    load_scrambled_image,
)
from harness.corpus.windows import (
    RECORD_FIELDS, ShardWriter, WindowSampler, assemble_record, load_shard, verify_record,
)

DATASET_FORMAT = "ad-training-windows/1"
INDEX_FORMAT = "ad-corpus-scrambled/1"
SPLITS = ("train", "seen", "heldout_encodings", "heldout_programs", "heldout_both")
IDENTITY_DIR = "identity"


class UsageError(Exception):
    """Invalid arguments or inputs (exit code 2)."""


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- arguments

def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="make_training_data.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--scrambled", type=Path, required=True, metavar="DIR", help="scramble_corpus.py output")
    p.add_argument("--out", type=Path, required=True, metavar="DIR", help="output directory (must be empty)")
    p.add_argument("--window-bytes", type=int, default=1024)
    p.add_argument("--align", type=int, default=8, help="window/chunk alignment and chunk size quantum")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--windows-per-image", type=int, metavar="N",
                      help="random windows per (encoding, image) (default 64)")
    mode.add_argument("--stride", type=int, metavar="BYTES", help="sliding single-chunk windows")
    p.add_argument("--max-chunks", type=int, default=1, metavar="K",
                   help="random windows pack 1..K chunks of one image")
    p.add_argument("--min-code-rows", type=float, default=0.5, metavar="FRAC",
                   help="minimum share of window rows that are code")
    p.add_argument("--exclude-origin", action="append", default=[], metavar="ORIGIN",
                   help="skip windows whose code rows are mostly from regions of this origin (repeatable)")
    p.add_argument("--heldout-seeds", default="0", metavar="FRAC|FILE")
    p.add_argument("--heldout-programs", default="0", metavar="FRAC|FILE")
    p.add_argument("--seen-frac", type=float, default=0.05, metavar="FRAC",
                   help="share of seen-seed, seen-program windows routed to the 'seen' split")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=4096)
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1, help="worker processes for building and for verify")
    p.add_argument("--verify", action="store_true", help="verify every shard after writing")
    p.add_argument("--verify-only", action="store_true", help="only verify an existing --out")
    args = p.parse_args(argv)
    if args.stride is None and args.windows_per_image is None:
        args.windows_per_image = 64
    if args.align <= 0 or args.align % 2:
        raise UsageError("--align must be a positive multiple of 2")
    if args.window_bytes <= 0 or args.window_bytes % args.align:
        raise UsageError("--window-bytes must be a positive multiple of --align")
    if args.stride is not None and (args.stride <= 0 or args.stride % args.align):
        raise UsageError("--stride must be a positive multiple of --align")
    if args.windows_per_image is not None and args.windows_per_image < 0:
        raise UsageError("--windows-per-image must be >= 0")
    if not 1 <= args.max_chunks <= min(255, args.window_bytes // args.align):
        raise UsageError("--max-chunks must be in 1..min(255, window_bytes/align)")
    if not 0 <= args.min_code_rows <= 1 or not 0 <= args.seen_frac <= 1:
        raise UsageError("--min-code-rows and --seen-frac must be in [0, 1]")
    if args.shard_size <= 0 or args.jobs <= 0:
        raise UsageError("--shard-size and --jobs must be positive")
    return args


def _holdout(spec: str, universe: list, kind: str, rng: np.random.Generator) -> tuple[list, dict[str, Any]]:
    """Resolve FRAC|FILE into the held-out members of ``universe`` (sorted)."""
    path = Path(spec)
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        try:
            items = json.loads(text)
            if not isinstance(items, list):
                raise ValueError
        except ValueError:
            items = text.split()
        if kind == "seed":
            try:
                items = [int(x) for x in items]
            except (TypeError, ValueError):
                raise UsageError(f"{spec}: held-out seeds must be integers") from None
        else:
            items = [str(x) for x in items]
        held = sorted(set(items) & set(universe))
        return held, {"source": "file", "file": str(spec), "listed": sorted(set(items)),
                      "absent_from_input": sorted(set(items) - set(universe))}
    try:
        frac = float(spec)
    except ValueError:
        raise UsageError(f"held-out {kind}s {spec!r} is neither a fraction nor a file") from None
    if not 0 <= frac <= 1:
        raise UsageError(f"held-out {kind} fraction {frac} is outside [0, 1]")
    n = len(universe)
    count = int(round(frac * n))
    if frac > 0 and count == 0 and n >= 2:
        count = 1
    if n >= 2:
        count = min(count, n - 1)  # keep at least one seen member
    order = list(rng.permutation(n)) if n else []
    held = sorted(universe[i] for i in order[:count])
    return held, {"source": "fraction", "fraction": frac}


# --------------------------------------------------------------------------- planning

def _design_level(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value[:1] in "Ll" and value[1:].isdigit():
        return int(value[1:])
    raise UsageError(f"unrecognized ladder level {value!r}")


def load_index(scrambled: Path) -> dict[str, Any]:
    path = scrambled / "index.json"
    if not path.is_file():
        raise UsageError(f"{path} not found")
    index = json.loads(path.read_text(encoding="utf-8"))
    if index.get("format") != INDEX_FORMAT:
        raise UsageError(f"{path}: format {index.get('format')!r} != {INDEX_FORMAT!r}")
    return index


def plan(index: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Image and encoding tables, split assignment and one task per (encoding, image)."""
    stems = sorted(index["images"])
    images = []
    for image_id, stem in enumerate(stems):
        corpus = index["images"][stem].get("corpus") or {}
        images.append({
            "image_id": image_id, "stem": stem, "group": corpus.get("group") or stem,
            "sha256": index["images"][stem].get("sha256"), "size": index["images"][stem].get("size"),
            "excluded_ranges": [list(r) for r in corpus.get("excluded_ranges") or []],
            "regions": corpus.get("regions") or [],
        })
    by_stem = {img["stem"]: img for img in images}
    rows = []
    for row in index["encodings"]:
        identity = row["seed"] is None
        rows.append({
            "dir": row["dir"], "identity": identity,
            "seed": -1 if identity else int(row["seed"]),
            "scrambler_level": -1 if identity else int(row["scrambler_level"]),
            "randomize": bool(row.get("randomize", False)),
            "level": _design_level(row["level"]), "language_id": row.get("language_id"),
            "images": sorted(row["images"]),
        })
        for stem in row["images"]:
            if stem not in by_stem:
                raise UsageError(f"encoding {row['dir']} lists unknown image {stem!r}")

    # Two directories with one language_id are one ISA, so the same source image has identical
    # bytes and labels in both (e.g. scrambler level 1 whose parcel order came out little-endian
    # equals level 0 of the same seed). Count each (ISA, image) once: keep the lowest scrambler
    # level (then seed, randomize, dir) and drop the duplicate's already-covered images.
    kept, skipped_encodings = [], []
    covered: dict[str, tuple[str, set[str]]] = {}
    for enc in sorted(rows, key=lambda e: (e["scrambler_level"], e["seed"], e["randomize"], e["dir"])):
        lang = enc["language_id"]
        if enc["identity"] or lang is None:
            kept.append(enc)
            continue
        if lang not in covered:
            covered[lang] = (enc["dir"], set(enc["images"]))
            kept.append(enc)
            continue
        first_dir, first_images = covered[lang]
        duplicate = [s for s in enc["images"] if s in first_images]
        remaining = [s for s in enc["images"] if s not in first_images]
        skipped_encodings.append({
            "dir": enc["dir"], "seed": enc["seed"], "scrambler_level": enc["scrambler_level"],
            "randomize": enc["randomize"], "language_id": lang, "duplicate_of": first_dir,
            "reason": "duplicate_language_id", "skipped_images": len(duplicate),
            "kept_images": len(remaining)})
        if remaining:
            first_images.update(remaining)
            kept.append({**enc, "images": remaining})
    encodings = []
    for enc in sorted(kept, key=lambda e: e["dir"]):
        encodings.append({"encoding_id": len(encodings), **enc})
    skipped_encodings.sort(key=lambda e: e["dir"])

    split_rng = np.random.default_rng(args.split_seed)
    seeds = sorted({e["seed"] for e in encodings if not e["identity"]})
    groups = sorted({img["group"] for img in images})
    held_seeds, seed_info = _holdout(args.heldout_seeds, seeds, "seed", split_rng)
    held_groups, group_info = _holdout(args.heldout_programs, groups, "group", split_rng)
    held_seed_set, held_group_set = set(held_seeds), set(held_groups)

    tasks = []
    for enc in encodings:
        for stem in enc["images"]:
            img = by_stem[stem]
            seed_out = not enc["identity"] and enc["seed"] in held_seed_set
            group_out = img["group"] in held_group_set
            if seed_out and group_out:
                split = "heldout_both"
            elif seed_out:
                split = "heldout_encodings"
            elif group_out:
                split = "heldout_programs"
            else:
                split = None  # train / seen, drawn per window
            tasks.append({"encoding": enc, "image": img, "split": split})
    splits = {
        "seeds": {"heldout": held_seeds, "seen": [s for s in seeds if s not in held_seed_set], **seed_info},
        "groups": {"heldout": held_groups, "seen": [g for g in groups if g not in held_group_set],
                   **group_info},
        "seen_frac": args.seen_frac,
        "identity_lane": ("Seed null (L0, real RV32IMC) is not an encoding hold-out: its windows go to "
                          "train/seen, or heldout_programs when the image's group is held out."),
        "rule": ("heldout_both = held-out seed and group; heldout_encodings = held-out seed; "
                 "heldout_programs = held-out group; otherwise train, except a seen_frac share of "
                 "windows drawn per window into seen. A held-out seed is held out at every "
                 "scrambler level and randomize setting."),
    }
    return {"images": images, "encodings": encodings, "tasks": tasks, "splits": splits,
            "skipped_encodings": skipped_encodings}


# --------------------------------------------------------------------------- per-task work

def load_image(scrambled: Path, enc: dict[str, Any], stem: str) -> LoadedImage:
    base = scrambled / enc["dir"]
    if enc["identity"]:
        return load_identity_image(base / "blind" / f"{stem}.bin",
                                   base / "truth" / "ranges" / f"{stem}.ranges.json")
    return load_scrambled_image(base / "blind" / f"{stem}.bin", base / "truth" / "mappings" / f"{stem}.json")


def _task_key(enc_dir: str, stem: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{enc_dir}\0{stem}".encode()).digest()[:8], "little")


def run_task(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    task, params = job
    enc, img = task["encoding"], task["image"]
    loaded = load_image(Path(params["scrambled"]), enc, img["stem"])
    excluded = loaded.offsets.map_ranges(img["excluded_ranges"])
    origin_src = [(r["start"], r["end"]) for r in img["regions"] if r.get("origin") in params["exclude_origin"]]
    origin = loaded.offsets.map_ranges(origin_src)
    sampler = WindowSampler(loaded.labels, excluded=excluded, origin_excluded=origin,
                            window_bytes=params["window_bytes"], align=params["align"],
                            min_code_frac=params["min_code_rows"])
    key = _task_key(enc["dir"], img["stem"])
    if params["stride"] is not None:
        windows, stats = sampler.stride(params["stride"])
    else:
        rng = np.random.default_rng([params["rng_seed"], key, 0])
        windows, stats = sampler.sample(rng, params["windows_per_image"], params["max_chunks"])
    if len(loaded.labels.data) < params["window_bytes"]:
        stats = {**stats, "image_too_small": 1}
    split_rng = np.random.default_rng([params["rng_seed"], key, 1])
    meta = {"level": enc["level"], "seed": enc["seed"], "scrambler_level": enc["scrambler_level"],
            "randomize": enc["randomize"], "image_id": img["image_id"], "encoding_id": enc["encoding_id"]}
    out = []
    lengths = np.zeros(5, dtype=np.int64)
    for chunks in windows:
        record = assemble_record(loaded.labels, chunks, max_chunks=params["max_chunks"], meta=meta)
        draw = split_rng.random()
        split = task["split"] or ("seen" if draw < params["seen_frac"] else "train")
        lengths += np.bincount(record["length"], minlength=5)[:5]
        out.append((split, record))
    mapping = loaded.encoding.mapping
    return {"records": out, "stats": stats, "lengths": lengths.tolist(),
            "register_count": len(mapping.registers) if mapping is not None and mapping.randomize else None}


# --------------------------------------------------------------------------- dataset.json

LADDER_RUNGS = [
    {"rung": "L0", "design": "real RISC-V (RV32IMC)", "lane": "identity copy of the source image",
     "status": "covered"},
    {"rung": "L1", "design": "opcode/funct values, register numbering", "lane": "scrambler --level 0",
     "status": "present"},
    {"rung": "L1", "design": "endianness", "lane": "scrambler --level 1 (byte order inside each 16-bit parcel)",
     "status": "present (parcel order only; data stays little-endian)"},
    {"rung": "L2", "design": "field moves, same in every format", "lane": "scrambler --level 2", "status": "present"},
    {"rung": "L3", "design": "positions differ per format", "lane": "scrambler --level 3", "status": "present"},
    {"rung": "L4", "design": "scattered bits", "lane": "scrambler --level 4", "status": "present"},
    {"rung": "L1-L4 randomized", "design": "register count 8-64, widths, 16-64-bit lengths",
     "lane": "scrambler --randomize at levels 1-4", "status": "present, with the limits below"},
]
LADDER_LIMITS = [
    "Low register counts are unreachable with compiled code: the count is at least the number of "
    "registers the batch uses (about 30 for compiled RV32).",
    "Length and tag bits sit at the same place in every encoding (bits 0-1 ordinary, 0-6 randomized); "
    "the design docs only require them fixed within an encoding, so a model can learn the position.",
    "--randomize rejects most normally linked images (linker relaxation, undecodable words in "
    "executable sections), so the randomized lane is narrow.",
    "The same seed at different levels shares codebooks, so encoding hold-outs hold out whole seeds.",
]


def record_format(window_bytes: int, max_chunks: int) -> dict[str, Any]:
    return {name: {"dtype": np.dtype(dtype).name, "shape": list(shape)}
            for name, (dtype, shape) in RECORD_FIELDS(window_bytes, max_chunks).items()}


def label_enums() -> dict[str, Any]:
    return {
        "field_type": {str(i): name for i, name in enumerate(FIELD_TYPE_NAMES)},
        "field_type_notes": (
            "selector -> 0, register -> 1, immediate -> 2 (includes shamt and FENCE fm/pred/succ), "
            "reserved -> 0, every bit of a layout's fixed_mask (randomized length/format tags, unused "
            "bits) -> 0, not code -> 4. Type 3 (other variable) is unused: no field kind maps to it."),
        "field_id_notes": (
            "Index of the field in its source format's canonical field order (harness.scrambler.isa."
            "FORMATS); bits of one split field share one id; fixed_mask bits share one id equal to the "
            "number of source fields; -1 for not code. Ids are per instruction."),
        "bit_index": "16 * row + grid bit; row = 2 bytes read little-endian; column c = grid bits 4c+3:4c",
        "instr_class": list(CLASS_NAMES),
        "instr_class_notes": (f"Index of spec_id in harness.scrambler.isa.INSTRUCTIONS; padding.nop = "
                              f"{PADDING_CLASS}; -1 on non-start rows. Ids are the same in every encoding; "
                              "training.md compares them within a window only."),
        "level": {str(i): f"L{i}" for i in range(5)},
        "level_notes": "identity -> L0; scrambler level 0 and 1 -> L1; 2 -> L2; 3 -> L3; 4 -> L4",
        "cut_instructions": (
            "The design docs are silent. Bits keep their true labels; an instruction that began before "
            "a chunk has no start row in it (head_rows counts those leading rows, 0-3); one that runs "
            "past the chunk end keeps its start row and true length."),
        "chunks": ("A window packs 1..max_chunks align-sized-multiple chunks of one image under one "
                   "encoding, concatenated in order; chunk_id per row; head_rows and offset per chunk."),
    }


def dataset_document(args, index, planned, counts, stats, coverage, shards) -> dict[str, Any]:
    params = {
        "window_bytes": args.window_bytes, "align": args.align,
        "windows_per_image": args.windows_per_image, "stride": args.stride,
        "max_chunks": args.max_chunks, "min_code_rows": args.min_code_rows,
        "exclude_origin": sorted(set(args.exclude_origin)), "heldout_seeds": args.heldout_seeds,
        "heldout_programs": args.heldout_programs, "seen_frac": args.seen_frac,
        "split_seed": args.split_seed, "shard_size": args.shard_size, "rng_seed": args.rng_seed,
    }
    encodings = [{k: v for k, v in e.items() if k != "images"} | {"image_count": len(e["images"])}
                 for e in planned["encodings"]]
    images = [{k: img[k] for k in ("image_id", "stem", "group", "sha256", "size")} for img in planned["images"]]
    return {
        "format": DATASET_FORMAT,
        "parameters": params,
        "source": {"index_format": index.get("format"), "scrambler_rev": index.get("scrambler_rev"),
                   "corpus_sha256": index.get("corpus_sha256")},
        "record_format": record_format(args.window_bytes, args.max_chunks),
        "labels": label_enums(),
        "images": images,
        "encodings": encodings,
        "splits": planned["splits"],
        "counts": counts,
        "ordering": ("Records are written in (encoding dir, image stem, sampling) order, not shuffled; "
                     "loaders should shuffle across shards."),
        "shards": shards,
        "skipped": stats,
        "skipped_encodings": planned["skipped_encodings"],
        "skipped_notes": (
            "Window-sampling counters count rejected draws; duplicate_language_id counts (encoding, "
            "image) pairs dropped because an encoding with the same language_id (same ISA, so "
            "identical bytes and labels) already covers the image; the lowest scrambler level is "
            "kept. skipped_encodings lists each affected directory."),
        "ladder_coverage": {"rungs": LADDER_RUNGS, "limits": LADDER_LIMITS, "observed": coverage},
    }


# --------------------------------------------------------------------------- main build

def build(args: argparse.Namespace) -> dict[str, Any]:
    index = load_index(args.scrambled)
    planned = plan(index, args)
    if args.out.exists() and any(args.out.iterdir()):
        raise UsageError(f"--out {args.out} exists and is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    params = {"scrambled": str(args.scrambled), "window_bytes": args.window_bytes, "align": args.align,
              "stride": args.stride, "windows_per_image": args.windows_per_image,
              "max_chunks": args.max_chunks, "min_code_rows": args.min_code_rows,
              "exclude_origin": frozenset(args.exclude_origin), "seen_frac": args.seen_frac,
              "rng_seed": args.rng_seed}
    writers = {s: ShardWriter(args.out / s, args.shard_size, args.window_bytes, args.max_chunks) for s in SPLITS}
    counts = {s: {"windows": 0, "by_level": {f"L{i}": 0 for i in range(5)}} for s in SPLITS}
    stats: dict[str, int] = {}
    duplicates = sum(e["skipped_images"] for e in planned["skipped_encodings"])
    if duplicates:
        stats["duplicate_language_id"] = duplicates  # (encoding, image) pairs, see skipped_encodings
        for e in planned["skipped_encodings"]:
            log(f"skip {e['dir']}: language_id duplicates {e['duplicate_of']} "
                f"({e['skipped_images']} images skipped, {e['kept_images']} kept)")
    coverage = {"windows_by_level": {f"L{i}": 0 for i in range(5)}, "windows_by_lane": {},
                "start_rows_by_length_parcels": {str(n): 0 for n in range(1, 5)},
                "randomized_register_counts": {}}
    jobs = [(task, params) for task in planned["tasks"]]
    if args.jobs > 1:
        pool = multiprocessing.get_context("fork").Pool(args.jobs)
        results = pool.imap(run_task, jobs, chunksize=1)
    else:
        pool = None
        results = map(run_task, jobs)
    try:
        for (task, _), result in zip(jobs, results):
            enc = task["encoding"]
            for split, record in result["records"]:
                writers[split].add(record)
                counts[split]["windows"] += 1
                counts[split]["by_level"][f"L{enc['level']}"] += 1
                coverage["windows_by_level"][f"L{enc['level']}"] += 1
                lane = "identity" if enc["identity"] else f"scrambler-l{enc['scrambler_level']}" + (
                    "-r" if enc["randomize"] else "")
                coverage["windows_by_lane"][lane] = coverage["windows_by_lane"].get(lane, 0) + 1
            for n in range(1, 5):
                coverage["start_rows_by_length_parcels"][str(n)] += int(result["lengths"][n])
            if result["register_count"] is not None:
                coverage["randomized_register_counts"].setdefault(enc["dir"], [])
                coverage["randomized_register_counts"][enc["dir"]].append(result["register_count"])
            for k, v in result["stats"].items():
                stats[k] = stats.get(k, 0) + int(v)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    shards = {}
    for split, writer in writers.items():
        writer.flush()
        shards[split] = writer.shards
    for d, values in coverage["randomized_register_counts"].items():
        coverage["randomized_register_counts"][d] = sorted(set(values))
    coverage["levels_without_windows"] = [k for k, v in coverage["windows_by_level"].items() if not v]
    document = dataset_document(args, index, planned, counts, dict(sorted(stats.items())), coverage, shards)
    (args.out / "dataset.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    total = sum(c["windows"] for c in counts.values())
    log(f"wrote {total} windows: " + ", ".join(f"{s}={counts[s]['windows']}" for s in SPLITS))
    return document


# --------------------------------------------------------------------------- verification

VERIFY_ERROR_LIMIT = 200  # verify stops after the record that takes the error list past this
VERIFY_SLICE_RECORDS = 256  # records per parallel verify task (cut at (encoding, image) run boundaries)


class RecordVerifier:
    """Per-record checks of one dataset; holds the decoded dataset.json and an image cache.

    ``check_slice`` returns the shard's record count and the error messages of each record of
    the slice, in record order. Serial and parallel verify run these same checks; ``verify``
    collects their results in shard and record order.
    """

    def __init__(self, out: Path, scrambled: Path):
        self.out = out
        self.scrambled = scrambled
        self.document = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
        params = self.document["parameters"]
        self.window_bytes, self.align, self.max_chunks = params["window_bytes"], params["align"], params["max_chunks"]
        self.encodings = self.document["encodings"]
        self.images = self.document["images"]
        self.held_seeds = set(self.document["splits"]["seeds"]["heldout"])
        self.held_groups = set(self.document["splits"]["groups"]["heldout"])
        self.resolve = functools.lru_cache(maxsize=8)(self._load)

    def _load(self, encoding_id: int, image_id: int) -> LoadedImage:
        return load_image(self.scrambled, self.encodings[encoding_id], self.images[image_id]["stem"])

    def check_slice(self, task: tuple[str, str, int, int | None]):
        """``(split, shard name, first, end)`` -> (shard record count, lazy per-record message lists).

        ``end`` None means the end of the shard.
        """
        split, name, first, end = task
        shard = load_shard(self.out / split / name)
        n = len(shard["bytes"])
        stop = n if end is None else min(end, n)
        return n, (self.check_record(split, name, i, {k: v[i] for k, v in shard.items()})
                   for i in range(first, stop))

    def check_record(self, split: str, name: str, i: int, record: dict[str, np.ndarray]) -> list[str]:
        errors: list[str] = []
        enc = self.encodings[int(record["encoding_id"])]
        img = self.images[int(record["image_id"])]
        seed_out = not enc["identity"] and enc["seed"] in self.held_seeds
        group_out = img["group"] in self.held_groups
        want = ("heldout_both" if seed_out and group_out else "heldout_encodings" if seed_out
                else "heldout_programs" if group_out else None)
        if (want or "train") != split and not (want is None and split == "seen"):
            errors.append(f"{split}/{name}[{i}]: seed/group assignment says {want or 'train/seen'}")
        try:
            loaded = self.resolve(int(record["encoding_id"]), int(record["image_id"]))
        except ValueError as exc:
            errors.append(f"{split}/{name}[{i}]: cannot load image: {exc}")
            return errors
        for msg in verify_record(record, window_bytes=self.window_bytes, align=self.align,
                                 max_chunks=self.max_chunks, encoding_meta=enc, image=loaded):
            errors.append(f"{split}/{name}[{i}] ({enc['dir']}/{img['stem']}): {msg}")
        return errors


def _slices(path: Path) -> list[tuple[int, int | None]]:
    """Cut one shard into record ranges of about VERIFY_SLICE_RECORDS at (encoding, image) changes.

    Records of one (encoding, image) are contiguous in a shard, so cutting where the pair
    changes keeps each image loaded by one worker. A run longer than the target is cut anyway.
    A shard that cannot be read is one range; its worker then raises the error ``verify``
    would raise serially, at the same point of the replay.
    """
    try:
        with np.load(path, allow_pickle=False) as z:
            pairs = np.stack([z["encoding_id"], z["image_id"]], axis=1)
    except Exception:  # any read error is raised again by the worker that loads the shard
        return [(0, None)]
    n = len(pairs)
    starts = [0] + [int(i) for i in np.flatnonzero((pairs[1:] != pairs[:-1]).any(axis=1)) + 1] + [n]
    ranges: list[tuple[int, int | None]] = []
    first = 0
    for a, b in zip(starts, starts[1:]):
        if a > first and b - first > VERIFY_SLICE_RECORDS:
            ranges.append((first, a))
            first = a
        while b - first > VERIFY_SLICE_RECORDS:
            ranges.append((first, first + VERIFY_SLICE_RECORDS))
            first += VERIFY_SLICE_RECORDS
    ranges.append((first, None))
    return ranges


_VERIFIER: RecordVerifier | None = None  # per worker process, set by _verify_init


def _verify_init(verifier: RecordVerifier) -> None:
    global _VERIFIER
    _VERIFIER = verifier  # inherited through fork, not pickled; each worker fills its own cache


def _verify_slice(task: tuple[str, str, int, int | None]) -> tuple[int, list[list[str]]]:
    n, records = _VERIFIER.check_slice(task)
    return n, list(records)


def verify(out: Path, scrambled: Path, jobs: int = 1) -> list[str]:
    """Verify every shard listed in ``out/dataset.json``; return error messages (empty = pass).

    With ``jobs`` > 1 the records are checked in a fork pool, in slices of shards, and the
    results are collected in shard and record order, so the messages, their order and the
    error limit are those of the serial run.
    """
    verifier = RecordVerifier(out, scrambled)
    document = verifier.document
    shard_size = document["parameters"]["shard_size"]
    listed = {split: document["shards"].get(split, []) for split in SPLITS}
    # Record ranges of each listed shard, in replay order; serially a shard is one range.
    ranges = {(split, index): _slices(out / split / name) if jobs > 1 else [(0, None)]
              for split in SPLITS for index, name in enumerate(listed[split])}
    tasks = [(split, name, first, end) for split in SPLITS for index, name in enumerate(listed[split])
             for first, end in ranges[split, index]]
    if jobs > 1:
        pool = multiprocessing.get_context("fork").Pool(jobs, initializer=_verify_init,
                                                        initargs=(verifier,))
        results = pool.imap(_verify_slice, tasks, chunksize=1)
    else:
        pool = None
        results = map(verifier.check_slice, tasks)
    try:
        errors: list[str] = []
        for split in SPLITS:
            present = sorted(p.name for p in (out / split).glob("shard-*.npz")) if (out / split).is_dir() else []
            if present != sorted(listed[split]):
                errors.append(f"{split}: shards on disk {present} != dataset.json {listed[split]}")
            seen_count = 0
            for index, name in enumerate(listed[split]):
                for part in range(len(ranges[split, index])):
                    n, records = next(results)
                    if part == 0:
                        if n > shard_size:
                            errors.append(f"{split}/{name}: {n} records > shard_size")
                        seen_count += n
                    for messages in records:
                        errors.extend(messages)
                        if len(errors) > VERIFY_ERROR_LIMIT:
                            return errors
            if seen_count != document["counts"][split]["windows"]:
                errors.append(f"{split}: {seen_count} records != dataset.json count "
                              f"{document['counts'][split]['windows']}")
        return errors
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        if not args.verify_only:
            build(args)
        elif not (args.out / "dataset.json").is_file():
            raise UsageError(f"{args.out}/dataset.json not found")
    except UsageError as exc:
        log(f"error: {exc}")
        return 2
    if args.verify or args.verify_only:
        errors = verify(args.out, args.scrambled, args.jobs)
        if errors:
            for msg in errors:
                log(f"verify: {msg}")
            log(f"verify: FAILED ({len(errors)} errors)")
            return 1
        log("verify: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
