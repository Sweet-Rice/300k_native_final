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
- A held-out project (``--heldout-projects``, purposeful tier only) holds out every group of the
  project. Groups linked by a shared program-level ``related`` tag form one component and are
  held out together. A group that is not held out but shares a tag with a held-out project
  (or is named by one) is quarantined: it gets no windows in any split.
- ``--heldout-programs-tiers T,...`` restricts the ``--heldout-programs`` FRAC draw to linked
  components whose groups are all in those tiers (e.g. ``pretraining``, so purposeful projects
  are held out by project only); an explicit FILE list is not affected. When given, the tier
  list is part of ``holdout_sets`` (and so of the hold-out fingerprint).
- Source-level deduplication (plan time, through the excluded-origin share test): a source
  file (sha256) found in several projects is kept in one owner project only; ``common`` and
  ``nolibc`` sources, linked into every program of a project, are kept in one group only.

Budgeted sampling (``--target-windows N``; without it sampling is as before: ``--windows-per-image``
overlapping random windows or ``--stride``):

- No byte of an (encoding, image) is in two windows (``WindowSampler.sample_disjoint``);
  ``--verify`` checks this for budgeted datasets.
- Capacity is measured, not estimated: a pre-pass loads every train-side task and runs
  ``sample_disjoint`` unbounded with the task's own generator; the count it realises is the
  task's capacity. N is split tier -> project (``--project-cap``) -> level -> profile -> task
  (see ``allocate``) with no task asked for more than its capacity; the build pass then reruns
  the sampler with the same generator, which yields a prefix of the probed sequence, so a run
  writes exactly the placed quota (N, or N minus the reported shortfall).
- The pre-pass loads code rows only (an ordinary mapping's rows come from its validated code
  ranges); every mapping text is validated once per run (``labels.ValidatedMappings``: the
  build pass and ``--verify`` reuse the validation of byte-identical text). ``--capacity-cache
  FILE`` stores measured capacities across runs (see ``capacity_cache_key``); it never changes
  the output.
- Held-out tasks get ``min(--windows-per-image, capacity)`` disjoint windows each.
- Tier weights and ``--project-cap`` are hard limits. Level weights are soft: quota a level
  cannot fill (scarce, or no tasks in the project) moves to the project's other levels in
  proportion to their weights, then to other projects of the tier, and only then is shortfall.
  ``level_shares`` in ``dataset.json`` (and the stderr table) gives requested versus achieved
  share per level, overall and per tier; a weighted level with no available tasks is a warning.
- A run is one of: a training stage (``--emit train,seen --train-seeds ...``) or the evaluation
  set (``--emit heldout``); ``--disjoint-from`` checks a stage against earlier ones. The identity
  lane (seed -1) may be shared between stages only when both runs pass ``--share-identity``.

Fresh encodings (``--fresh-encodings``, with ``--target-windows`` and ``--emit train,seen``):

- Planning, quotas, window positions of ordinary templates and train/seen draws are those of the
  same run without the flag; the identity lane (L0) is written unchanged. Every scrambled window
  is then written in its own fresh encoding: a new seed at the template's scrambler level and
  randomize setting, applied to that window's image alone, scrambled in memory by
  ``scramble_corpus.py``'s code (``scramble_image``; ``scramble_corpus.py --seeds S --levels L
  --randomize on|off --images STEM`` writes the same image to disk). A randomized template's
  windows are each sampled in their own fresh layout.
- Seeds come from fixed per-window slots (``FRESH_SEED_SCHEME``); held-out seeds, seeds of
  --disjoint-from datasets and little-endian level-1 seeds are skipped. Every written
  language_id must be new (not another window's, not in a --disjoint-from dataset, not in the
  scrambled input); a violation stops the build with exit status 3.
- ``dataset.json`` then lists encodings in ``encodings.npz`` (one row per encoding) instead of
  inline; ``template_encodings`` is the planned list; ``fresh_encodings`` documents the scheme.
  --disjoint-from reads datasets of either shape. ``--verify`` derives every fresh encoding again
  from its recorded seed, level, randomize setting and image.

Metadata keys missing from older trees (project, tier, related, sources, ...) disable the
corresponding feature; such trees split exactly as before except for the rng streams (below).

Exit status: 0 on success, 1 when ``--verify`` finds errors, 2 on bad arguments or inputs, 3 when a
fresh-encoding rule is violated.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import multiprocessing
import os
import resource
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from harness.corpus.labels import (
    CLASS_NAMES, FIELD_TYPE_NAMES, PADDING_CLASS, CodeRows, LoadedImage, OffsetMap, ValidatedMappings,
    label_transformed_image, load_identity_image, load_scrambled_image, mapping_path, merge_intervals,
)
from harness.corpus.windows import (
    RECORD_FIELDS, ShardWriter, WindowSampler, assemble_record, load_shard, verify_record, write_npz,
)
from harness.scrambler import backend as scrambler_backend
from harness.scrambler.image import load_code_map
from harness.scrambler.mapping import LANGUAGE_PREFIX

DATASET_FORMAT = "ad-training-windows/1"
INDEX_FORMAT = "ad-corpus-scrambled/1"
SPLITS = ("train", "seen", "heldout_encodings", "heldout_programs", "heldout_both")
IDENTITY_DIR = "identity"


class UsageError(Exception):
    """Invalid arguments or inputs (exit code 2)."""


class FreshEncodingError(Exception):
    """A fresh-encoding uniqueness rule was violated or a slot found no usable seed (exit code 3)."""


FRESH_SEED_BASE = 1_000_000
FRESH_RETRIES = 64      # seeds per window slot: slot s owns base + s * FRESH_RETRIES + r, r < FRESH_RETRIES
ENCODINGS_FILE = "encodings.npz"
FRESH_REJECT_REASONS = ("heldout_seed", "disjoint_from_seed", "level1_little_endian",
                        "randomized_transform_error", "randomized_capacity_0")


def _scramble_corpus():
    """``scripts/scramble_corpus.py`` as a module (fresh encodings are scrambled by its code)."""
    module = sys.modules.get("scramble_corpus")
    if module is None:
        path = Path(__file__).resolve().parent / "scramble_corpus.py"
        spec = importlib.util.spec_from_file_location("scramble_corpus", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["scramble_corpus"] = module
        spec.loader.exec_module(module)
    return module


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- arguments

def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="build_dataset.py", description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--corpus", type=Path, metavar="DIR",
                     help="template-free: plan directly from a flat corpus directory of <stem>.bin + "
                          "<stem>.ranges.json (implies --fresh-encodings)")
    src.add_argument("--scrambled", type=Path, metavar="DIR", help="scramble_corpus.py output (template mode)")
    p.add_argument("--disjoint-encodings-from", action="append", default=[], type=Path, metavar="DIR",
                   help="fresh seeds and language_ids must not be any encoding (seed or language_id) this "
                        "dataset lists; unlike --disjoint-from, its hold-out sets need not match (repeatable)")
    p.add_argument("--heldout-superset-of", action="append", default=[], type=Path, metavar="DIR",
                   help="fail unless this run holds out every program group and project that this "
                        "dataset's holdout_sets name (repeatable)")
    p.add_argument("--plan-only", action="store_true",
                   help="stop after planning and the capacity pre-pass; log the budget (placed, shortfall, levels)")
    p.add_argument("--passes", type=int, default=4, metavar="N",
                   help="--corpus: independent placements per (image, scrambler lane) (virtual templates)")
    p.add_argument("--no-skip-nolibc-twins", dest="skip_nolibc_twins", action="store_false",
                   help="--corpus: keep nolibc images whose hosted twin exists in plain lanes and the identity lane")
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
    p.add_argument("--heldout-projects", default="0", metavar="FRAC|FILE",
                   help="hold out every group of these projects; FRAC draws over purposeful-tier "
                        "projects only; FILE names projects, each must exist and be purposeful")
    p.add_argument("--heldout-programs", default="0", metavar="FRAC|FILE",
                   help="hold out program groups; linked groups (shared program-level related tag) "
                        "are held out together; FRAC counts linked components")
    p.add_argument("--heldout-programs-tiers", metavar="TIER,...",
                   help="restrict the --heldout-programs FRAC draw to linked components all of whose "
                        "groups are in these corpus tiers (comma list; 'untiered' = images without a "
                        "tier; default: every tier); a FILE list is not affected")
    p.add_argument("--exclude-groups", type=Path, metavar="FILE",
                   help="drop these program groups (one per line, '#' comments) from this build: no "
                        "windows in any split, like quarantine, but not part of holdout_sets. Applied "
                        "after the hold-out draws (which it does not change); every listed group must "
                        "exist and the list must be closed under linkage (whole linked components); "
                        "listed groups that are held out or quarantined anyway are ignored. Used to "
                        "build stages over disjoint program sets (split_programs.py)")
    p.add_argument("--seen-frac", type=float, default=0.05, metavar="FRAC",
                   help="share of seen-seed, seen-program windows routed to the 'seen' split")
    p.add_argument("--split-seed", type=int, default=0,
                   help="seeds, projects and groups each draw from their own stream "
                        "default_rng([split_seed, 0|1|2]), so one universe changing never moves "
                        "another draw (this changed the group draw of a given seed from earlier "
                        "versions, which drew seeds and groups from one stream)")
    p.add_argument("--shard-size", type=int, default=4096)
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                   help="worker processes (default and upper limit: the machine's hardware threads; "
                        "the output does not depend on it)")
    p.add_argument("--verify", action="store_true", help="verify every shard after writing")
    p.add_argument("--verify-only", action="store_true", help="only verify an existing --out")
    budget = p.add_argument_group("budgeted sampling (see 'Budgeted sampling' in the module docstring)")
    budget.add_argument("--target-windows", type=int, metavar="N",
                        help="write N train+seen windows, no byte of an (encoding, image) used twice; "
                             "held-out tasks get min(--windows-per-image, capacity) disjoint windows")
    budget.add_argument("--tier-weights", metavar="TIER=W,...",
                        help="share of the target per corpus tier (unnamed tiers get 0; default: "
                             "proportional to eligible code bytes)")
    budget.add_argument("--project-cap", type=float, default=1.0, metavar="F",
                        help="largest share of its tier's quota one project may take (default 1.0)")
    budget.add_argument("--level-weights", metavar="L0=W,...",
                        help="share of a project's quota per ladder level, soft: what a level cannot "
                             "fill goes to the project's other levels (unnamed levels get 0; "
                             "default: proportional to the project's tasks per level)")
    budget.add_argument("--profile-weights", metavar="NAME=W,...",
                        help="multiplier on a build profile's byte share (default 1; 0 excludes it)")
    budget.add_argument("--capacity-cache", type=Path, metavar="FILE",
                        help="reuse pre-pass capacities from FILE and append new ones (created if "
                             "missing); keyed by encoding directory, stem, the image and mapping "
                             "files' size and mtime, and every parameter and interval a capacity "
                             "depends on, so it can be shared between runs and stages")
    p.add_argument("--train-seeds", metavar="A:B|LIST|FILE",
                   help="train-side encodings use only these seeds (A:B = A <= seed < B; LIST = comma "
                        "separated; FILE = JSON list or whitespace separated, e.g. one per line); "
                        "-1 names the identity "
                        "lane, which is left out when this flag is given without it (write "
                        "--train-seeds=-1,... so the value is not read as an option); seeds neither "
                        "listed nor held out are ignored")
    p.add_argument("--emit", choices=("all", "train,seen", "heldout"), default="all",
                   help="splits to write (heldout = heldout_encodings, heldout_programs, heldout_both)")
    p.add_argument("--stage", metavar="NAME", help="label stored in dataset.json")
    p.add_argument("--disjoint-from", action="append", default=[], type=Path, metavar="DIR",
                   help="fail unless this run shares no train seed or train language_id with the "
                        "dataset in DIR and has the same hold-out sets (repeatable)")
    p.add_argument("--share-identity", action="store_true",
                   help="allow the identity lane (seed -1, L0, real RV32IMC) to be shared with a "
                        "--disjoint-from dataset that was also built with this flag; every other "
                        "seed and language_id must still be disjoint")
    fresh = p.add_argument_group("fresh encodings (see 'Fresh encodings' in the module docstring)")
    fresh.add_argument("--fresh-encodings", action="store_true",
                       help="plan as without the flag, then write every scrambled train/seen window in "
                            "its own fresh encoding (a new seed at the template's scrambler level and "
                            "randomize setting, scrambled in memory); needs --target-windows and "
                            "--emit train,seen")
    fresh.add_argument("--fresh-seed-base", "--seed-base", dest="fresh_seed_base", type=int, default=FRESH_SEED_BASE, metavar="N",
                       help=f"first fresh seed (default {FRESH_SEED_BASE}); window slot s tries seeds "
                            f"N + s * R .. N + s * R + R - 1 (R = --seed-retries)")
    fresh.add_argument("--seed-retries", dest="fresh_seed_retries", type=int, default=FRESH_RETRIES, metavar="R",
                       help=f"seeds per window slot (default {FRESH_RETRIES}); recorded in dataset.json "
                            "(fresh_encodings.retries_per_slot), which --verify reads")
    args = p.parse_args(argv)
    if args.corpus is not None:
        args.fresh_encodings = not args.verify_only  # --verify-only reads the mode from dataset.json
        if args.passes < 1:
            raise UsageError("--passes must be >= 1")
        if args.train_seeds is not None or args.capacity_cache is not None:
            raise UsageError("--train-seeds and --capacity-cache are template-mode options")
    args.root = args.corpus if args.corpus is not None else args.scrambled
    if args.fresh_encodings:
        if args.target_windows is None:
            raise UsageError("--fresh-encodings needs --target-windows")
        if args.emit != "train,seen":
            raise UsageError("--fresh-encodings needs --emit train,seen (held-out sets keep their encodings)")
        if args.fresh_seed_base < 0:
            raise UsageError("--fresh-seed-base must be >= 0")
        if args.fresh_seed_retries < 1:
            raise UsageError("--seed-retries must be >= 1")
    elif args.fresh_seed_base != FRESH_SEED_BASE or args.fresh_seed_retries != FRESH_RETRIES:
        raise UsageError("--fresh-seed-base and --seed-retries need --fresh-encodings")
    if args.stride is None and args.windows_per_image is None:
        args.windows_per_image = 64
    if args.target_windows is not None:
        if args.stride is not None:
            raise UsageError("--target-windows and --stride are exclusive")
        if args.target_windows < 0:
            raise UsageError("--target-windows must be >= 0")
    elif any(v is not None for v in (args.tier_weights, args.level_weights, args.profile_weights,
                                     args.capacity_cache)) or args.project_cap != 1.0:
        raise UsageError("--tier-weights, --project-cap, --level-weights, --profile-weights and "
                         "--capacity-cache need --target-windows")
    if not 0 < args.project_cap <= 1:
        raise UsageError("--project-cap must be in (0, 1]")
    args.tier_weight_map = _weights(args.tier_weights, "--tier-weights")
    args.level_weight_map = _weights(args.level_weights, "--level-weights")
    if args.level_weight_map is not None:
        try:
            args.level_weight_map = {f"L{_design_level(k)}": v for k, v in args.level_weight_map.items()}
        except UsageError:
            raise UsageError(f"--level-weights: levels are L0..L4") from None
    args.profile_weight_map = _weights(args.profile_weights, "--profile-weights", allow_all_zero=True)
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
    args.jobs = min(args.jobs, os.cpu_count() or 1)  # never more workers than hardware threads
    if args.shard_size <= 0 or args.jobs <= 0:
        raise UsageError("--shard-size and --jobs must be positive")
    if args.split_seed < 0:
        raise UsageError("--split-seed must be >= 0")
    args.heldout_programs_tier_list = None
    if args.heldout_programs_tiers is not None:
        tiers = sorted({t.strip() for t in args.heldout_programs_tiers.split(",") if t.strip()})
        if not tiers:
            raise UsageError("--heldout-programs-tiers: name at least one tier")
        args.heldout_programs_tier_list = tiers
    return args


def _weights(spec: str | None, flag: str, allow_all_zero: bool = False) -> dict[str, float] | None:
    """``name=w,...`` -> {name: w}; weights finite and >= 0."""
    if spec is None:
        return None
    out: dict[str, float] = {}
    for part in spec.split(","):
        name, sep, value = part.partition("=")
        name = name.strip()
        try:
            weight = float(value)
        except ValueError:
            weight = -1.0
        if not sep or not name or not np.isfinite(weight) or weight < 0 or name in out:
            raise UsageError(f"{flag}: bad entry {part!r} (want NAME=W, W >= 0, each name once)")
        out[name] = weight
    if not allow_all_zero and not any(out.values()):
        raise UsageError(f"{flag}: every weight is 0")
    return out


def _train_seeds(spec: str, universe: list[int]) -> tuple[set[int], dict[str, Any]]:
    """``A:B`` (A <= seed < B), a comma list or a file -> the listed seeds and a description."""
    path = Path(spec)
    try:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            try:
                items = json.loads(text)
                if not isinstance(items, list):
                    raise ValueError
            except ValueError:
                items = text.split()
            listed, source = {int(x) for x in items}, {"source": "file", "file": spec}
        elif ":" in spec:
            lo, hi = (int(x) for x in spec.split(":", 1))
            listed = {s for s in universe if lo <= s < hi} | ({-1} if lo <= -1 < hi else set())
            source = {"source": "range", "range": [lo, hi]}
        else:
            listed, source = {int(x) for x in spec.split(",") if x.strip()}, {"source": "list"}
    except (TypeError, ValueError):
        raise UsageError(f"--train-seeds {spec!r}: want A:B, a comma list of integers or a file") from None
    if any(s < -1 for s in listed):
        raise UsageError("--train-seeds: seeds are >= 0 (-1 = identity lane)")
    return listed, {**source, "seeds": sorted(listed),
                    "absent_from_input": sorted(s for s in listed if s != -1 and s not in universe)}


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


VIRTUAL_SEED_BASE = 2_140_000_000  # corpus mode: virtual template seed of pass p (never scrambled)
CORPUS_LANES = ((0, False), (1, False), (1, True), (2, False), (2, True), (3, False), (3, True),
                (4, False), (4, True))  # (scrambler level, randomize), as scramble_corpus.py writes them


def _read_sidecar(path: str) -> tuple[str, dict[str, Any]]:
    bin_path = Path(path)
    stem = bin_path.stem
    data = bin_path.read_bytes()
    doc = json.loads(bin_path.with_name(f"{stem}.ranges.json").read_text(encoding="utf-8"))
    meta = doc.get("corpus")
    if meta is None:
        meta = {"randomize_ok": doc.get("relocation_format") == "ad-relocations/2"}
    keep = {k: meta[k] for k in ("group", "project", "program", "tier", "lane", "isa", "opt", "profile",
                                 "compiler", "related", "program_related", "randomize_ok", "excluded_ranges",
                                 "regions") if k in meta}
    keep["sources"] = [{"sha256": s["sha256"], "role": s.get("role")} for s in meta.get("sources") or []]
    return stem, {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data), "corpus": keep}


def corpus_index(corpus: Path, passes: int, skip_nolibc_twins: bool, jobs: int) -> dict[str, Any]:
    """An in-memory template index for --corpus: the identity lane plus, for every pass p, one
    virtual template per scrambler lane holding every image (randomized lanes: randomize_ok images;
    plain lanes and identity drop nolibc twins, as scramble_corpus.py --skip-nolibc-twins does).
    Virtual templates are never scrambled: they only key window positions and quotas."""
    if not corpus.is_dir():
        raise UsageError(f"--corpus {corpus} is not a directory")
    bins = sorted(str(p) for p in corpus.iterdir() if p.suffix == ".bin" and p.is_file())
    if not bins:
        raise UsageError(f"no .bin images in {corpus}")
    if jobs > 1:
        with multiprocessing.get_context("fork").Pool(min(jobs, 8)) as pool:
            rows = pool.map(_read_sidecar, bins, chunksize=64)
    else:
        rows = [_read_sidecar(b) for b in bins]
    images = dict(rows)
    stems = sorted(images)
    hosted = {}
    for stem in stems:
        c = images[stem]["corpus"]
        if c.get("lane") == "ordinary" and c.get("group"):
            hosted.setdefault((c.get("group"), c.get("isa"), c.get("opt"), c.get("profile")), stem)
    twins = [s for s in stems if images[s]["corpus"].get("lane") == "nolibc" and
             (images[s]["corpus"].get("group"), images[s]["corpus"].get("isa"), images[s]["corpus"].get("opt"),
              images[s]["corpus"].get("profile")) in hosted]
    plain = [s for s in stems if s not in set(twins)] if skip_nolibc_twins else stems
    rand = [s for s in stems if images[s]["corpus"].get("randomize_ok") is True]
    encodings = [{"dir": IDENTITY_DIR, "seed": None, "scrambler_level": None, "randomize": False,
                  "level": "L0", "language_id": None, "images": plain}]
    for p_ in range(1, passes):  # the identity lane gets --passes placements too (L0 capacity)
        encodings.append({**encodings[0], "dir": f"p{p_}-{IDENTITY_DIR}"})
    for p_ in range(passes):
        for level, randomize in CORPUS_LANES:
            encodings.append({"dir": f"p{p_}-l{level}{'-r' if randomize else ''}", "seed": VIRTUAL_SEED_BASE + p_,
                              "scrambler_level": level, "randomize": randomize,
                              "level": f"L{max(level, 1)}", "language_id": None,
                              "images": rand if randomize else plain})
    h = hashlib.sha256()
    for digest in sorted(images[s]["sha256"] for s in stems):
        h.update(digest.encode("ascii") + b"\n")
    return {"format": INDEX_FORMAT, "corpus_sha256": h.hexdigest(), "images": images, "encodings": encodings,
            "virtual": True, "nolibc_twins_skipped": len(twins) if skip_nolibc_twins else 0}


def plan(index: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Image and encoding tables, split assignment and one task per (encoding, image)."""
    stems = sorted(index["images"])
    images = []
    for image_id, stem in enumerate(stems):
        corpus = index["images"][stem].get("corpus") or {}
        group = corpus.get("group") or stem
        images.append({
            "image_id": image_id, "stem": stem, "group": group,
            "sha256": index["images"][stem].get("sha256"), "size": index["images"][stem].get("size"),
            "excluded_ranges": [list(r) for r in corpus.get("excluded_ranges") or []],
            "regions": corpus.get("regions") or [],
            "project": corpus.get("project") or group.split("/", 1)[0],
            "program": corpus.get("program") or group.split("/", 1)[-1],
            "tier": corpus.get("tier"), "lane": corpus.get("lane"),
            "compiler": corpus.get("compiler") or "gcc", "profile": corpus.get("profile") or "gcc-base",
            "related": sorted(set(corpus.get("related") or [])),
            "program_related": (sorted(set(corpus["program_related"] or []))
                                if "program_related" in corpus else None),
            "sources": corpus.get("sources") or [],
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

    seeds = sorted({e["seed"] for e in encodings if not e["identity"]})
    held_seeds, seed_info = _holdout(args.heldout_seeds, seeds, "seed", _stream(args.split_seed, "seeds"))
    held_seed_set = set(held_seeds)
    train_set, train_info = None, None
    if args.train_seeds is not None:
        train_set, train_info = _train_seeds(args.train_seeds, seeds)
        clash = sorted(train_set & held_seed_set)
        if clash:
            raise UsageError(f"--train-seeds lists held-out seeds {clash}")
    emitted = EMIT[args.emit]
    groups = _plan_groups(images, args)
    held_group_set, quarantined = set(groups["held_all"]), groups["quarantined"]
    excluded_groups = set(groups["excluded"])
    dedup = _plan_dedup(images, groups, args)

    tasks = []
    skipped_quarantine = 0
    skipped_selection = {"not_train_seed": 0, "not_emitted": 0}
    if excluded_groups:
        skipped_selection["excluded_group"] = 0
    for enc in encodings:
        for stem in enc["images"]:
            img = by_stem[stem]
            if img["group"] in quarantined:
                skipped_quarantine += 1
                continue
            if img["group"] in excluded_groups:
                skipped_selection["excluded_group"] += 1
                continue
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
            if not seed_out and train_set is not None and enc["seed"] not in train_set:
                skipped_selection["not_train_seed"] += 1
                continue
            if (split or "train") not in emitted:
                skipped_selection["not_emitted"] += 1
                continue
            tasks.append({"encoding": enc, "image": img, "split": split})
    splits = {
        "seeds": {"heldout": held_seeds, "seen": [s for s in seeds if s not in held_seed_set], **seed_info},
        "projects": groups["projects"],
        "groups": groups["groups"],
        "quarantined": [{"group": g, "reasons": quarantined[g]} for g in sorted(quarantined)],
        **({"excluded_groups": groups["excluded"], "exclude_groups": groups["exclude_info"]}
           if groups["exclude_info"] is not None else {}),
        "seen_frac": args.seen_frac,
        "identity_lane": ("Seed null (L0, real RV32IMC) is not an encoding hold-out: its windows go to "
                          "train/seen, or heldout_programs when the image's group is held out."),
        "rule": ("heldout_both = held-out seed and group; heldout_encodings = held-out seed; "
                 "heldout_programs = held-out group; otherwise train, except a seen_frac share of "
                 "windows drawn per window into seen. A held-out seed is held out at every "
                 "scrambler level and randomize setting. A group is held out when drawn or listed by "
                 "--heldout-programs (with its linked component) or when its project is held out. "
                 "Quarantined groups get no windows."),
        "streams": "seeds: default_rng([split_seed, 0]); projects: [split_seed, 1]; groups: [split_seed, 2]",
        "train_seeds": train_info,
        "emit": sorted(emitted),
    }
    holdout_sets = {"seeds": held_seeds, "projects": groups["projects"]["heldout"],
                    "groups": groups["held_all"], "quarantined_groups": sorted(quarantined)}
    if getattr(args, "heldout_programs_tier_list", None) is not None:
        # Only when given, so datasets built without the flag keep their fingerprint.
        holdout_sets["heldout_programs_tiers"] = list(args.heldout_programs_tier_list)
    side = [t["encoding"] for t in tasks if t["split"] is None]
    train_side = {"seeds": sorted({e["seed"] for e in side}),
                  "language_ids": sorted({e["language_id"] for e in side if e["language_id"] is not None})}
    if index.get("virtual"):  # --corpus: an image's tasks next to each other, so packed jobs reuse its source
        tasks.sort(key=lambda t: (t["image"]["image_id"], t["encoding"]["encoding_id"]))
    return {"images": images, "encodings": encodings, "tasks": tasks, "splits": splits,
            "skipped_encodings": skipped_encodings, "skipped_quarantine": skipped_quarantine,
            "skipped_selection": skipped_selection, "dedup": dedup, "holdout_sets": holdout_sets,
            "holdout_fingerprint": holdout_fingerprint(holdout_sets), "train_side": train_side}


EMIT = {"all": frozenset(SPLITS), "train,seen": frozenset(("train", "seen")),
        "heldout": frozenset(("heldout_encodings", "heldout_programs", "heldout_both"))}


def holdout_fingerprint(sets: dict[str, list]) -> str:
    """sha256 of the canonical JSON of the hold-out sets (seeds, projects, groups, quarantine)."""
    return hashlib.sha256(json.dumps(sets, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


IDENTITY_SEED = -1


def load_encoding_table(directory: Path, document: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """The ``encodings.npz`` columns of a fresh-encodings dataset; None for an inline ``encodings`` list."""
    spec = document.get("encodings")
    if not isinstance(spec, dict):
        return None
    with np.load(Path(directory) / spec["file"], allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def dataset_encoding_sets(directory: Path, document: dict[str, Any]) -> dict[str, set]:
    """Seeds and language_ids of a dataset, in either ``dataset.json`` shape.

    ``train_seeds``/``train_language_ids``: its train side. ``all_seeds``/``all_language_ids``:
    every encoding it lists (all of ``encodings``, ``skipped_encodings`` and, for a fresh-encodings
    dataset, ``template_encodings``). ``identity_language_ids``: those of identity encodings.
    """
    table = load_encoding_table(directory, document)
    listed = list(document.get("skipped_encodings") or [])
    if table is None:
        listed += document.get("encodings", [])
        train_seeds = set(document["train_side"]["seeds"])
        train_lids = set(document["train_side"]["language_ids"])
        identity = {e.get("language_id") for e in document.get("encodings", [])
                    if e.get("identity") and e.get("language_id") is not None}
    else:
        listed += document.get("template_encodings", [])
        prefix = document["encodings"]["language_id_prefix"]
        train_seeds = set(table["seed"].tolist())  # every row of a fresh dataset is train side
        train_lids = {prefix + lid.decode("ascii") for lid in table["language_id"].tolist() if lid}
        identity = set()
    return {"train_seeds": train_seeds, "train_language_ids": train_lids,
            "all_seeds": train_seeds | {int(e["seed"]) for e in listed if e.get("seed") is not None},
            "all_language_ids": train_lids | {e["language_id"] for e in listed if e.get("language_id")},
            "identity_language_ids": identity}


def check_disjoint_from(planned: dict[str, Any], dirs: Sequence[Path],
                        share_identity: bool = False, fresh: bool = False) -> list[dict[str, Any]]:
    """Raise UsageError unless every dataset in ``dirs`` is a proper partner of this run.

    The identity lane (seed -1 and any language_id of an identity encoding) may be shared only
    when this run and the other dataset were both built with ``--share-identity``; each entry
    returned says whether it is (``identity_lane_shared``). With ``fresh`` (``--fresh-encodings``)
    only the identity lane of this run's train side is written in a planned encoding, so only it
    is compared here; the fresh seeds and language_ids are checked against ``fresh_forbidden``
    as they are drawn and written. Each entry also carries the other dataset's encoding sets
    under ``_sets`` (removed before it is stored).
    """
    mine_identity = {e["language_id"] for e in planned["encodings"]
                     if e["identity"] and e["language_id"] is not None}
    mine = planned["train_side"]
    if fresh:
        mine = {"seeds": [s for s in mine["seeds"] if s == IDENTITY_SEED],
                "language_ids": [lid for lid in mine["language_ids"] if lid in mine_identity]}
    checked = []
    for d in dirs:
        path = Path(d) / "dataset.json"
        if not path.is_file():
            raise UsageError(f"--disjoint-from {d}: {path} not found")
        other = json.loads(path.read_text(encoding="utf-8"))
        if "holdout_fingerprint" not in other or "train_side" not in other:
            raise UsageError(f"--disjoint-from {d}: dataset.json has no holdout_fingerprint/train_side "
                             "(written by an older version)")
        sets = dataset_encoding_sets(Path(d), other)
        problems = []
        if other["holdout_fingerprint"] != planned["holdout_fingerprint"]:
            theirs = other.get("holdout_sets", {})
            differ = sorted(k for k in planned["holdout_sets"] if theirs.get(k) != planned["holdout_sets"][k])
            problems.append(f"hold-out sets differ ({', '.join(differ) or 'fingerprint'})")
        theirs_flag = bool(other.get("parameters", {}).get("share_identity"))
        both = share_identity and theirs_flag
        identity_keys = {"seeds": {IDENTITY_SEED},
                         "language_ids": mine_identity | sets["identity_language_ids"]}
        identity_shared = False
        theirs = {"seeds": sets["train_seeds"], "language_ids": sets["train_language_ids"]}
        for key in ("seeds", "language_ids"):
            shared = theirs[key] & set(mine[key])
            lane = shared & identity_keys[key]
            if lane and both:
                identity_shared = True
                shared -= lane
            if shared:
                shown = sorted(shared)[:5] + (["..."] if len(shared) > 5 else [])
                hint = ""
                if lane and not both:
                    missing = [who for who, flag in (("this run", share_identity), (str(d), theirs_flag))
                               if not flag]
                    hint = (f" (identity lane {sorted(lane)}: sharing it needs --share-identity on both "
                            f"runs; missing on {' and '.join(missing)})")
                problems.append(f"shared train {key} {shown}{hint}")
        if problems:
            raise UsageError(f"--disjoint-from {d}: " + "; ".join(problems))
        checked.append({"dir": str(d), "stage": other.get("stage"),
                        "holdout_fingerprint": other["holdout_fingerprint"],
                        "identity_lane_shared": identity_shared, "_sets": sets})
    return checked


SPLIT_STREAMS = {"seeds": 0, "projects": 1, "groups": 2}
DEDUP_ROLES = ("common", "nolibc")  # sources linked into every program of a project


def _stream(split_seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng([split_seed, SPLIT_STREAMS[name]])


def _components(groups: list[str], link_sets: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Connected components of ``groups`` linked by a shared tag of ``link_sets`` (sorted tuples, sorted)."""
    parent = {g: g for g in groups}

    def find(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    first: dict[str, str] = {}
    for g in groups:
        for t in sorted(link_sets[g]):
            if t in first:
                a, b = find(first[t]), find(g)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[t] = g
    members: dict[str, list[str]] = {}
    for g in groups:
        members.setdefault(find(g), []).append(g)
    return sorted(tuple(sorted(m)) for m in members.values())


def _plan_groups(images: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Project and group hold-outs, linkage components and quarantine."""
    groups = sorted({img["group"] for img in images})
    group_project: dict[str, str] = {}
    tags: dict[str, set[str]] = {g: set() for g in groups}
    projects: dict[str, dict[str, Any]] = {}
    explicit: dict[str, set[str]] = {}  # group -> program_related tags, when every image has the key
    fallback: set[str] = set()
    group_tiers: dict[str, set[str]] = {g: set() for g in groups}
    for img in images:
        group_tiers[img["group"]].add(img["tier"] or UNTIERED)
        group_project.setdefault(img["group"], img["project"])
        tags[img["group"]].update(img["related"])
        if img.get("program_related") is None:
            fallback.add(img["group"])
        else:
            explicit.setdefault(img["group"], set()).update(img["program_related"])
        info = projects.setdefault(img["project"], {"tiers": set(), "groups": set(), "tags": set()})
        info["tiers"].add(img["tier"])
        info["groups"].add(img["group"])
        info["tags"].update(img["related"])
    purposeful = sorted(p for p, info in projects.items() if "purposeful" in info["tiers"])

    # Projects.
    held_projects, project_info = _holdout(args.heldout_projects, purposeful, "project",
                                           _stream(args.split_seed, "projects"))
    if project_info["source"] == "file":
        unknown = [p for p in project_info["listed"] if p not in projects]
        other = [p for p in project_info["listed"] if p in projects and p not in purposeful]
        if unknown or other:
            raise UsageError(f"{args.heldout_projects}: " + "; ".join(
                part for part in (f"unknown projects {unknown}" if unknown else "",
                                  f"projects not in the purposeful tier {other}" if other else "") if part))
        held_projects = list(project_info.pop("listed"))
        project_info.pop("absent_from_input")
    held_project_set = set(held_projects)
    project_groups = sorted(g for g in groups if group_project[g] in held_project_set)

    # Quarantine candidates: T(H) = {H} | related tags of H's images.
    reach = {h: {h} | projects[h]["tags"] for h in held_projects}
    candidates: dict[str, list[dict[str, Any]]] = {}
    for g in groups:
        if group_project[g] in held_project_set:
            continue
        reasons = []
        for h in held_projects:
            shared = sorted(tags[g] & reach[h])
            named = group_project[g] in reach[h]
            if shared or named:
                reasons.append({"heldout_project": h, "shared_tags": shared, "project_name_match": named})
        if reasons:
            candidates[g] = reasons

    # Linkage. A group whose images carry program_related (program-level tags only) links by
    # those. Otherwise (older trees) the related list merges project and program tags, so a tag
    # on every group of a project with two or more groups is taken as project level and links
    # nothing.
    project_level = set()
    for info in projects.values():
        gs = sorted(info["groups"])
        if len(gs) >= 2:
            project_level |= set.intersection(*(tags[g] for g in gs))
    explicit_groups = sorted(g for g in explicit if g not in fallback)
    link_sets = {g: (explicit[g] if g in explicit and g not in fallback else tags[g] - project_level)
                 for g in groups}
    link_tags = set().union(*link_sets.values()) if link_sets else set()
    components = _components(groups, link_sets)
    component_of = {g: c for c in components for g in c}

    rng = _stream(args.split_seed, "groups")
    if Path(args.heldout_programs).is_file():
        listed, group_info = _holdout(args.heldout_programs, groups, "group", rng)
        held_groups = sorted({m for g in listed for m in component_of[g]})
        group_info["expanded_by_linkage"] = sorted(set(held_groups) - set(listed))
    else:
        blocked = set(project_groups) | set(candidates)
        eligible = [c for c in components if not set(c) & blocked]
        tier_list = getattr(args, "heldout_programs_tier_list", None)
        if tier_list is not None:
            allowed = set(tier_list)
            eligible = [c for c in eligible if all(group_tiers[g] <= allowed for g in c)]
        heads, group_info = _holdout(args.heldout_programs, [c[0] for c in eligible], "group", rng)
        held_groups = sorted({m for h in heads for m in component_of[h]})
        group_info["eligible_components"] = len(eligible)
        if tier_list is not None:
            group_info["tiers"] = list(tier_list)
    held_all = set(held_groups) | set(project_groups)
    quarantined = {g: r for g, r in candidates.items() if g not in held_all}
    excluded: list[str] = []
    exclude_info = None
    if getattr(args, "exclude_groups", None) is not None:
        path = Path(args.exclude_groups)
        if not path.is_file():
            raise UsageError(f"--exclude-groups {path}: not a file")
        listed = sorted({ln.split("#", 1)[0].strip() for ln in path.read_text(encoding="utf-8").splitlines()} - {""})
        unknown = [g for g in listed if g not in group_project]
        if unknown:
            raise UsageError(f"--exclude-groups {path}: {len(unknown)} unknown groups, first {unknown[:5]}")
        listed_set = set(listed)
        open_ = sorted({g for x in listed for g in component_of[x] if g not in listed_set})
        if open_:
            raise UsageError(f"--exclude-groups {path}: not closed under linkage, {len(open_)} linked groups "
                             f"missing, first {open_[:5]}")
        excluded = [g for g in listed if g not in held_all and g not in quarantined]
        exclude_info = {"file": str(path), "listed": len(listed), "excluded": len(excluded),
                        "ignored_held_or_quarantined": len(listed) - len(excluded),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    excluded_set = set(excluded)
    return {
        "held_all": sorted(held_all), "quarantined": quarantined, "excluded": excluded,
        "exclude_info": exclude_info,
        "projects": {"heldout": held_projects, "seen": [p for p in purposeful if p not in held_project_set],
                     "purposeful": purposeful,
                     "other": sorted(p for p in projects if p not in set(purposeful)),
                     "heldout_groups": project_groups, **project_info,
                     "reach": {h: sorted(reach[h]) for h in held_projects}},
        "groups": {"heldout": held_groups,
                   "seen": [g for g in groups if g not in held_all and g not in quarantined
                            and g not in excluded_set], **group_info,
                   "linked_components": [list(c) for c in components if len(c) > 1],
                   "link_tags": sorted(link_tags), "project_level_tags": sorted(project_level),
                   "program_related_groups": len(explicit_groups),
                   "fallback_groups": len(groups) - len(explicit_groups),
                   "linkage_rule": ("groups link through shared program_related tags (program-level "
                                    "tags); a group whose images lack that key links through its "
                                    "related tags unless the tag is on every group of a project with "
                                    "two or more groups (taken as a project-level tag); "
                                    "--heldout-programs holds out whole linked components")},
    }


def _plan_dedup(images: list[dict[str, Any]], groups: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Attach per-image plan-time exclusions (``plan_excluded``: reason -> source intervals)."""
    held_projects = set(groups["projects"]["heldout"])
    purposeful = set(groups["projects"]["purposeful"])
    held_all, quarantined = set(groups["held_all"]), groups["quarantined"]
    excluded = set(groups.get("excluded", ()))
    sha_projects: dict[str, set[str]] = {}
    shared_groups: dict[tuple[str, str], set[str]] = {}
    for img in images:
        for src in img["sources"]:
            sha_projects.setdefault(src["sha256"], set()).add(img["project"])
            if src.get("role") in DEDUP_ROLES:
                shared_groups.setdefault((img["project"], src["sha256"]), set()).add(img["group"])
    owner = {}
    for sha, owners in sha_projects.items():
        if len(owners) > 1:
            owner[sha] = (sorted(owners & held_projects) or sorted(owners & purposeful) or sorted(owners))[0]
    keeper = {}
    for key, gs in shared_groups.items():
        ordered = sorted(gs)
        keep = ([g for g in ordered if g not in held_all and g not in quarantined and g not in excluded]
                or [g for g in ordered if g not in held_all and g not in quarantined]
                or [g for g in ordered if g not in quarantined] or ordered)
        keeper[key] = keep[0]
    excluded_origins = set(args.exclude_origin)
    per_project: dict[str, dict[str, int]] = {}
    for img in images:
        by_object: dict[str, list[tuple[int, int]]] = {}
        for r in img["regions"]:
            by_object.setdefault(r.get("object"), []).append((int(r["start"]), int(r["end"])))
        plan_excluded: dict[str, list[tuple[int, int]]] = {}
        for src in img["sources"]:
            sha = src["sha256"]
            if sha in owner and owner[sha] != img["project"]:
                reason = "dedup_cross_project"
            elif src.get("role") in DEDUP_ROLES and keeper[img["project"], sha] != img["group"]:
                reason = "dedup_common"
            else:
                continue
            plan_excluded.setdefault(reason, []).extend(by_object.get(src.get("object"), []))
        img["plan_excluded"] = {k: sorted(v) for k, v in sorted(plan_excluded.items()) if v}
        if img["group"] in quarantined or img["group"] in excluded:
            continue
        stats = per_project.setdefault(img["project"], {"region_bytes": 0, "eligible_region_bytes": 0,
                                                         "dedup_cross_project": 0, "dedup_common": 0})
        for r in img["regions"]:
            size = int(r["end"]) - int(r["start"])
            stats["region_bytes"] += size
            if r.get("origin") not in excluded_origins:
                stats["eligible_region_bytes"] += size
        for reason, intervals in img["plan_excluded"].items():
            stats[reason] += sum(b - a for a, b in merge_intervals(intervals))
    totals = {k: sum(v[k] for v in per_project.values()) for k in
              ("region_bytes", "eligible_region_bytes", "dedup_cross_project", "dedup_common")}
    return {
        "owners": {sha: owner[sha] for sha in sorted(owner)},
        "shared_keepers": [{"project": p, "sha256": sha, "group": g} for (p, sha), g in sorted(keeper.items())],
        "bytes_by_project": dict(sorted(per_project.items())), "bytes_total": totals,
        "notes": ("Source-image bytes, summed over images (every ISA, opt level and lane) of groups that "
                  "are not quarantined. dedup_cross_project: regions of a source file (sha256) found in "
                  "several projects, excluded outside its owner (a held-out project if any has it, else "
                  "a purposeful one, else the first in sorted order). dedup_common: regions of common/"
                  "nolibc sources outside the one group per project that keeps them (the first group, "
                  "sorted, that is neither held out nor quarantined). eligible_region_bytes: regions "
                  "whose origin is not excluded. A window is skipped when more than ORIGIN_MAX_SHARE of "
                  "its code rows lie in excluded-origin or deduplicated regions; never deduplicated "
                  "across opt levels, ISAs, compilers or profiles of one program."),
    }


# --------------------------------------------------------------------------- budgeted sampling

UNTIERED = "untiered"


def _largest_remainder(total: int, weights: dict[Any, Any]) -> dict[Any, int]:
    """Split ``total`` in proportion to ``weights`` (exact rationals); remainders go to the largest
    fractional parts, ties to the smallest key."""
    keys = sorted(weights)
    w = {k: Fraction(weights[k]) for k in keys}
    wsum = sum(w.values())
    if total <= 0 or wsum <= 0:
        return {k: 0 for k in keys}
    exact = {k: total * w[k] / wsum for k in keys}
    out = {k: int(exact[k]) for k in keys}  # floor (non-negative)
    for k in sorted(keys, key=lambda k: (-(exact[k] - out[k]), k))[:total - sum(out.values())]:
        out[k] += 1
    return out


def _waterfill(total: int, weights: dict[Any, Any], limits: dict[Any, int]) -> dict[Any, int]:
    """Proportional integer shares of ``total`` with per-key limits; a key at its limit is fixed
    there and the rest is shared again among the others. Keys with weight or limit 0 get 0."""
    alloc = {k: 0 for k in weights}
    active = {k for k in weights if Fraction(weights[k]) > 0 and limits[k] > 0}
    remaining = total
    while remaining > 0 and active:
        share = _largest_remainder(remaining, {k: weights[k] for k in active})
        over = sorted(k for k in active if share[k] >= limits[k])
        if not over:
            for k in active:
                alloc[k] = share[k]
            break
        for k in over:
            alloc[k] = limits[k]
            remaining -= limits[k]
            active.discard(k)
    return alloc


def _cap_windows(frac: float, quota: int, members: int) -> tuple[int, float, bool]:
    """Integer project cap within a tier: (cap windows, cap share used, relaxed?)."""
    relaxed = members > 0 and frac * members < 1
    share = 1.0 / members if relaxed else frac
    cap = int(np.floor(Fraction(share) * quota)) if quota else 0
    if members and cap * members < quota:  # rounding: smallest cap that can still place the quota
        cap = -(-quota // members)
    return cap, share, relaxed


def allocate(units: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Quotas of the train-side tasks for ``--target-windows``.

    ``units``: one per task with ``key``, ``tier``, ``project``, ``level`` ("L0".."L4"),
    ``profile``, ``eligible_bytes`` and ``capacity`` (windows sample_disjoint realises). Returns
    ``task_quota`` (key -> windows), ``quotas`` (tier/project/level tree), ``shortfall``,
    ``warnings`` and ``weights`` (as applied).
    """
    target = args.target_windows
    warnings: list[str] = []
    profile_w = args.profile_weight_map or {}
    live = [u for u in units if profile_w.get(u["profile"], 1.0) > 0]
    excluded_profiles = sorted({u["profile"] for u in units} - {u["profile"] for u in live})
    level_w_given = args.level_weight_map
    tree: dict[str, dict[str, dict[str, dict[str, list[dict[str, Any]]]]]] = {}
    for u in sorted(live, key=lambda u: u["key"]):
        tree.setdefault(u["tier"], {}).setdefault(u["project"], {}).setdefault(u["level"], {}) \
            .setdefault(u["profile"], []).append(u)

    def level_weight(levels: dict[str, Any], level: str):
        if level_w_given is not None:
            return level_w_given.get(level, 0.0)
        return sum(len(tasks) for tasks in levels[level].values())

    def profile_weight(profile: str, tasks: list[dict[str, Any]]):
        return Fraction(profile_w.get(profile, 1.0)) * sum(t["eligible_bytes"] for t in tasks)

    # Capacity a node can place: tasks reachable through positive weights only.
    def cell_cap(tasks):
        return sum(t["capacity"] for t in tasks if t["eligible_bytes"] > 0)

    def level_cap(profiles):
        return sum(cell_cap(ts) for p, ts in profiles.items() if profile_weight(p, ts) > 0)

    def project_cap(levels):
        return sum(level_cap(ps) for lv, ps in levels.items() if level_weight(levels, lv) > 0)

    tiers = sorted(tree)
    tier_bytes = {t: sum(u["eligible_bytes"] for p in tree[t].values() for lv in p.values()
                         for ts in lv.values() for u in ts) for t in tiers}
    if args.tier_weight_map is not None:
        tier_w = {t: args.tier_weight_map.get(t, 0.0) for t in tiers}
        absent = sorted(set(args.tier_weight_map) - set(tiers))
        if absent:
            warnings.append(f"--tier-weights names tiers with no train-side tasks: {absent}")
        unnamed = sorted(t for t in tiers if t not in args.tier_weight_map)
        if unnamed:
            warnings.append(f"tiers {unnamed} are not named in --tier-weights and get no windows")
        if tiers and not any(tier_w.values()):
            warnings.append("no tier named in --tier-weights has train-side tasks")
    else:
        tier_w = dict(tier_bytes)
    if level_w_given is not None:
        present = {lv for t in tree.values() for p in t.values() for lv in p}
        unnamed = sorted(present - set(level_w_given))
        if unnamed:
            warnings.append(f"levels {unnamed} are not named in --level-weights and get no windows")
    tier_quota = _largest_remainder(target, tier_w)

    quotas: dict[str, Any] = {}
    shortfall = {"total": 0, "by_tier": {}, "by_project": {}, "by_level": {}}
    task_quota: dict[Any, int] = {}
    level_quota: dict[str, dict[str, int]] = {}   # tier -> level -> windows before capacity limits
    level_placed: dict[str, dict[str, int]] = {}  # tier -> level -> windows placed
    asked: list[str] = []                          # "tier/project" with a positive project quota
    unavailable: dict[str, list[str]] = {}         # weighted level -> "tier/project" without capacity
    for tier in tiers:
        projects = tree[tier]
        q = tier_quota[tier]
        pbytes = {p: sum(u["eligible_bytes"] for lv in projects[p].values() for ts in lv.values() for u in ts)
                  for p in projects}
        pcap = {p: project_cap(projects[p]) for p in projects}
        members = sum(1 for p in projects if pbytes[p] > 0)
        cap, share, relaxed = _cap_windows(args.project_cap, q, members)
        if relaxed:
            warnings.append(f"tier {tier}: --project-cap {args.project_cap} is infeasible with {members} "
                            f"projects; relaxed to 1/{members}")
        nominal = _waterfill(q, pbytes, {p: cap for p in projects})
        placed = _waterfill(q, pbytes, {p: min(cap, pcap[p]) for p in projects})
        tq = {"weight": float(tier_w[tier]), "quota": q, "placed": sum(placed.values()),
              "eligible_bytes": tier_bytes[tier], "project_cap": share, "project_cap_windows": cap,
              "project_cap_relaxed": relaxed, "projects": {}}
        for project in sorted(projects):
            levels = projects[project]
            lw = {lv: level_weight(levels, lv) for lv in levels}
            lcap = {lv: level_cap(levels[lv]) for lv in levels}
            lnom = _waterfill(nominal[project], lw, {lv: nominal[project] for lv in levels})
            lplaced = _waterfill(placed[project], lw, lcap)
            pq = {"quota": nominal[project], "placed": placed[project], "capacity": pcap[project],
                  "eligible_bytes": pbytes[project], "levels": {}}
            if nominal[project] > 0:
                asked.append(f"{tier}/{project}")
                for lv, w in (level_w_given or {}).items():
                    if w > 0 and not lcap.get(lv):  # weight redistributed to the project's other levels
                        unavailable.setdefault(lv, []).append(f"{tier}/{project}")
            for lv in sorted(levels):
                level_quota.setdefault(tier, {})[lv] = level_quota.get(tier, {}).get(lv, 0) + lnom[lv]
                level_placed.setdefault(tier, {})[lv] = level_placed.get(tier, {}).get(lv, 0) + lplaced[lv]
                profiles = levels[lv]
                pw = {p: profile_weight(p, ts) for p, ts in profiles.items()}
                cplaced = _waterfill(lplaced[lv], pw, {p: cell_cap(ts) for p, ts in profiles.items()})
                for profile, tasks in profiles.items():
                    tw = {t["key"]: t["eligible_bytes"] for t in tasks}
                    task_quota.update(_waterfill(cplaced[profile], tw, {t["key"]: t["capacity"] for t in tasks}))
                pq["levels"][lv] = {"quota": lnom[lv], "placed": lplaced[lv], "capacity": lcap[lv],
                                    "profiles": {p: cplaced[p] for p in sorted(profiles)}}
                gap = lnom[lv] - lplaced[lv]
                if gap > 0:
                    shortfall["by_level"].setdefault(tier, {}).setdefault(project, {})[lv] = gap
            gap = nominal[project] - placed[project]
            if gap > 0:
                shortfall["by_project"].setdefault(tier, {})[project] = gap
            tq["projects"][project] = pq
        quotas[tier] = tq
        if q - tq["placed"] > 0:
            shortfall["by_tier"][tier] = q - tq["placed"]
    shortfall["total"] = sum(shortfall["by_tier"].values())
    for u in units:
        task_quota.setdefault(u["key"], 0)
    if excluded_profiles:
        warnings.append(f"profiles {excluded_profiles} have weight 0 and get no windows")
    wsum = sum(Fraction(w) for w in (level_w_given or {}).values())
    for lv in sorted(unavailable):
        w = level_w_given[lv]
        where = unavailable[lv]
        what = (f"level {lv} (weight {w:g}, {float(Fraction(w) / wsum):.1%} of the level weights)")
        if len(where) == len(asked):
            warnings.append(f"{what} has no available train-side tasks; its weight was redistributed "
                            "to the other levels of every project")
        else:
            shown = where[:8] + (["..."] if len(where) > 8 else [])
            warnings.append(f"{what} has no available tasks in {len(where)} of {len(asked)} projects "
                            f"{shown}; its weight there was redistributed to the project's other levels")
    level_shares = _level_shares(level_quota, level_placed, level_w_given)
    return {"task_quota": task_quota, "quotas": quotas, "shortfall": shortfall, "warnings": warnings,
            "level_shares": level_shares,
            "weights": {"tier": {t: float(tier_w[t]) for t in tiers},
                        "tier_source": "--tier-weights" if args.tier_weight_map is not None else "eligible_bytes",
                        "level": level_w_given, "level_source": ("--level-weights" if level_w_given is not None
                                                                 else "tasks per level in each project"),
                        "profile": profile_w, "profile_default": 1.0, "project_cap": args.project_cap},
            "notes": (
                "Tier quotas split --target-windows by tier weight (largest remainder, ties to the "
                "smaller name). In a tier, projects share by eligible code bytes, each at most "
                "project_cap_windows (water-filling); in a project, levels share by level weight; in "
                "a level, profiles by profile weight x eligible bytes; in a (level, profile) cell, "
                "tasks by eligible bytes. No task is asked for more than its capacity (windows "
                "sample_disjoint realises); unfilled quota moves to other tasks of the cell, then "
                "cells of the project, then projects of the tier (under the cap); the rest is "
                "shortfall. Tier weights and the project cap are hard; level weights are soft: a "
                "level that cannot fill its share (or has no tasks in a project) passes the rest "
                "to the project's other levels in proportion to their weights, so achieved level "
                "shares can differ from the requested ones (level_shares). quota = share before "
                "capacity limits, placed = after. shortfall.by_tier sums to total; by_project and "
                "by_level are deficits against quota (partly or wholly covered elsewhere in the "
                "project or tier).")}


def _level_shares(level_quota: dict[str, dict[str, int]], level_placed: dict[str, dict[str, int]],
                  level_w: dict[str, float] | None) -> dict[str, Any]:
    """Requested versus achieved share of the placed windows per ladder level, overall and per tier.

    requested = the normalised --level-weights (every named level, available or not), or without
    them the level's share of the quotas before capacity limits; achieved = placed / total placed.
    """
    def table(quota: dict[str, int], placed: dict[str, int]) -> dict[str, Any]:
        levels = sorted(set(quota) | set(placed) | {lv for lv, w in (level_w or {}).items() if w > 0})
        req_w = ({lv: Fraction(level_w.get(lv, 0.0)) for lv in levels} if level_w is not None
                 else {lv: Fraction(quota.get(lv, 0)) for lv in levels})
        req_sum, total = sum(req_w.values()), sum(placed.values())
        rows = {}
        for lv in levels:
            requested = float(req_w[lv] / req_sum) if req_sum else None
            achieved = placed.get(lv, 0) / total if total else None
            rows[lv] = {"requested": None if requested is None else round(requested, 6),
                        "achieved": None if achieved is None else round(achieved, 6),
                        "deviation": (None if requested is None or achieved is None
                                      else round(achieved - requested, 6)),
                        "quota": quota.get(lv, 0), "placed": placed.get(lv, 0)}
        return {"placed": total, "levels": rows}

    overall_q: dict[str, int] = {}
    overall_p: dict[str, int] = {}
    for tier in level_quota:
        for lv, n in level_quota[tier].items():
            overall_q[lv] = overall_q.get(lv, 0) + n
        for lv, n in level_placed[tier].items():
            overall_p[lv] = overall_p.get(lv, 0) + n
    return {"overall": table(overall_q, overall_p),
            "by_tier": {t: table(level_quota[t], level_placed[t]) for t in sorted(level_quota)},
            "notes": ("Share of the placed train+seen windows per ladder level. requested: the "
                      "normalised --level-weights (or, without them, the level's share of the "
                      "per-project quotas before capacity limits); achieved: placed / total placed; "
                      "deviation = achieved - requested. quota: windows asked of the level before "
                      "capacity limits (a level without tasks in a project is asked nothing there); "
                      "placed: after soft redistribution between the levels of a project.")}


# --------------------------------------------------------------------------- per-task work

# Mappings validated in this process (and, after the pre-pass, by its workers): later loads of
# byte-identical mapping text reuse them instead of validating again. Fork workers inherit it.
_MAPPINGS = ValidatedMappings()


def load_image(scrambled: Path, enc: dict[str, Any], stem: str, *, code_rows_only: bool = False,
               bit_labels: bool = True) -> LoadedImage:
    """One (encoding, image); ``code_rows_only`` (the pre-pass) loads what window sampling needs,
    ``bit_labels`` False (verify) everything but the per-bit label arrays."""
    base = scrambled / enc["dir"]
    if enc["identity"] and not (base / "blind").is_dir():  # --corpus: the corpus image itself
        return load_identity_image(scrambled / f"{stem}.bin", scrambled / f"{stem}.ranges.json",
                                   code_rows_only=code_rows_only, bit_labels=bit_labels)
    if enc["identity"]:
        return load_identity_image(base / "blind" / f"{stem}.bin",
                                   base / "truth" / "ranges" / f"{stem}.ranges.json",
                                   code_rows_only=code_rows_only, bit_labels=bit_labels)
    return load_scrambled_image(base / "blind" / f"{stem}.bin", mapping_path(base, stem),
                                mappings=_MAPPINGS, code_rows_only=code_rows_only, bit_labels=bit_labels)


def _task_key(enc_dir: str, stem: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{enc_dir}\0{stem}".encode()).digest()[:8], "little")


def _origin_ranges(img: dict[str, Any], params: dict[str, Any]) -> list[tuple[Any, Any]]:
    return [(r["start"], r["end"]) for r in img["regions"] if r.get("origin") in params["exclude_origin"]]


def _sampler(task: dict[str, Any], params: dict[str, Any],
             code_rows_only: bool = False) -> tuple[LoadedImage, WindowSampler]:
    enc, img = task["encoding"], task["image"]
    loaded = load_image(Path(params["scrambled"]), enc, img["stem"], code_rows_only=code_rows_only)
    return loaded, _window_sampler(loaded.labels, loaded.offsets, img, params)


def _window_sampler(labels: Any, offsets: OffsetMap, img: dict[str, Any], params: dict[str, Any]) -> WindowSampler:
    """The sampler of one image in one encoding: source intervals mapped through ``offsets``."""
    excluded = offsets.map_ranges(img["excluded_ranges"])
    origin = offsets.map_ranges(_origin_ranges(img, params))
    planned = {reason: offsets.map_ranges(intervals)
               for reason, intervals in img.get("plan_excluded", {}).items()}
    return WindowSampler(labels, excluded=excluded, origin_excluded=origin,
                         window_bytes=params["window_bytes"], align=params["align"],
                         min_code_frac=params["min_code_rows"], labeled_excluded=planned)


def _disjoint_rng(params: dict[str, Any], key: int) -> np.random.Generator:
    return np.random.default_rng([params["rng_seed"], key, 2])


CAPACITY_CACHE_VERSION = 1  # bump when the sampler or anything else that changes a capacity changes


def capacity_cache_key(task: dict[str, Any], params: dict[str, Any]) -> str:
    """Cache key of a task's measured capacity.

    Covers the encoding directory (real path), the stem, size and mtime of the image and of its
    mapping (or ranges sidecar), and every parameter and interval list the capacity depends on.
    """
    enc, img = task["encoding"], task["image"]
    base = Path(params["scrambled"]) / enc["dir"]
    stem = img["stem"]
    truth = (base / "truth" / "ranges" / f"{stem}.ranges.json" if enc["identity"] else mapping_path(base, stem))
    stats = []
    for path in (base / "blind" / f"{stem}.bin", truth):
        try:
            st = path.stat()
            stats.append([str(path.name), st.st_size, st.st_mtime_ns])
        except OSError:
            stats.append([str(path.name), None, None])
    material = [CAPACITY_CACHE_VERSION, os.path.realpath(base), enc["dir"], enc["identity"], stem, stats,
                params["window_bytes"], params["align"], params["min_code_rows"], params["max_chunks"],
                params["rng_seed"], sorted(params["exclude_origin"]), img["excluded_ranges"],
                _origin_ranges(img, params), img.get("plan_excluded", {})]
    blob = json.dumps(material, sort_keys=True, separators=(",", ":"), default=list)
    return hashlib.sha256(blob.encode()).hexdigest()[:40]


def load_capacity_cache(path: Path) -> dict[str, tuple[int, int]]:
    """``key eligible_bytes capacity`` lines -> {key: (eligible_bytes, capacity)}; bad lines are ignored."""
    cache: dict[str, tuple[int, int]] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return cache
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            cache[parts[0]] = (int(parts[1]), int(parts[2]))
    return cache


def append_capacity_cache(path: Path, entries: list[tuple[str, int, int]]) -> None:
    if not entries:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("".join(f"{k} {e} {c}\n" for k, e, c in entries))


_CAPACITY_CACHE: dict[str, tuple[int, int]] | None = None  # set before the pre-pass pool forks
CACHE_FLUSH = 5000
PROGRESS_EVERY = 20000


def probe_task(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Budget pre-pass: eligible code bytes and the windows sample_disjoint realises when unbounded.

    Loads rows only (no per-bit labels): capacity depends on the code rows alone. With a
    capacity cache, a task whose key is cached is not loaded at all.
    """
    task, params = job
    cache_key = None
    if _CAPACITY_CACHE is not None:
        cache_key = capacity_cache_key(task, params)
        hit = _CAPACITY_CACHE.get(cache_key)
        if hit is not None:
            return {"eligible_bytes": hit[0], "capacity": hit[1], "cache_key": None, "mappings": []}
    _, sampler = _sampler(task, params, code_rows_only=True)
    key = _task_key(task["encoding"]["dir"], task["image"]["stem"])
    windows, _ = sampler.sample_disjoint(_disjoint_rng(params, key), None, params["max_chunks"])
    return {"eligible_bytes": sampler.eligible_bytes, "capacity": len(windows), "cache_key": cache_key,
            "mappings": _MAPPINGS.drain()}


CAPACITY_KEY_DIR = "capacity"  # --corpus: the one capacity measurement per image uses this task key


def probe_image(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """--corpus pre-pass: capacity of one image, measured once on its plain code rows (the rows of
    every ordinary encoding) and used for every lane and pass of the image."""
    img, params = job
    root = Path(params["scrambled"])
    data = (root / f"{img['stem']}.bin").read_bytes()
    plain = plain_code_rows(data, load_code_map(root / f"{img['stem']}.ranges.json"))
    sampler = _window_sampler(plain, OffsetMap(None, False), img, params)
    windows, _ = sampler.sample_disjoint(_disjoint_rng(params, _task_key(CAPACITY_KEY_DIR, img["stem"])), None,
                                         params["max_chunks"])
    return {"eligible_bytes": sampler.eligible_bytes, "capacity": len(windows), "mappings": []}


def run_task(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    task, params = job
    enc, img = task["encoding"], task["image"]
    if task.get("count") == 0 and "eligible_bytes" in task:  # budgeted, nothing asked: skip the load
        return {"records": [], "stats": {}, "lengths": [0] * 5, "register_count": None,
                "eligible_bytes": task["eligible_bytes"]}
    loaded, sampler = _sampler(task, params)
    key = _task_key(enc["dir"], img["stem"])
    if params["stride"] is not None:
        windows, stats = sampler.stride(params["stride"])
    elif params["budgeted"]:
        count = task["count"] if task["split"] is None else params["windows_per_image"]
        windows, stats = sampler.sample_disjoint(_disjoint_rng(params, key), count, params["max_chunks"])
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
            "register_count": len(mapping.registers) if mapping is not None and mapping.randomize else None,
            "eligible_bytes": sampler.eligible_bytes, "mappings": _MAPPINGS.drain()}


def run_job(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Build pass: one task (a fresh-encodings task when it has a ``fresh_slot``), plus the
    worker's peak RSS (KiB) so far, for the log. A packed job (``(PACKED, [jobs])``, see
    ``_pack_jobs``) runs its jobs in order and returns ``{"packed": [their results]}``."""
    if job[0] == PACKED:
        return {"packed": [run_job(j) for j in job[1]]}
    result = run_fresh_task(job) if "fresh_slot" in job[0] else run_task(job)
    result["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result


# --------------------------------------------------------------------------- fresh encodings

_SOURCES: dict[str, tuple[bytes, Any, Any]] = {}  # per process: stem -> (bytes, code map, analysis)
SOURCE_CACHE = 2  # source images kept per process (a task's windows share one image)
FRESH_PART = int(os.environ.get("AD_FRESH_PART", "256"))  # largest number of windows one build job writes (larger fresh tasks are split)
FRESH_PACK = os.environ.get("AD_FRESH_PACK", "1") != "0"  # --corpus builds need it (an image's 37 tasks share one source load)  # pack consecutive small fresh jobs up to FRESH_PART windows (0: off)
PACK_MAX_JOBS = 32  # at most this many tasks per packed job (each loads its source and encoding)
CORPUS_PACK_MAX_JOBS = 128  # --corpus: an image's tasks (identity + passes x 9 lanes) are consecutive; pack them together
PACKED = "packed"  # job[0] of a packed job: (PACKED, [job, ...])


def _pack_jobs(jobs: list, corpus_mode: bool = False) -> list:
    """Pack runs of consecutive small fresh jobs into packed jobs of at most FRESH_PART windows,
    so every build job carries about the same number of windows. Order is kept: unpacking the
    packed jobs (``_unpack_results``) gives back ``jobs`` exactly. Non-fresh jobs and jobs of
    FRESH_PART windows or more are never packed."""
    out: list = []
    run: list = []
    total = 0
    max_jobs = CORPUS_PACK_MAX_JOBS if corpus_mode else PACK_MAX_JOBS

    def flush():
        nonlocal run, total
        if len(run) == 1:
            out.append(run[0])
        elif run:
            out.append((PACKED, run))
        run, total = [], 0

    for job in jobs:
        empty = (corpus_mode and job[0] != PACKED and job[0].get("split") is None and job[0].get("count") == 0
                 and "eligible_bytes" in job[0])  # --corpus: budgeted, nothing asked (run_task returns at once)
        if not empty and ("fresh_slot" not in job[0] or (w := _fresh_windows(job)) >= FRESH_PART):
            flush()
            out.append(job)
            continue
        if empty:
            w = 0
        if total + w > FRESH_PART or len(run) >= max_jobs:
            flush()
        run.append(job)
        total += w
    flush()
    return out


def _unpack_results(jobs: list, results):
    """(job, result) pairs in the original job order, with packed jobs and results expanded."""
    for job, result in zip(jobs, results):
        if job[0] == PACKED:
            yield from zip(job[1], result["packed"], strict=True)
        else:
            yield job, result


def fresh_source(scrambled: Path, img: dict[str, Any], template_dir: str | None = None) -> tuple[bytes, Any, Any]:
    """Source bytes, code map and analysis of one image (cached per process).

    Read from the scrambled tree's identity lane (verbatim copies of the corpus image and its
    sidecar); an image missing there (e.g. a nolibc twin) is read from the ``source`` path the
    template directory's manifest names. The bytes must match the index's sha256.
    """
    stem = img["stem"]
    hit = _SOURCES.get(stem)
    if hit is not None:
        return hit
    base = scrambled / IDENTITY_DIR
    bin_path, sidecar = base / "blind" / f"{stem}.bin", base / "truth" / "ranges" / f"{stem}.ranges.json"
    if not base.is_dir():  # --corpus: a flat corpus directory
        bin_path, sidecar = scrambled / f"{stem}.bin", scrambled / f"{stem}.ranges.json"
    elif not bin_path.is_file() and template_dir is not None:
        manifest = json.loads((scrambled / template_dir / "truth" / "manifest.json").read_text(encoding="utf-8"))
        source = next((b.get("source") for b in manifest.get("binaries", []) if b.get("name") == stem), None)
        if source:
            bin_path = Path(source)
            sidecar = bin_path.with_name(f"{stem}.ranges.json")
    try:
        data = bin_path.read_bytes()
        code_map = load_code_map(sidecar)
    except (OSError, ValueError) as exc:
        raise ValueError(f"image {stem}: cannot read the source image for fresh encodings: {exc}") from exc
    if img.get("sha256") and hashlib.sha256(data).hexdigest() != img["sha256"]:
        raise ValueError(f"image {stem}: {bin_path} does not match the index sha256")
    analysis = _scramble_corpus().analyze_source(stem, data, code_map, 0)  # level-independent
    while len(_SOURCES) >= SOURCE_CACHE:
        _SOURCES.pop(next(iter(_SOURCES)))
    _SOURCES[stem] = (data, code_map, analysis)
    return _SOURCES[stem]


def plain_code_rows(data: bytes, code_map: Any) -> CodeRows:
    """Code rows of any ordinary (offset-preserving) encoding of an image: its code ranges' rows.

    The same rows ``labels._ordinary_code_rows`` reads from an ordinary mapping's code ranges,
    which ordinary geometry copies from the source code map.
    """
    rows = (len(data) + 1) // 2
    native = scrambler_backend.engine()
    if native is not None:  # the same row loop in C++, or None: the loop below runs
        code_rows = np.empty(rows, dtype=bool)
        if native.code_rows(code_map.code_ranges, code_rows):
            return CodeRows(bytes(data), code_rows)
        scrambler_backend.note_fallback()
    mark = np.zeros(rows + 1, dtype=np.int64)
    for start, end in code_map.code_ranges:
        mark[start // 2] += 1
        mark[end // 2] -= 1
    return CodeRows(bytes(data), np.cumsum(mark[:-1]) > 0)


def fresh_scramble(seed: int, level: int, randomize: bool, stem: str, source: tuple[bytes, Any, Any], *,
                   bit_labels: bool = True, mapping: Any = None) -> tuple[Any, LoadedImage]:
    """One image under one fresh encoding, through ``scramble_corpus``'s code, in memory.

    Returns the ``ScrambledImage`` (the bytes and mapping ``scramble_corpus.py --seeds SEED
    --levels LEVEL --randomize on|off --images STEM`` writes) and its labels, built from the
    mapping object and transform result without the mapping JSON text
    (``labels.label_transformed_image``).
    """
    sc = _scramble_corpus()
    data, code_map, analysis = source
    if mapping is None:
        mapping = sc.encoding_mapping(seed, level, randomize, analysis.used_registers)
    scrambled = sc.transform_one(stem, data, code_map, mapping, analysis=analysis)
    return scrambled, label_transformed_image(scrambled.data, mapping, scrambled.result.image, bit_labels=bit_labels)


def instruction_spans(analysis: Any) -> tuple[np.ndarray, np.ndarray]:
    """Offsets and end offsets of a source image's instructions, sorted by offset."""
    handle = analysis.__dict__.get("_native") if scrambler_backend.engine() is not None else None
    if handle is not None:  # the native analysis' offsets and lengths, without instruction objects
        offsets, lengths = handle.spans()
        starts = np.frombuffer(offsets, dtype=np.int64)
        ends = starts + np.frombuffer(lengths, dtype=np.int64)
    else:
        insts = analysis.instructions
        starts = np.fromiter((i.offset for i in insts), dtype=np.int64, count=len(insts))
        ends = starts + np.fromiter((i.length for i in insts), dtype=np.int64, count=len(insts))
    order = np.argsort(starts, kind="stable")
    return starts[order], ends[order]


def window_only_scramble(mapping: Any, stem: str, source: tuple[bytes, Any, Any], chunks: Sequence[Any],
                         spans: tuple[np.ndarray, np.ndarray]) -> tuple[Any, LoadedImage, list[Any]]:
    """An ordinary (offset-preserving) encoding applied to one window's bytes only.

    Each chunk is widened to whole instructions, the pieces are concatenated into a small image
    whose code ranges are the source code ranges clipped to the pieces, and that image is
    transformed and labeled like a whole image. Returns the scrambled small image, its labels
    and the chunks re-addressed inside it. An ordinary encoding rewrites each instruction in
    place, so the window cut from this is the window cut from the whole image under ``mapping``
    (``scripts/check_window_only.py`` compares the two record for record).
    """
    from harness.scrambler.image import CodeMap
    from harness.corpus.windows import Chunk
    data, code_map, _ = source
    starts, ends = spans
    pieces, ranges, moved = [], [], []
    base = 0
    for chunk in chunks:
        a, b = chunk.offset, chunk.offset + chunk.size
        i = int(np.searchsorted(starts, a, side="right")) - 1
        if i >= 0 and ends[i] > a:
            a = int(starts[i])
        j = int(np.searchsorted(starts, b - 1, side="right")) - 1
        if j >= 0 and ends[j] > b:
            b = int(ends[j])
        for lo, hi in code_map.code_ranges:
            lo, hi = max(lo, a), min(hi, b)
            if lo < hi:
                ranges.append((base + lo - a, base + hi - a))
        pieces.append(data[a:b])
        moved.append(Chunk(base + chunk.offset - a, chunk.size))
        base += b - a
    small_map = CodeMap(code_ranges=tuple(ranges), base_address=code_map.base_address)
    scrambled = _scramble_corpus().transform_one(stem, b"".join(pieces), small_map, mapping)
    loaded = label_transformed_image(scrambled.data, mapping, scrambled.result.image)
    return scrambled, loaded, moved


def fresh_rng(params: dict[str, Any], key: int, seed: int) -> np.random.Generator:
    """Window position of a randomized fresh encoding: the task's key plus the fresh seed."""
    return np.random.default_rng([params["rng_seed"], key, 3, seed])


def fresh_window(slot: int, enc: dict[str, Any], img: dict[str, Any], source: tuple[bytes, Any, Any],
                 params: dict[str, Any], key: int, plain_rows: CodeRows | None, *,
                 window_only: tuple[Sequence[Any], tuple[np.ndarray, np.ndarray]] | None = None
                 ) -> dict[str, Any]:
    """The first usable seed of window slot ``slot`` and the image under it.

    Seeds ``base + slot * retries + r`` (r = 0, 1, ...) are tried in order; a seed is
    rejected when it is a held-out seed, a seed of a --disjoint-from dataset, a level-1 seed
    whose parcels are little-endian, or (randomized) one whose layout the image cannot be
    transformed into or that has no window position. Raises FreshEncodingError when every seed
    of the slot is rejected.
    """
    fp = params["fresh"]
    sc = _scramble_corpus()
    level, randomize = enc["scrambler_level"], enc["randomize"]
    rejected = {reason: 0 for reason in FRESH_REJECT_REASONS}
    retries = fp["retries"]
    for r in range(retries):
        seed = fp["seed_base"] + slot * retries + r
        if seed in fp["heldout_seeds"]:
            rejected["heldout_seed"] += 1
            continue
        if seed in fp["disjoint_seeds"]:
            rejected["disjoint_from_seed"] += 1
            continue
        mapping = sc.encoding_mapping(seed, level, randomize, source[2].used_registers)
        if level == 1 and mapping.parcel_endian != "big":
            rejected["level1_little_endian"] += 1
            continue
        if window_only is not None and not randomize:
            scrambled, loaded, moved = window_only_scramble(mapping, img["stem"], source, *window_only)
            return {"seed": seed, "scrambled": scrambled, "loaded": loaded, "chunks": moved,
                    "rejected": rejected, "source_chunks": window_only[0]}
        try:
            scrambled, loaded = fresh_scramble(seed, level, randomize, img["stem"], source, mapping=mapping)
        except ValueError:
            if not randomize:
                raise
            rejected["randomized_transform_error"] += 1
            continue
        if not randomize:
            if (len(loaded.labels.data) != len(plain_rows.data)
                    or not np.array_equal(loaded.labels.code_rows, plain_rows.code_rows)):
                raise ValueError(f"image {img['stem']} seed {seed}: ordinary encoding moved code rows")
            return {"seed": seed, "scrambled": scrambled, "loaded": loaded, "chunks": None, "rejected": rejected}
        sampler = _window_sampler(loaded.labels, loaded.offsets, img, params)
        windows, _ = sampler.sample_disjoint(fresh_rng(params, key, seed), 1, params["max_chunks"])
        if not windows:
            rejected["randomized_capacity_0"] += 1
            continue
        return {"seed": seed, "scrambled": scrambled, "loaded": loaded, "chunks": windows[0], "rejected": rejected}
    raise FreshEncodingError(f"{enc['dir']}/{img['stem']} window slot {slot}: all {retries} seeds rejected "
                             f"({', '.join(f'{k} {v}' for k, v in rejected.items() if v)})")


def run_fresh_task(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """A scrambled train-side task of --fresh-encodings: ``count`` windows, each in its own encoding.

    Ordinary template: the window positions and train/seen draws are those the template task
    gets without the flag (ordinary geometry keeps offsets, so the positions hold in every
    ordinary encoding); window k is then cut from the image under the fresh encoding of slot
    ``fresh_slot + k``. Randomized template: window k is sampled (one window, ``fresh_rng``) in
    the layout of slot k's fresh encoding; the train/seen draws are the template task's.
    """
    task, params = job[0], job[1]
    part = job[2] if len(job) > 2 else (0, task["count"])  # windows [k0, k1) of the task
    enc, img = task["encoding"], task["image"]
    fp = params["fresh"]
    source = fresh_source(Path(params["scrambled"]), img, enc["dir"])
    key = _task_key(enc["dir"], img["stem"])
    split_rng = np.random.default_rng([params["rng_seed"], key, 1])
    plain_rows = None
    stats: dict[str, int] = {}
    if enc["randomize"]:
        positions: list[Any] = [None] * task["count"]
        eligible = task["eligible_bytes"]
    else:
        plain_rows = plain_code_rows(source[0], source[1])
        sampler = _window_sampler(plain_rows, OffsetMap(None, False), img, params)
        positions, stats = sampler.sample_disjoint(_disjoint_rng(params, key), task["count"], params["max_chunks"])
        eligible = sampler.eligible_bytes
    out, rows, registers = [], [], []
    rejected = {reason: 0 for reason in FRESH_REJECT_REASONS}
    lengths = np.zeros(5, dtype=np.int64)
    spans = None
    if fp.get("window_only") and not enc["randomize"] and positions:
        spans = instruction_spans(source[2])
    # positions may hold fewer than count windows; a part beyond them writes nothing
    stop = min(part[1], len(positions))
    for _ in range(min(part[0], stop)):  # the train/seen draws of the windows before this part
        split_rng.random()
    for k in range(part[0], stop):
        chunks = positions[k]
        slot = task["fresh_slot"] + k
        got = fresh_window(slot, enc, img, source, params, key, plain_rows,
                           window_only=(chunks, spans) if spans is not None else None)
        for reason, n in got["rejected"].items():
            rejected[reason] += n
        mapping = got["scrambled"].mapping
        encoding_id = fp["id_base"] + slot
        meta = {"level": enc["level"], "seed": got["seed"], "scrambler_level": enc["scrambler_level"],
                "randomize": enc["randomize"], "image_id": img["image_id"], "encoding_id": encoding_id}
        record = assemble_record(got["loaded"].labels, got["chunks"] or chunks, max_chunks=params["max_chunks"],
                                 meta=meta)
        if "source_chunks" in got:  # window-only: offsets are those in the whole image
            for index, chunk in enumerate(got["source_chunks"]):
                record["offset"][index] = chunk.offset
        draw = split_rng.random()
        split = "seen" if draw < params["seen_frac"] else "train"
        lengths += np.bincount(record["length"], minlength=5)[:5]
        out.append((split, record))
        lid = got["scrambled"].language_id
        rows.append((encoding_id, got["seed"], lid, SPLITS.index(split)))
        if mapping.randomize:
            registers.append(len(mapping.registers))
    if part[0] > 0:  # per-task figures are reported by the task's first part only
        stats, eligible = {}, 0
    return {"records": out, "stats": stats, "lengths": lengths.tolist(), "register_count": None,
            "register_counts": sorted(set(registers)), "eligible_bytes": eligible, "fresh_rows": rows,
            "fresh_rejected": rejected}


FRESH_SEED_SCHEME = (
    "Window slots are numbered 0, 1, ... over the scrambled train-side tasks in plan order (the "
    "order records are written), each task taking `count` consecutive slots, so a slot depends "
    "on the plan only (not on --jobs or scheduling). Slot s owns the seeds seed_base + s * "
    "retries + r for r = 0 .. retries - 1 and uses the first one not rejected; its encoding_id is "
    "encoding_id_base + s. A seed is rejected when it is a held-out seed (every seed the "
    "--heldout-seeds list names, in the input or not), a seed of any encoding a --disjoint-from "
    "dataset lists, a scrambler-level-1 seed whose parcel order is little-endian (so scrambler "
    "level 1 keeps meaning big-endian parcels; the little-endian ones equal level 0 of the same "
    "seed), or, for a randomized template, a seed whose layout the image cannot be transformed "
    "into or that leaves no window position. Slots own disjoint seed ranges, so no seed is used "
    "twice (not even at two levels). A slot whose seeds are all rejected fails the build.")


def fresh_plan(planned: dict[str, Any], index: dict[str, Any], disjoint_sets: list[dict[str, set]],
               params: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Fresh-encoding parameters (``params["fresh"]``, read by the workers) and the parent's state."""
    _scramble_corpus()  # loaded before the pool forks
    seed_info = planned["splits"]["seeds"]
    heldout = set(seed_info["heldout"]) | {int(s) for s in seed_info.get("listed", [])}
    disjoint_seeds = set().union(*(s["all_seeds"] for s in disjoint_sets)) - {IDENTITY_SEED}
    forbidden = set().union(*(s["all_language_ids"] for s in disjoint_sets))
    index_lids = {e["language_id"] for e in index["encodings"] if e.get("language_id")}
    identity_ids = [e["encoding_id"] for e in planned["encodings"] if e["identity"]]
    params["fresh"] = {"seed_base": args.fresh_seed_base, "retries": args.fresh_seed_retries,
                       "id_base": max(identity_ids) + 1 if identity_ids else 0,
                       "heldout_seeds": frozenset(heldout), "disjoint_seeds": frozenset(disjoint_seeds),
                       # Opt-in (AD_FRESH_WINDOW_ONLY=1): ordinary encodings are applied to the
                       # window's bytes only, not the whole image (see window_only_scramble).
                       "window_only": os.environ.get("AD_FRESH_WINDOW_ONLY") == "1"}
    return {"params": params["fresh"], "forbidden_language_ids": forbidden | index_lids,
            "forbidden_counts": {"disjoint_from_language_ids": len(forbidden), "index_language_ids": len(index_lids),
                                 "heldout_seeds": len(heldout), "disjoint_from_seeds": len(disjoint_seeds)},
            "language_ids": {}, "seeds": set(), "rows": [], "identity_windows": {},
            "rejected": {reason: 0 for reason in FRESH_REJECT_REASONS}, "slots": 0}


def assign_fresh_slots(jobs: list[tuple[dict[str, Any], dict[str, Any]]], state: dict[str, Any]) -> None:
    """Give every scrambled train-side task with a quota its first window slot (``fresh_slot``)."""
    cursor = 0
    for task, _ in jobs:
        if task["split"] is None and not task["encoding"]["identity"] and task.get("count", 0) > 0:
            task["fresh_slot"] = cursor
            cursor += task["count"]
    state["slots"] = cursor
    fp = state["params"]
    if fp["seed_base"] + cursor * fp["retries"] > np.iinfo(np.int32).max or fp["id_base"] + cursor > np.iinfo(np.int32).max:
        raise UsageError(f"--fresh-seed-base {fp['seed_base']}: {cursor} window slots x {fp['retries']} seeds "
                         "do not fit the int32 seed and encoding_id fields")


def record_fresh_result(state: dict[str, Any], task: dict[str, Any], result: dict[str, Any]) -> None:
    """Check a task's fresh encodings as they arrive: no seed or language_id twice, none forbidden."""
    enc, img = task["encoding"], task["image"]
    if "fresh_rows" not in result:
        if enc["identity"]:
            eid = enc["encoding_id"]
            state["identity_windows"][eid] = state["identity_windows"].get(eid, 0) + len(result["records"])
        elif result["records"]:
            raise FreshEncodingError(f"{enc['dir']}/{img['stem']}: scrambled windows written in the template encoding")
        return
    fp = state["params"]
    for eid, seed, lid, split_index in result["fresh_rows"]:
        where = f"{enc['dir']}/{img['stem']} fresh seed {seed} (encoding_id {eid})"
        if seed in state["seeds"] or seed in fp["heldout_seeds"] or seed in fp["disjoint_seeds"]:
            raise FreshEncodingError(f"{where}: seed used twice, held out or used by a --disjoint-from dataset")
        if lid in state["forbidden_language_ids"]:
            raise FreshEncodingError(f"{where}: language_id {lid} is an encoding of a --disjoint-from dataset "
                                     "or of the scrambled input")
        if lid in state["language_ids"]:
            raise FreshEncodingError(f"{where}: language_id {lid} equals that of encoding_id "
                                     f"{state['language_ids'][lid]}")
        if not lid.startswith(LANGUAGE_PREFIX):
            raise FreshEncodingError(f"{where}: language_id {lid} lacks the prefix {LANGUAGE_PREFIX}")
        state["language_ids"][lid] = eid
        state["seeds"].add(seed)
        state["rows"].append((eid, seed, enc["scrambler_level"], enc["level"], enc["randomize"], img["image_id"],
                              lid[len(LANGUAGE_PREFIX):], enc["encoding_id"], split_index, 1))
    for reason, n in result["fresh_rejected"].items():
        state["rejected"][reason] += n


ENCODING_COLUMNS = {
    "encoding_id": ("int32", "the value records store; rows sorted by it"),
    "seed": ("int32", "scrambler seed; -1 for the identity lane"),
    "scrambler_level": ("int8", "scrambler --level; -1 for the identity lane"),
    "level": ("uint8", "design ladder level 0-4"),
    "randomize": ("bool", "scrambler --randomize"),
    "image_id": ("int32", "the one image this encoding was applied to; -1 for an encoding not tied to one image "
                          "(the identity lane)"),
    "language_id": ("S64", "the 64 hex digits of the language_id after language_id_prefix; empty for the "
                           "identity lane"),
    "windows": ("int32", "windows written in this encoding"),
    "template_encoding_id": ("int32", "index into template_encodings: the planned (encoding, image) task whose "
                                      "quota and window positions (ordinary) or train/seen draws this window "
                                      "takes; the identity lane is its own template"),
    "split": ("int8", "index into splits_order of the window's split; -1 for an encoding with several windows "
                      "(the identity lane)"),
}


def finish_fresh(state: dict[str, Any], document: dict[str, Any], planned: dict[str, Any],
                 args: argparse.Namespace) -> None:
    """Write ``encodings.npz`` and turn ``document`` into the fresh-encodings shape."""
    rows = list(state["rows"])  # (id, seed, scrambler level, level, randomize, image, language, template, split, windows)
    for e in planned["encodings"]:
        windows = state["identity_windows"].get(e["encoding_id"], 0)
        if e["identity"] and windows:
            rows.append((e["encoding_id"], IDENTITY_SEED, -1, e["level"], False, -1, "", e["encoding_id"], -1, windows))
    rows.sort(key=lambda r: r[0])
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids):
        raise FreshEncodingError("an encoding_id was assigned twice")
    arrays = {
        "encoding_id": np.asarray(ids, dtype=np.int32),
        "seed": np.asarray([r[1] for r in rows], dtype=np.int32),
        "scrambler_level": np.asarray([r[2] for r in rows], dtype=np.int8),
        "level": np.asarray([r[3] for r in rows], dtype=np.uint8),
        "randomize": np.asarray([r[4] for r in rows], dtype=np.bool_),
        "image_id": np.asarray([r[5] for r in rows], dtype=np.int32),
        "language_id": np.asarray([r[6].encode("ascii") for r in rows], dtype="S64"),
        "template_encoding_id": np.asarray([r[7] for r in rows], dtype=np.int32),
        "split": np.asarray([r[8] for r in rows], dtype=np.int8),
        "windows": np.asarray([r[9] for r in rows], dtype=np.int32),
    }
    path = args.out / ENCODINGS_FILE
    write_npz(path, arrays)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    fp = state["params"]
    scrambled_rows = arrays["seed"] >= 0
    document["parameters"].update({"fresh_encodings": True, "fresh_seed_base": fp["seed_base"],
                                   "fresh_seed_retries": fp["retries"]})
    document["template_encodings"] = document["encodings"]
    file_ref = {"file": ENCODINGS_FILE, "sha256": sha}
    document["encodings"] = {
        **file_ref, "rows": len(rows), "sorted_by": "encoding_id", "language_id_prefix": LANGUAGE_PREFIX,
        "splits_order": list(SPLITS),
        "columns": {name: {"dtype": dtype, "meaning": meaning} for name, (dtype, meaning) in ENCODING_COLUMNS.items()},
        "notes": ("One row per encoding records use. With --fresh-encodings every scrambled window has its own "
                  "encoding (windows = 1), applied to that window's image alone; the identity lane (L0) is one "
                  "row as without the flag. template_encodings lists the planned encodings (the scrambled "
                  "input's directories) the plan, quotas and positions come from; records never use their ids "
                  "except the identity lane's, which keeps its id."),
    }
    document["train_side"] = {
        "seeds": {**file_ref, "column": "seed", "rows": "all", "count": int(len(np.unique(arrays["seed"])))},
        "language_ids": {**file_ref, "column": "language_id", "rows": "all with a non-empty language_id",
                         "prefix": LANGUAGE_PREFIX, "count": int(scrambled_rows.sum())},
        "notes": ("Every encoding of this dataset is on the train side (its windows are in train or seen); "
                  "--disjoint-from reads the seeds and language_ids from the file."),
    }
    seen_meaning = (
        "seen windows are drawn per window (seen_frac) from train-side programs, with the draws the plan "
        "makes without --fresh-encodings. With --fresh-encodings each scrambled window has its own "
        "encoding, so a seen scrambled window's encoding (seed and language_id) appears nowhere in train: "
        "seen measures seen programs under unseen encodings. Identity-lane (L0) seen windows share the one "
        "identity encoding with train, as without the flag.")
    document["splits"]["seen_meaning"] = seen_meaning
    document["fresh_encodings"] = {
        "seed_base": fp["seed_base"], "retries_per_slot": fp["retries"], "encoding_id_base": fp["id_base"],
        "slots": state["slots"], "windows": int(scrambled_rows.sum()), "seed_scheme": FRESH_SEED_SCHEME,
        "rejected_seeds": dict(state["rejected"]),
        "rejected_seeds_notes": ("Seeds tried and rejected over all slots, by reason (see seed_scheme); "
                                 "randomized_capacity_0 counts fresh randomized layouts with no window position."),
        "forbidden": state["forbidden_counts"],
        "uniqueness": ("Checked as windows are written (and again by --verify): every scrambled window's "
                       "language_id differs from every other window's, from every language_id any "
                       "--disjoint-from dataset lists (all its encodings, held-out ones included) and from every "
                       "encoding of the scrambled input; no fresh seed is a held-out seed or a seed of a "
                       "--disjoint-from dataset; no seed is used twice. A violation fails the build (exit 3)."),
        "positions": ("Ordinary template (encoding e, image i, q windows): the q window positions and train/seen "
                      "draws are exactly those of (e, i) without the flag (ordinary geometry keeps offsets); "
                      "window k is cut from image i under slot k's fresh encoding. Randomized template: q fresh "
                      "randomized encodings of image i alone (registers from that image's used registers), one "
                      "window each, sampled by sample_disjoint in its own layout with rng default_rng([rng_seed, "
                      "task key, 3, fresh seed]); train/seen draws as for (e, i)."),
        "scrambling": ("Through scramble_corpus.py (encoding_mapping + transform_one = scramble_image), in memory; "
                       "scramble_corpus.py --seeds SEED --levels LEVEL --randomize on|off --images STEM writes the "
                       "same bytes and mapping. Labels are built from the mapping object and transform result "
                       "(labels.label_transformed_image), which equals loading the written mapping."),
        "seen": seen_meaning,
    }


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


def dataset_document(args, index, planned, counts, stats, coverage, shards, budget, composition,
                     disjoint_checked) -> dict[str, Any]:
    params = {
        "window_bytes": args.window_bytes, "align": args.align,
        "windows_per_image": args.windows_per_image, "stride": args.stride,
        "max_chunks": args.max_chunks, "min_code_rows": args.min_code_rows,
        "exclude_origin": sorted(set(args.exclude_origin)), "heldout_seeds": args.heldout_seeds,
        "heldout_projects": args.heldout_projects, "heldout_programs": args.heldout_programs, "seen_frac": args.seen_frac,
        "heldout_programs_tiers": args.heldout_programs_tier_list,  # None = every tier
        "exclude_groups": str(args.exclude_groups) if getattr(args, "exclude_groups", None) else None,
        "split_seed": args.split_seed, "shard_size": args.shard_size, "rng_seed": args.rng_seed,
        "sampling": sampling_mode(args), "target_windows": args.target_windows,
        "tier_weights": args.tier_weight_map, "project_cap": args.project_cap,
        "level_weights": args.level_weight_map, "profile_weights": args.profile_weight_map,
        "train_seeds": args.train_seeds, "emit": args.emit,
        "disjoint_from": [str(d) for d in args.disjoint_from],
        "disjoint_encodings_from": [str(d) for d in getattr(args, "disjoint_encodings_from", [])],
        "heldout_superset_of": [str(d) for d in getattr(args, "heldout_superset_of", [])],
        "corpus": str(args.corpus) if getattr(args, "corpus", None) else None,
        "passes": args.passes if getattr(args, "corpus", None) else None, "share_identity": args.share_identity,
    }
    encodings = [{k: v for k, v in e.items() if k != "images"} | {"image_count": len(e["images"])}
                 for e in planned["encodings"]]
    images = [{k: img[k] for k in ("image_id", "stem", "group", "sha256", "size", "project", "program", "tier",
                                   "lane", "compiler", "profile")} for img in planned["images"]]
    document = {
        "format": DATASET_FORMAT,
        "stage": args.stage,
        "parameters": params,
        "source": {"index_format": index.get("format"), "scrambler_rev": index.get("scrambler_rev"),
                   "corpus_sha256": index.get("corpus_sha256")},
        "record_format": record_format(args.window_bytes, args.max_chunks),
        "labels": label_enums(),
        "images": images,
        "encodings": encodings,
        "splits": planned["splits"],
        "holdout_sets": planned["holdout_sets"],
        "holdout_fingerprint": planned["holdout_fingerprint"],
        "train_side": planned["train_side"],
        "disjoint_from": disjoint_checked,
        "identity_lane_sharing": {
            "share_identity": args.share_identity,
            "in_train_side": IDENTITY_SEED in planned["train_side"]["seeds"],
            "shared_with": [{"dir": c["dir"], "stage": c["stage"]} for c in disjoint_checked
                            if c["identity_lane_shared"]],
            "notes": ("With --share-identity the identity lane (seed -1, L0, the one real encoding) may "
                      "be in the train side of this dataset and of --disjoint-from datasets also built "
                      "with the flag, so both may hold the same real RV32IMC windows; shared_with lists "
                      "the datasets checked here that do. Scrambled seeds, their language_ids and the "
                      "hold-out sets are checked as without the flag. A dataset built earlier with the "
                      "flag records share_identity only; its partners are named by the later run."),
        },
        "counts": counts,
        "ordering": ("Records are written in (encoding dir, image stem, sampling) order, not shuffled; "
                     "loaders should shuffle across shards."),
        "shards": shards,
        "skipped": stats,
        "skipped_encodings": planned["skipped_encodings"],
        "dedup": planned["dedup"],
        "skipped_notes": (
            "Window-sampling counters count rejected draws; duplicate_language_id counts (encoding, "
            "image) pairs dropped because an encoding with the same language_id (same ISA, so "
            "identical bytes and labels) already covers the image; the lowest scrambler level is "
            "kept. skipped_encodings lists each affected directory. quarantined_group counts "
            "(encoding, image) pairs of quarantined groups; dedup_cross_project and dedup_common count "
            "windows skipped by the deduplication share test (see dedup). not_train_seed and "
            "not_emitted count (encoding, image) pairs left out by --train-seeds and --emit; "
            "fill_rejected counts packed windows sample_disjoint rejected in its fill phase."),
        "composition": composition["cells"],
        "windows_by_compiler": composition["compiler"],
        "windows_by_profile": composition["profile"],
        "composition_notes": (
            "composition[split][tier][project][level] over the tasks of that cell: windows, "
            "eligible_bytes (code bytes outside excluded ranges, excluded-origin regions and "
            "deduplicated intervals; a train/seen task counts in both train and seen) and coverage "
            "= windows x window_bytes / eligible_bytes (windows may also hold non-code and some "
            "excluded-origin bytes, so coverage is not bounded by 1; in flat and stride modes "
            "windows overlap). Tier 'untiered' = images without corpus.tier."),
        "ladder_coverage": {"rungs": LADDER_RUNGS, "limits": LADDER_LIMITS, "observed": coverage},
    }
    if budget is not None:
        document.update({"weights": budget["weights"], "quotas": budget["quotas"],
                         "shortfall": budget["shortfall"], "warnings": budget["warnings"],
                         "level_shares": budget["level_shares"], "budget_notes": budget["notes"]})
    return document


def sampling_mode(args: argparse.Namespace) -> str:
    return "budgeted" if args.target_windows is not None else "stride" if args.stride is not None else "flat"


# --------------------------------------------------------------------------- main build

_POOL_JOBS: tuple[Any, list] | None = None  # (func, jobs) of the pool being forked


def _call_index(i: int):
    func, jobs = _POOL_JOBS
    log_dir = os.environ.get("AD_JOB_LOG")
    if not log_dir:
        return func(jobs[i])
    job = jobs[i]
    task = job[1][0][0] if job[0] == "packed" else job[0]
    desc = (f"{task['encoding']['dir']} {task['image']['stem']} count={task.get('count')} part={job[2] if len(job) > 2 else ''}"
            if isinstance(task, dict) and "encoding" in task else str(type(task)))
    path = os.path.join(log_dir, f"worker-{os.getpid()}.log")
    t0 = time.monotonic()
    with open(path, "a") as fh:
        fh.write(f"start {i} {desc}\n")
    out = func(job)
    with open(path, "a") as fh:
        fh.write(f"done {i} {time.monotonic() - t0:.2f}s\n")
    return out


IMAP_WINDOWS_IN_FLIGHT = 8_000  # bound on windows submitted but not yet consumed (about 240 MB of records)


def _job_windows(job: tuple) -> int:
    """Windows a build job will return, for bounding the work in flight (an estimate for non-budgeted tasks)."""
    if job[0] == PACKED:
        return max(1, sum(_fresh_windows(j) for j in job[1]))
    if len(job) > 2:
        return job[2][1] - job[2][0]
    task = job[0]
    return max(1, int(task.get("count") or 64)) if isinstance(task, dict) else 1


def _fresh_windows(job: tuple) -> int:
    """Windows a fresh build job (whole task or part) asks for: exact, 0 allowed."""
    if len(job) > 2:
        return job[2][1] - job[2][0]
    return int(job[0].get("count") or 0)


WORKER_POLL_S = 10.0  # how often a wait for a result checks that no pool worker has died


class WorkerDied(RuntimeError):
    """A pool worker exited while jobs were outstanding: its job's result will never arrive."""


def _get_or_raise(handle, pool, seen_workers: list):
    """``handle.get()``, but raise instead of waiting forever when a worker died.

    multiprocessing.Pool replaces a worker that dies (e.g. SIGKILL from the OOM killer) but the
    job it was running is lost and its AsyncResult never completes. Pool workers here never exit
    on their own (no maxtasksperchild), so any worker that has exited means a lost job.
    """
    while True:
        try:
            return handle.get(timeout=WORKER_POLL_S)
        except multiprocessing.TimeoutError:
            pass
        for p in list(pool._pool):
            if p not in seen_workers:
                seen_workers.append(p)
        dead = [(p.pid, p.exitcode) for p in seen_workers if p.exitcode not in (None, 0)]  # 0: maxtasksperchild retirement
        if dead:
            pool.terminate()
            raise WorkerDied(f"pool worker(s) exited mid-build (pid, exitcode; -9 = SIGKILL, e.g. OOM): {dead}")


def _imap(func, jobs: list, workers: int, chunksize: int = 1):
    """``map`` in order, through a fork pool when ``workers`` > 1; returns (iterator, pool).

    Workers inherit ``jobs`` through the fork and receive only indices, in batches of
    ``chunksize``, so tasks are never pickled.
    """
    global _POOL_JOBS
    if workers > 1:
        _POOL_JOBS = (func, jobs)  # kept while the pool lives (a replacement worker forks again)
        # Move every object that exists now (the plan, image tables) out of the collector's reach, so
        # the forked workers do not touch and copy those pages when they collect garbage.
        import gc
        gc.collect()
        gc.freeze()
        pool = multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=int(os.environ.get("AD_MAXTASKS", "0")) or None)

        def bounded():
            # Results are consumed in job order. imap alone queues every job at once, so results
            # finishing ahead of a slow job pile up without limit; draining fixed blocks instead
            # leaves workers idle behind each block's slowest job. Keep a sliding window: submit
            # ahead until the windows in flight reach the bound (always at least 4 jobs per
            # worker), and refill as the oldest job is consumed.
            if func is not run_job:
                yield from pool.imap(_call_index, range(len(jobs)), chunksize=chunksize)
                return
            from collections import deque
            seen_workers: list = list(pool._pool)
            pending: deque = deque()
            in_flight = 0
            nxt = 0
            while nxt < len(jobs) or pending:
                while nxt < len(jobs) and (in_flight < IMAP_WINDOWS_IN_FLIGHT or len(pending) < 4 * workers):
                    w = _job_windows(jobs[nxt])
                    pending.append((pool.apply_async(_call_index, (nxt,)), w))
                    in_flight += w
                    nxt += 1
                handle, w = pending.popleft()
                in_flight -= w
                yield _get_or_raise(handle, pool, seen_workers)
        return bounded(), pool
    return map(func, jobs), None


def _tier(img: dict[str, Any]) -> str:
    return img["tier"] or UNTIERED


def budget_plan(planned: dict[str, Any], params: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Probe the train-side tasks, allocate --target-windows and set each task's ``count``."""
    profile_w = args.profile_weight_map or {}
    side = [t for t in planned["tasks"] if t["split"] is None]
    probe = [t for t in side if profile_w.get(t["image"]["profile"], 1.0) > 0]
    global _CAPACITY_CACHE
    cache_path = args.capacity_cache
    _CAPACITY_CACHE = load_capacity_cache(cache_path) if cache_path is not None else None
    cached_before = len(_CAPACITY_CACHE or {})
    started = time.monotonic()
    if params.get("corpus_mode"):  # capacity once per image, shared by every lane and pass
        by_stem = {}
        for t in probe:
            by_stem.setdefault(t["image"]["stem"], t["image"])
        stems = sorted(by_stem)
        img_results, pool = _imap(probe_image, [(by_stem[st], params) for st in stems], args.jobs, chunksize=8)
        try:
            per_image = dict(zip(stems, img_results))
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        log(f"capacity: {len(stems)} images measured once in {time.monotonic() - started:.1f}s "
            f"({sum(r['capacity'] for r in per_image.values())} windows per pass and lane)")
        results, pool = iter([{**per_image[t["image"]["stem"]], "cache_key": None, "mappings": []} for t in probe]), None
    else:
        results, pool = _imap(probe_task, [(t, params) for t in probe], args.jobs, chunksize=16)
    new_entries: list[tuple[str, int, int]] = []
    pending: list[tuple[str, int, int]] = []  # appended every CACHE_FLUSH results, so a crash keeps them
    try:
        measured = {}
        for n, (t, r) in enumerate(zip(probe, results), 1):
            measured[id(t)] = r
            _MAPPINGS.merge(r.pop("mappings"))
            if r.get("cache_key") is not None:
                new_entries.append((r["cache_key"], r["eligible_bytes"], r["capacity"]))
                pending.append(new_entries[-1])
                if len(pending) >= CACHE_FLUSH:
                    append_capacity_cache(cache_path, pending)
                    pending = []
            if n % PROGRESS_EVERY == 0:
                elapsed = time.monotonic() - started
                log(f"pre-pass: {n}/{len(probe)} tasks, {n / elapsed:.1f} tasks/s")
        if cache_path is not None:
            append_capacity_cache(cache_path, pending)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        _CAPACITY_CACHE = None
    if cache_path is not None:
        log(f"capacity cache {cache_path}: {len(probe) - len(new_entries)} of {len(probe)} tasks cached "
            f"({cached_before} entries before, {len(new_entries)} added)")
    log(f"pre-pass: {len(probe)} tasks in {time.monotonic() - started:.1f}s")
    units = []
    for t in probe:
        r = measured[id(t)]
        t["eligible_bytes"], t["capacity"] = r["eligible_bytes"], r["capacity"]
        units.append({"key": (t["encoding"]["dir"], t["image"]["stem"]), "tier": _tier(t["image"]),
                      "project": t["image"]["project"], "level": f"L{t['encoding']['level']}",
                      "profile": t["image"]["profile"], "eligible_bytes": r["eligible_bytes"],
                      "capacity": r["capacity"]})
    budget = allocate(units, args)
    excluded = sorted({t["image"]["profile"] for t in side} - {t["image"]["profile"] for t in probe})
    if excluded:  # never probed, so allocate did not see them
        budget["warnings"].append(f"profiles {excluded} have weight 0 and get no windows")
    for t in side:
        t["count"] = budget["task_quota"].get((t["encoding"]["dir"], t["image"]["stem"]), 0)
    budget["capacity"] = {"windows": sum(u["capacity"] for u in units),
                          "eligible_bytes": sum(u["eligible_bytes"] for u in units),
                          "by_tier": {}}
    for u in units:
        row = budget["capacity"]["by_tier"].setdefault(u["tier"], {"windows": 0, "eligible_bytes": 0, "projects": {}})
        row["windows"] += u["capacity"]
        row["eligible_bytes"] += u["eligible_bytes"]
        prow = row["projects"].setdefault(u["project"], {"windows": 0, "eligible_bytes": 0})
        prow["windows"] += u["capacity"]
        prow["eligible_bytes"] += u["eligible_bytes"]
    budget["quotas"] = {"target_windows": args.target_windows, "placed": sum(budget["task_quota"].values()),
                        "capacity": budget["capacity"], "tiers": budget["quotas"]}
    return budget


def build(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    if args.corpus is not None:
        index = corpus_index(args.corpus, args.passes, args.skip_nolibc_twins, args.jobs)
        log(f"corpus: {len(index['images'])} images, {args.passes} passes x {len(CORPUS_LANES)} lanes "
            f"+ identity ({index['nolibc_twins_skipped']} nolibc twins out of plain lanes), "
            f"{time.monotonic() - started:.1f}s")
    else:
        index = load_index(args.scrambled)
    planned = plan(index, args)
    fresh = bool(getattr(args, "fresh_encodings", False))
    disjoint_checked = check_disjoint_from(planned, args.disjoint_from, args.share_identity, fresh=fresh)
    disjoint_sets = [c.pop("_sets") for c in disjoint_checked]
    for d in args.disjoint_encodings_from:
        path = Path(d) / "dataset.json"
        if not path.is_file():
            raise UsageError(f"--disjoint-encodings-from {d}: {path} not found")
        sets = dataset_encoding_sets(Path(d), json.loads(path.read_text(encoding="utf-8")))
        disjoint_sets.append(sets)
        log(f"disjoint encodings from {d}: {len(sets['all_seeds'])} seeds, {len(sets['all_language_ids'])} language_ids")
    for d in args.heldout_superset_of:
        theirs = json.loads((Path(d) / "dataset.json").read_text(encoding="utf-8"))["holdout_sets"]
        for key in ("groups", "projects"):
            missing = sorted(set(theirs.get(key, [])) - set(planned["holdout_sets"][key]))
            if missing:
                raise UsageError(f"--heldout-superset-of {d}: {len(missing)} held-out {key} of it are not held "
                                 f"out here, first {missing[:5]}")
        log(f"hold-outs include every group ({len(theirs.get('groups', []))}) and project "
            f"({len(theirs.get('projects', []))}) held out by {d}")
    if args.out.exists() and any(args.out.iterdir()):
        raise UsageError(f"--out {args.out} exists and is not empty")
    params = {"scrambled": str(args.root), "corpus_mode": args.corpus is not None, "window_bytes": args.window_bytes, "align": args.align,
              "stride": args.stride, "windows_per_image": args.windows_per_image,
              "max_chunks": args.max_chunks, "min_code_rows": args.min_code_rows,
              "exclude_origin": frozenset(args.exclude_origin), "seen_frac": args.seen_frac,
              "rng_seed": args.rng_seed, "budgeted": args.target_windows is not None}
    budget = budget_plan(planned, params, args) if params["budgeted"] else None
    if getattr(args, "plan_only", False):
        if budget is not None:
            by_level: dict[str, int] = {}
            for t in planned["tasks"]:
                if t["split"] is None and t.get("count"):
                    lv = f"L{t['encoding']['level']}"
                    by_level[lv] = by_level.get(lv, 0) + t["count"]
            log(f"plan-only: target {args.target_windows} placed {budget['quotas']['placed']} "
                f"capacity {budget['capacity']['windows']} shortfall {budget['shortfall']['total']} "
                f"by level {dict(sorted(by_level.items()))} warnings {budget['warnings'][:3]}")
            # Per tier: windows placed, programs and projects with windows, unique eligible code
            # bytes (per image the largest eligible_bytes over its probed tasks, i.e. one lane)
            # and draws per code byte = placed x window_bytes / unique eligible bytes.
            img_bytes: dict[int, int] = {}
            tier_rows: dict[str, dict[str, Any]] = {}
            for t in planned["tasks"]:
                if t["split"] is not None or "eligible_bytes" not in t:
                    continue
                img = t["image"]
                img_bytes[img["image_id"]] = max(img_bytes.get(img["image_id"], 0), int(t["eligible_bytes"]))
                row = tier_rows.setdefault(_tier(img), {"placed": 0, "images": set(), "groups": set(),
                                                        "projects": set(), "by_level": {}})
                row["images"].add(img["image_id"])
                if t.get("count"):
                    row["placed"] += t["count"]
                    row["groups"].add(img["group"])
                    row["projects"].add(img["project"])
                    lv = f"L{t['encoding']['level']}"
                    row["by_level"][lv] = row["by_level"].get(lv, 0) + t["count"]
            placed_all = max(1, budget["quotas"]["placed"])
            for tier, row in sorted(tier_rows.items()):
                ub = sum(img_bytes[i] for i in row["images"])
                lv = {k: round(100 * v / max(1, row["placed"]), 2) for k, v in sorted(row["by_level"].items())}
                log(f"plan-only tier {tier}: placed {row['placed']} ({100 * row['placed'] / placed_all:.2f}%), "
                    f"groups {len(row['groups'])}, projects {len(row['projects'])}, unique eligible bytes {ub}, "
                    f"draws per code byte {row['placed'] * args.window_bytes / max(1, ub):.2f}, levels % {lv}")
        log(f"plan-only: planned in {time.monotonic() - started:.1f}s")
        return {}
    fresh_state = fresh_plan(planned, index, disjoint_sets, params, args) if fresh else None
    args.out.mkdir(parents=True, exist_ok=True)
    writers = {s: ShardWriter(args.out / s, args.shard_size, args.window_bytes, args.max_chunks) for s in SPLITS}
    counts = {s: {"windows": 0, "by_level": {f"L{i}": 0 for i in range(5)}} for s in SPLITS}
    stats: dict[str, int] = {k: v for k, v in planned["skipped_selection"].items() if v}
    duplicates = sum(e["skipped_images"] for e in planned["skipped_encodings"])
    if planned["skipped_quarantine"]:
        stats["quarantined_group"] = planned["skipped_quarantine"]
        log(f"quarantined {len(planned['splits']['quarantined'])} groups "
            f"({planned['skipped_quarantine']} (encoding, image) pairs)")
    if duplicates:
        stats["duplicate_language_id"] = duplicates  # (encoding, image) pairs, see skipped_encodings
        for e in planned["skipped_encodings"]:
            log(f"skip {e['dir']}: language_id duplicates {e['duplicate_of']} "
                f"({e['skipped_images']} images skipped, {e['kept_images']} kept)")
    coverage = {"windows_by_level": {f"L{i}": 0 for i in range(5)}, "windows_by_lane": {},
                "start_rows_by_length_parcels": {str(n): 0 for n in range(1, 5)},
                "randomized_register_counts": {}}
    cells: dict[str, dict[str, dict[str, dict[str, dict[str, int]]]]] = {}
    by_compiler: dict[str, dict[str, int]] = {}
    by_profile: dict[str, dict[str, int]] = {}
    profile_w = args.profile_weight_map or {}
    jobs = [(task, params) for task in planned["tasks"]
            if not (params["budgeted"] and task["split"] is None and profile_w.get(task["image"]["profile"], 1.0) <= 0)]
    if fresh_state is not None:
        assign_fresh_slots(jobs, fresh_state)
        # Split large fresh tasks into parts of at most FRESH_PART windows, so one large image
        # does not hold a worker for minutes. Parts are consumed in order, so the output is the
        # same as with whole tasks.
        split_jobs = []
        for task, p in jobs:
            count = task.get("count", 0) if "fresh_slot" in task else 0
            if count > FRESH_PART:
                split_jobs.extend((task, p, (k0, min(count, k0 + FRESH_PART))) for k0 in range(0, count, FRESH_PART))
            else:
                split_jobs.append((task, p))
        jobs = split_jobs
    n_tasks = len(jobs)
    if fresh_state is not None and FRESH_PACK:
        # Pack consecutive small fresh jobs into one job of up to FRESH_PART windows, so the
        # workers are balanced by windows rather than tasks. The worker runs a pack's jobs in
        # order and the results are unpacked in order below: the output is unchanged.
        packed_jobs = _pack_jobs(jobs, corpus_mode=params["corpus_mode"])
        log(f"build: packed {n_tasks} fresh jobs into {len(packed_jobs)} (FRESH_PART={FRESH_PART})")
        jobs = packed_jobs
    results, pool = _imap(run_job, jobs, args.jobs, chunksize=1 if fresh else 4)
    build_started = time.monotonic()
    max_rss = 0
    written_so_far = 0
    try:
        for n, (job, result) in enumerate(_unpack_results(jobs, results), 1):
            task = job[0]
            first_part = len(job) < 3 or job[2][0] == 0
            written_so_far += len(result["records"])
            max_rss = max(max_rss, result.pop("max_rss_kib", 0))
            if n % PROGRESS_EVERY == 0 or (fresh and n % 500 == 0):
                elapsed = time.monotonic() - build_started
                log(f"build: {n}/{n_tasks} tasks, {written_so_far} windows, {n / elapsed:.1f} tasks/s, "
                    f"{written_so_far / elapsed:.1f} windows/s, peak worker RSS {max_rss / 1024:.0f} MiB")
            enc, img = task["encoding"], task["image"]
            if fresh_state is not None:
                record_fresh_result(fresh_state, task, result)
            _MAPPINGS.merge(result.get("mappings", ()))  # so --verify reuses them
            level = f"L{enc['level']}"
            for split in ((task["split"],) if task["split"] else ("train", "seen")):
                cell = cells.setdefault(split, {}).setdefault(_tier(img), {}).setdefault(img["project"], {}) \
                    .setdefault(level, {"windows": 0, "eligible_bytes": 0, "tasks": 0})
                cell["eligible_bytes"] += int(result["eligible_bytes"])
                cell["tasks"] += 1 if first_part else 0
            for split, record in result["records"]:
                writers[split].add(record)
                counts[split]["windows"] += 1
                counts[split]["by_level"][level] += 1
                coverage["windows_by_level"][level] += 1
                cells[split][_tier(img)][img["project"]][level]["windows"] += 1
                by_compiler.setdefault(split, {})[img["compiler"]] = by_compiler.get(split, {}).get(img["compiler"], 0) + 1
                by_profile.setdefault(split, {})[img["profile"]] = by_profile.get(split, {}).get(img["profile"], 0) + 1
                lane = "identity" if enc["identity"] else f"scrambler-l{enc['scrambler_level']}" + (
                    "-r" if enc["randomize"] else "")
                coverage["windows_by_lane"][lane] = coverage["windows_by_lane"].get(lane, 0) + 1
            for n in range(1, 5):
                coverage["start_rows_by_length_parcels"][str(n)] += int(result["lengths"][n])
            if result["register_count"] is not None:
                coverage["randomized_register_counts"].setdefault(enc["dir"], [])
                coverage["randomized_register_counts"][enc["dir"]].append(result["register_count"])
            if result.get("register_counts"):
                coverage["randomized_register_counts"].setdefault(enc["dir"], [])
                coverage["randomized_register_counts"][enc["dir"]].extend(result["register_counts"])
            for k, v in result["stats"].items():
                stats[k] = stats.get(k, 0) + int(v)
    except BaseException:
        if pool is not None:
            pool.terminate()  # do not wait for the remaining tasks of a failed build
        raise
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
    for split in cells.values():
        for tier in split.values():
            for project in tier.values():
                for cell in project.values():
                    cell["coverage"] = (round(cell["windows"] * args.window_bytes / cell["eligible_bytes"], 6)
                                        if cell["eligible_bytes"] else None)
    composition = {"cells": _sorted_tree(cells), "compiler": _sorted_tree(by_compiler),
                   "profile": _sorted_tree(by_profile)}
    if budget is not None:
        written = counts["train"]["windows"] + counts["seen"]["windows"]
        budget["quotas"]["written"] = written
        if written != budget["quotas"]["placed"]:  # capacity was measured with the same rng: never expected
            budget["warnings"].append(f"wrote {written} train+seen windows, planned {budget['quotas']['placed']}")
    document = dataset_document(args, index, planned, counts, dict(sorted(stats.items())), coverage, shards,
                                budget, composition, disjoint_checked)
    if fresh_state is not None:
        finish_fresh(fresh_state, document, planned, args)
    (args.out / "dataset.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    total = sum(c["windows"] for c in counts.values())
    log(f"wrote {total} windows: " + ", ".join(f"{s}={counts[s]['windows']}" for s in SPLITS))
    log(f"build pass {time.monotonic() - build_started:.1f}s, {total / max(time.monotonic() - build_started, 1e-9):.1f} "
        f"windows/s, peak worker RSS {max_rss / 1024:.0f} MiB")
    log_composition(document, args.window_bytes, time.monotonic() - started)
    return document


def _level_share_lines(shares: dict[str, Any]) -> list[str]:
    """Requested / achieved level shares (percent of placed windows), overall then per tier."""
    columns = [("all", shares["overall"])] + list(shares["by_tier"].items())
    levels = sorted({lv for _, t in columns for lv in t["levels"]})

    def pct(v):
        return "-" if v is None else f"{100 * v:.1f}"

    widths = [max(len(name), 13) for name, _ in columns]
    lines = ["level share % (requested / achieved)",
             f"  {'level':<6}" + "  ".join(f"{name:>{w}}" for (name, _), w in zip(columns, widths))]
    for lv in levels:
        cells = []
        for (_, t), w in zip(columns, widths):
            row = t["levels"].get(lv, {"requested": None, "achieved": None})
            cells.append(f"{pct(row['requested']) + ' / ' + pct(row['achieved']):>{w}}")
        lines.append(f"  {lv:<6}" + "  ".join(cells))
    return lines


def _sorted_tree(tree: Any) -> Any:
    return {k: _sorted_tree(tree[k]) for k in sorted(tree)} if isinstance(tree, dict) else tree


def log_composition(document: dict[str, Any], window_bytes: int, seconds: float) -> None:
    """A short composition table: windows, eligible MB and coverage per split, tier and project."""
    lines = [f"{'split':<18} {'tier':<12} {'project':<22} {'windows':>9} {'elig MB':>9} {'cover':>6}"]
    for split, tiers in document["composition"].items():
        for tier, projects in tiers.items():
            for project, levels in projects.items():
                windows = sum(c["windows"] for c in levels.values())
                eligible = sum(c["eligible_bytes"] for c in levels.values())
                cover = f"{windows * window_bytes / eligible:6.3f}" if eligible else "     -"
                lines.append(f"{split:<18} {tier:<12} {project:<22} {windows:>9} {eligible / 1e6:>9.2f} {cover}")
    if "quotas" in document:
        q = document["quotas"]
        lines.append(f"target {q['target_windows']}  placed {q['placed']}  written {q['written']}  "
                     f"capacity {q['capacity']['windows']}  shortfall {document['shortfall']['total']}")
        lines.extend(_level_share_lines(document["level_shares"]))
        for w in document["warnings"]:
            lines.append(f"warning: {w}")
    lines.append(f"build time {seconds:.1f}s")
    log("\n".join(lines))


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
        self.table = load_encoding_table(out, self.document)
        self.encodings = self.document["encodings"] if self.table is None else self.document["template_encodings"]
        self.images = self.document["images"]
        self.held_seeds = set(self.document["splits"]["seeds"]["heldout"])
        splits = self.document["splits"]
        self.held_groups = set(splits["groups"]["heldout"]) | set(splits.get("projects", {}).get("heldout_groups", []))
        self.held_projects = set(splits.get("projects", {}).get("heldout", []))
        self.quarantined = {q["group"] for q in splits.get("quarantined", [])}
        self.resolve = functools.lru_cache(maxsize=8)(self._load)

    def encoding(self, encoding_id: int) -> dict[str, Any]:
        """The encoding row of a record: from ``encodings`` or, in a fresh-encodings dataset, from
        ``encodings.npz`` (an identity row resolves to its template; a fresh row is marked ``fresh``)."""
        if self.table is None:
            return self.encodings[encoding_id]
        ids = self.table["encoding_id"]
        i = int(np.searchsorted(ids, encoding_id))
        if i >= len(ids) or int(ids[i]) != encoding_id:
            raise KeyError(f"encoding_id {encoding_id} is not in {ENCODINGS_FILE}")
        template = self.encodings[int(self.table["template_encoding_id"][i])]
        if int(self.table["seed"][i]) < 0:
            return template
        seed, level = int(self.table["seed"][i]), int(self.table["scrambler_level"][i])
        randomize = bool(self.table["randomize"][i])
        return {"fresh": True, "identity": False, "encoding_id": encoding_id, "seed": seed,
                "scrambler_level": level, "randomize": randomize, "level": int(self.table["level"][i]),
                "image_id": int(self.table["image_id"][i]),
                "language_id": self.document["encodings"]["language_id_prefix"] + self.table["language_id"][i].decode(),
                "split": int(self.table["split"][i]), "template": template,
                "dir": f"fresh s{seed}-l{level}{'-r' if randomize else ''} (template {template['dir']})"}

    def _load(self, encoding_id: int, image_id: int) -> LoadedImage:
        # verify_record reads the image bytes, row cover and codec, never the per-bit label arrays.
        enc = self.encoding(encoding_id)
        img = self.images[image_id]
        if not enc.get("fresh"):
            return load_image(self.scrambled, enc, img["stem"], bit_labels=False)
        # A fresh encoding is derived again from its recorded seed, level, randomize and image.
        source = fresh_source(self.scrambled, img, enc["template"]["dir"])
        scrambled, loaded = fresh_scramble(enc["seed"], enc["scrambler_level"], enc["randomize"], img["stem"],
                                           source, bit_labels=False)
        if scrambled.language_id != enc["language_id"]:
            raise ValueError(f"fresh seed {enc['seed']}: derived language_id {scrambled.language_id} != "
                             f"{ENCODINGS_FILE} {enc['language_id']}")
        if enc["scrambler_level"] == 1 and scrambled.mapping.parcel_endian != "big":
            raise ValueError(f"fresh seed {enc['seed']}: scrambler level 1 with little-endian parcels")
        return loaded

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
        try:
            enc = self.encoding(int(record["encoding_id"]))
        except KeyError as exc:
            return [f"{split}/{name}[{i}]: {exc.args[0]}"]
        img = self.images[int(record["image_id"])]
        if enc.get("fresh"):
            if enc["image_id"] != img["image_id"]:
                errors.append(f"{split}/{name}[{i}]: image_id {img['image_id']} but fresh encoding "
                              f"{enc['encoding_id']} is of image {enc['image_id']}")
            if SPLITS[enc["split"]] != split:
                errors.append(f"{split}/{name}[{i}]: {ENCODINGS_FILE} puts encoding {enc['encoding_id']} in "
                              f"{SPLITS[enc['split']]}")
        seed_out = not enc["identity"] and enc["seed"] in self.held_seeds
        group_out = img["group"] in self.held_groups
        want = ("heldout_both" if seed_out and group_out else "heldout_encodings" if seed_out
                else "heldout_programs" if group_out else None)
        if (want or "train") != split and not (want is None and split == "seen"):
            errors.append(f"{split}/{name}[{i}]: seed/group assignment says {want or 'train/seen'}")
        if img["group"] in self.quarantined:
            errors.append(f"{split}/{name}[{i}]: group {img['group']} is quarantined")
        if split in ("train", "seen") and img.get("project") in self.held_projects:
            errors.append(f"{split}/{name}[{i}]: project {img['project']} is held out")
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
        if verifier.table is not None:
            errors.extend(fresh_table_errors(out, document, verifier.table, scrambled)[:VERIFY_ERROR_LIMIT + 1 - len(errors)])
        if document["parameters"].get("sampling") == "budgeted":
            errors.extend(overlap_errors(out, document, VERIFY_ERROR_LIMIT + 1 - len(errors)))
        return errors
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()


def fresh_table_errors(out: Path, document: dict[str, Any], table: dict[str, np.ndarray],
                       scrambled: Path) -> list[str]:
    """Checks of ``encodings.npz`` against the records and the fresh-encoding rules.

    Rows sorted and unique; per row, ``windows`` equals the records using it; every fresh row
    has one window, its own seed (inside its slot's range, not held out, not used by a
    --disjoint-from dataset) and its own language_id (distinct from every other row's, from
    every encoding of the --disjoint-from datasets and of the scrambled input's index).
    """
    errors: list[str] = []
    spec, fresh = document["encodings"], document["fresh_encodings"]
    path = out / spec["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec.get("sha256"):
        errors.append(f"{spec['file']}: sha256 differs from dataset.json")
    ids = table["encoding_id"].astype(np.int64)
    if len(ids) != spec["rows"] or (np.diff(ids) <= 0).any():
        errors.append(f"{spec['file']}: {len(ids)} rows (dataset.json {spec['rows']}), encoding_id not strictly increasing")
        return errors
    used: dict[int, int] = {}
    for split in SPLITS:
        for name in document["shards"].get(split, []):
            try:
                with np.load(out / split / name, allow_pickle=False) as z:
                    values, counts = np.unique(z["encoding_id"], return_counts=True)
            except Exception:  # reported by the record pass
                continue
            for v, c in zip(values.tolist(), counts.tolist()):
                used[v] = used.get(v, 0) + c
    have = dict(zip(ids.tolist(), table["windows"].tolist()))
    for eid in sorted(set(used) | set(have)):
        if used.get(eid, 0) != have.get(eid, 0):
            errors.append(f"encoding_id {eid}: {used.get(eid, 0)} records, {ENCODINGS_FILE} says {have.get(eid, 0)}")
    rows = table["seed"] >= 0
    seeds, lids = table["seed"][rows].astype(np.int64), table["language_id"][rows]
    if (table["windows"][rows] != 1).any():
        errors.append("a fresh encoding has more than one window")
    if len(np.unique(seeds)) != len(seeds):
        errors.append("a fresh seed is used by more than one encoding")
    if (lids == b"").any() or len(np.unique(lids)) != len(lids):
        errors.append("fresh language_ids are missing or not distinct")
    slot = ids[rows] - fresh["encoding_id_base"]
    low = fresh["seed_base"] + slot * fresh["retries_per_slot"]
    bad = np.flatnonzero((slot < 0) | (seeds < low) | (seeds >= low + fresh["retries_per_slot"]))
    for k in bad[:20].tolist():
        errors.append(f"encoding_id {int(ids[rows][k])}: seed {int(seeds[k])} outside its slot's seed range")
    seed_info = document["splits"]["seeds"]
    heldout = set(seed_info["heldout"]) | {int(s) for s in seed_info.get("listed", [])}
    clash = sorted(set(seeds.tolist()) & heldout)
    if clash:
        errors.append(f"fresh seeds {clash[:5]} are held out")
    prefix = spec["language_id_prefix"]
    mine = {prefix + lid.decode("ascii") for lid in lids.tolist()}
    others = []
    index_path = scrambled / "index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        others.append(("the scrambled index", set(), {e["language_id"] for e in index["encodings"] if e.get("language_id")}))
    elif not (scrambled / IDENTITY_DIR).is_dir() and any(scrambled.glob("*.ranges.json")):
        pass  # --corpus: virtual templates have no language_ids
    else:
        errors.append(f"{index_path} not found: cannot check fresh language_ids against it")
    for d in document["parameters"].get("disjoint_from", []) + document["parameters"].get("disjoint_encodings_from", []):
        try:
            other = json.loads((Path(d) / "dataset.json").read_text(encoding="utf-8"))
            sets = dataset_encoding_sets(Path(d), other)
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"--disjoint-from {d}: cannot re-check fresh encodings against it: {exc}")
            continue
        others.append((f"--disjoint-from {d}", sets["all_seeds"], sets["all_language_ids"]))
    for who, their_seeds, their_lids in others:
        shared_seeds = sorted(set(seeds.tolist()) & their_seeds)
        shared_lids = sorted(mine & their_lids)
        if shared_seeds:
            errors.append(f"fresh seeds {shared_seeds[:5]} are used by {who}")
        if shared_lids:
            errors.append(f"fresh language_ids {shared_lids[:3]} are listed by {who}")
    return errors


def _overlap_keys(document: dict[str, Any], table: dict[str, np.ndarray] | None, enc: np.ndarray):
    """Overlap key per record and a namer: (encoding_id) normally; with fresh encodings an ordinary
    window counts under its template (its positions come from the template task) and a
    randomized one under its own encoding."""
    if table is None:
        return enc, lambda k: document["encodings"][k]["dir"]
    templates = document["template_encodings"]
    rows = np.clip(np.searchsorted(table["encoding_id"], enc), 0, len(table["encoding_id"]) - 1)
    own = table["randomize"][rows] & (table["seed"][rows] >= 0)
    key = np.where(own, len(templates) + enc, table["template_encoding_id"][rows].astype(np.int64))
    return key, lambda k: (templates[k]["dir"] if k < len(templates) else f"fresh encoding_id {k - len(templates)}")


def overlap_errors(out: Path, document: dict[str, Any], limit: int) -> list[str]:
    """Budgeted datasets: no byte of an (encoding, image) may be in two windows (any splits).

    Every chunk of every listed shard becomes an interval keyed by (encoding_id, image_id)
    (with fresh encodings, see ``_overlap_keys``); sorted by start within a key, an overlap
    shows as a start below the previous end.
    """
    table = load_encoding_table(out, document)
    namer = None
    keys, starts, ends, where = [], [], [], []
    for split in SPLITS:
        for name in document["shards"].get(split, []):
            try:
                with np.load(out / split / name, allow_pickle=False) as z:
                    offset, chunk_id = z["offset"], z["chunk_id"].astype(np.int64)
                    enc, img = z["encoding_id"].astype(np.int64), z["image_id"].astype(np.int64)
            except Exception:  # unreadable shards are reported by the record pass
                continue
            enc, namer = _overlap_keys(document, table, enc)
            k = offset.shape[1]
            sizes = np.stack([(chunk_id == c).sum(axis=1) * 2 for c in range(k)], axis=1)
            valid = offset >= 0
            rec = np.broadcast_to(np.arange(len(offset))[:, None], offset.shape)
            keys.append(((enc << 32) | img)[:, None].repeat(k, axis=1)[valid])
            starts.append(offset[valid])
            ends.append(offset[valid] + sizes[valid])
            where.extend(f"{split}/{name}[{i}]" for i in rec[valid].tolist())
    if not keys:
        return []
    keys, starts, ends = np.concatenate(keys), np.concatenate(starts), np.concatenate(ends)
    order = np.lexsort((starts, keys))
    keys, starts, ends = keys[order], starts[order], ends[order]
    bad = np.flatnonzero((keys[1:] == keys[:-1]) & (starts[1:] < ends[:-1]))
    errors = []
    for i in bad[:max(limit, 0)].tolist():
        enc_id, img_id = int(keys[i]) >> 32, int(keys[i]) & 0xFFFFFFFF
        errors.append(f"{where[order[i]]} and {where[order[i + 1]]}: windows of encoding "
                      f"{namer(enc_id)} image {document['images'][img_id]['stem']} "
                      f"overlap ([{starts[i]}, {ends[i]}) and [{starts[i + 1]}, {ends[i + 1]}))")
    return errors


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
    except FreshEncodingError as exc:
        log(f"error: fresh encodings: {exc}")
        return 3
    if args.verify or args.verify_only:
        started = time.monotonic()
        errors = verify(args.out, args.root, args.jobs)
        seconds = time.monotonic() - started
        try:  # fresh-encodings datasets only (verify derives every encoding again: its cost matters)
            document = json.loads((args.out / "dataset.json").read_text())
            if isinstance(document.get("encodings"), dict):
                total = sum(c["windows"] for c in document["counts"].values())
                log(f"verify: {total} records in {seconds:.1f}s ({total / max(seconds, 1e-9):.1f} records/s)")
        except (OSError, ValueError, KeyError):
            pass
        if errors:
            for msg in errors:
                log(f"verify: {msg}")
            log(f"verify: FAILED ({len(errors)} errors)")
            return 1
        log("verify: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
