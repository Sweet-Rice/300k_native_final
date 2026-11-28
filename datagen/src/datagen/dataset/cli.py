"""Command line of the dataset builder (scripts/build_dataset.py): arguments and main().

Exit status: 0 success, 2 bad arguments or inputs, 3 fresh-encoding rule violated,
4 ``--verify`` errors. 5 measured memory over --memory-limit-gb. 1 is Python's own status for an uncaught exception."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from .build import build
from .common import (
    EXIT_FRESH, EXIT_MEMORY, EXIT_OK, EXIT_USAGE, EXIT_VERIFY, FRESH_RETRIES, FRESH_SEED_BASE,
    FreshEncodingError, MemoryLimitExceeded, UsageError, log,
)
from .plan import design_level
from .segment import maybe_segment
from .verify import verify

DESCRIPTION = "Turn a flat corpus of firmware images into labeled training windows for the ViT encoder."


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="build_dataset.py", description=DESCRIPTION)
    p.add_argument("--corpus", type=Path, required=True, metavar="DIR",
                   help="flat corpus directory of <stem>.bin + <stem>.ranges.json")
    p.add_argument("--out", type=Path, required=True, metavar="DIR", help="output directory (must be empty)")
    p.add_argument("--disjoint-encodings-from", action="append", default=[], type=Path, metavar="DIR",
                   help="fresh seeds and language_ids must not be any encoding this dataset lists (repeatable)")
    p.add_argument("--heldout-superset-of", action="append", default=[], type=Path, metavar="DIR",
                   help="fail unless this run holds out every program group and project that this "
                        "dataset's holdout_sets name (repeatable)")
    p.add_argument("--plan-only", action="store_true",
                   help="stop after planning and the capacity pre-pass; log the budget")
    p.add_argument("--passes", type=int, default=4, metavar="N",
                   help="independent placements per (image, scrambler lane)")
    p.add_argument("--no-skip-nolibc-twins", dest="skip_nolibc_twins", action="store_false",
                   help="keep nolibc images whose hosted twin exists in plain lanes and the identity lane")
    p.add_argument("--window-bytes", type=int, default=1024)
    p.add_argument("--align", type=int, default=8, help="window/chunk alignment and chunk size quantum")
    p.add_argument("--max-chunks", type=int, default=1, metavar="K",
                   help="random windows pack 1..K chunks of one image")
    p.add_argument("--min-code-rows", type=float, default=0.5, metavar="FRAC",
                   help="minimum share of window rows that are code")
    p.add_argument("--exclude-origin", action="append", default=[], metavar="ORIGIN",
                   help="skip windows whose code rows are mostly from regions of this origin (repeatable)")
    p.add_argument("--heldout-seeds", default="0", metavar="FRAC|FILE",
                   help="seeds no fresh encoding may use (FILE); recorded in dataset.json")
    p.add_argument("--heldout-projects", default="0", metavar="FRAC|FILE",
                   help="hold out every group of these projects; FRAC draws over purposeful-tier "
                        "projects only; FILE names projects, each must exist and be purposeful")
    p.add_argument("--heldout-programs", default="0", metavar="FRAC|FILE",
                   help="hold out program groups (linked groups together); FRAC counts linked components")
    p.add_argument("--heldout-programs-tiers", metavar="TIER,...",
                   help="restrict the --heldout-programs FRAC draw to linked components all of whose "
                        "groups are in these tiers ('untiered' = no tier)")
    p.add_argument("--exclude-groups", type=Path, metavar="FILE",
                   help="drop these program groups (one per line, '#' comments): no windows, not part of "
                        "holdout_sets; the list must be closed under linkage (split_programs.py)")
    p.add_argument("--seen-frac", type=float, default=0.05, metavar="FRAC",
                   help="share of windows routed to the 'seen' split")
    p.add_argument("--split-seed", type=int, default=0,
                   help="seeds, projects and groups draw from default_rng([split_seed, 0|1|2])")
    p.add_argument("--shard-size", type=int, default=4096)
    p.add_argument("--rng-seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                   help="worker processes (at most the hardware threads; the output does not depend on it)")
    p.add_argument("--verify", action="store_true", help="verify every shard after writing")
    p.add_argument("--verify-only", action="store_true", help="only verify an existing --out")
    p.add_argument("--target-windows", type=int, metavar="N", help="train+seen windows to write")
    p.add_argument("--tier-weights", metavar="TIER=W,...",
                   help="share of the target per corpus tier (default: proportional to eligible code bytes)")
    p.add_argument("--project-cap", type=float, default=1.0, metavar="F",
                   help="largest share of its tier's quota one project may take")
    p.add_argument("--level-weights", metavar="L0=W,...",
                   help="soft share of a project's quota per ladder level (default: per its tasks)")
    p.add_argument("--profile-weights", metavar="NAME=W,...",
                   help="multiplier on a build profile's byte share (default 1; 0 excludes it)")
    p.add_argument("--emit", choices=("train,seen",), default="train,seen", help=argparse.SUPPRESS)
    p.add_argument("--stage", metavar="NAME", help="label stored in dataset.json")
    p.add_argument("--share-identity", action="store_true",
                   help="recorded in dataset.json: the identity lane may be shared with other datasets")
    p.add_argument("--fresh-seed-base", "--seed-base", dest="fresh_seed_base", type=int, default=FRESH_SEED_BASE,
                   metavar="N", help="first fresh seed; window slot s tries seeds N + s * R .. N + s * R + R - 1")
    p.add_argument("--memory-limit-gb", type=float, default=20.0, metavar="GB",
                   help="memory limit: builds estimated above it run as sequential segments OUT/<name>-segNN, "
                        "and a build whose measured memory goes over it stops (exit 5) and is split again "
                        "(0 = no limit; see datagen.dataset.segment and datagen.dataset.memory)")
    p.add_argument("--no-segment", action="store_true", help=argparse.SUPPRESS)  # set for segment children
    p.add_argument("--seed-retries", dest="fresh_seed_retries", type=int, default=FRESH_RETRIES, metavar="R",
                   help="seeds per window slot (recorded in dataset.json)")
    args = p.parse_args(argv)
    if args.passes < 1:
        raise UsageError("--passes must be >= 1")
    if not args.verify_only and (args.target_windows is None or args.target_windows < 0):
        raise UsageError("--target-windows N (>= 0) is required")
    if args.fresh_seed_base < 0 or args.fresh_seed_retries < 1:
        raise UsageError("--fresh-seed-base must be >= 0 and --seed-retries >= 1")
    if not 0 < args.project_cap <= 1:
        raise UsageError("--project-cap must be in (0, 1]")
    args.tier_weight_map = _weights(args.tier_weights, "--tier-weights")
    args.level_weight_map = _weights(args.level_weights, "--level-weights")
    if args.level_weight_map is not None:
        try:
            args.level_weight_map = {f"L{design_level(k)}": v for k, v in args.level_weight_map.items()}
        except UsageError:
            raise UsageError("--level-weights: levels are L0..L4") from None
    args.profile_weight_map = _weights(args.profile_weights, "--profile-weights", allow_all_zero=True)
    if args.align <= 0 or args.align % 2:
        raise UsageError("--align must be a positive multiple of 2")
    if args.window_bytes <= 0 or args.window_bytes % args.align:
        raise UsageError("--window-bytes must be a positive multiple of --align")
    if not 1 <= args.max_chunks <= min(255, args.window_bytes // args.align):
        raise UsageError("--max-chunks must be in 1..min(255, window_bytes/align)")
    if not 0 <= args.min_code_rows <= 1 or not 0 <= args.seen_frac <= 1:
        raise UsageError("--min-code-rows and --seen-frac must be in [0, 1]")
    args.jobs = min(args.jobs, os.cpu_count() or 1)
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


def main(argv: Sequence[str] | None = None) -> int:
    try:
        argv = list(sys.argv[1:] if argv is None else argv)
        args = parse_args(argv)
        segmented = maybe_segment(args, argv)
        if segmented is not None:
            return segmented
        if not args.verify_only:
            build(args)
        elif not (args.out / "dataset.json").is_file():
            raise UsageError(f"{args.out}/dataset.json not found")
    except UsageError as exc:
        log(f"error: {exc}")
        return EXIT_USAGE
    except FreshEncodingError as exc:
        log(f"error: fresh encodings: {exc}")
        return EXIT_FRESH
    except MemoryLimitExceeded as exc:
        log(f"error: memory: {exc}; the output in {args.out} is incomplete")
        return EXIT_MEMORY
    if args.verify or args.verify_only:
        started = time.monotonic()
        errors = verify(args.out, args.corpus, args.jobs)
        seconds = time.monotonic() - started
        try:
            document = json.loads((args.out / "dataset.json").read_text())
            total = sum(c["windows"] for c in document["counts"].values())
            log(f"verify: {total} records in {seconds:.1f}s ({total / max(seconds, 1e-9):.1f} records/s)")
        except (OSError, ValueError, KeyError):
            pass
        if errors:
            for msg in errors:
                log(f"verify: {msg}")
            log(f"verify: FAILED ({len(errors)} errors)")
            return EXIT_VERIFY
        log("verify: ok")
    return EXIT_OK
