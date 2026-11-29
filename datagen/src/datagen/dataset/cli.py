"""Command line of the dataset builder (scripts/build_dataset.py).

Exit status: 0 ok, 2 bad arguments or inputs, 3 fresh-encoding rule violated,
5 measured memory over --memory-limit-gb (1 is an uncaught exception)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from .common import (EXIT_FRESH, EXIT_MEMORY, EXIT_OK, EXIT_USAGE, FRESH_RETRIES, FreshEncodingError,
                     MemoryLimitExceeded, UsageError, log)

LEVELS = {f"L{i}" for i in range(5)}


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="build_dataset.py")
    add = p.add_argument
    add("--corpus", type=Path, required=True, help="flat corpus: <stem>.bin + <stem>.ranges.json")
    add("--out", type=Path, required=True, help="output directory (must be empty)")
    add("--passes", type=int, default=4, help="placements per (image, scrambler lane)")
    add("--heldout-seeds", required=True, help="FILE of seeds no fresh encoding may use")
    add("--heldout-projects", required=True, help="FILE of purposeful projects to hold out")
    add("--heldout-programs", default="0", help="FRAC of linked components, or FILE of groups")
    add("--heldout-programs-tiers", help="TIER,... the FRAC draw is limited to")
    add("--split-seed", type=int, default=0)
    add("--exclude-origin", action="append", default=[], help="skip windows mostly in this origin")
    add("--max-chunks", type=int, default=1, help="a window packs 1..K chunks of one image")
    add("--rng-seed", type=int, default=0)
    add("--share-identity", action="store_true", help="recorded in dataset.json")
    add("--project-cap", type=float, default=1.0, help="largest share of its tier one project may take")
    add("--target-windows", type=int, required=True, help="train+seen windows to write")
    add("--seen-frac", type=float, default=0.05, help="share of windows routed to 'seen'")
    add("--jobs", type=int, default=os.cpu_count() or 1)
    add("--memory-limit-gb", type=float, default=20.0, help="see segment.py; 0 = no limit")
    add("--emit", choices=("train,seen",), default="train,seen")
    add("--stage", help="label stored in dataset.json")
    add("--tier-weights", required=True, help="TIER=W,...")
    add("--level-weights", required=True, help="L0=W,... (soft)")
    add("--seed-base", dest="fresh_seed_base", type=int, required=True, help="first fresh seed")
    add("--seed-retries", dest="fresh_seed_retries", type=int, default=FRESH_RETRIES, help="seeds per slot")
    add("--disjoint-encodings-from", action="append", default=[], type=Path,
        help="fresh seeds and language_ids must be new to this dataset (repeatable)")
    add("--heldout-superset-of", action="append", default=[], type=Path,
        help="fail unless every group and project this dataset holds out is held out here")
    add("--plan-only", action="store_true", help="stop after planning; log the budget")
    add("--no-segment", action="store_true", help=argparse.SUPPRESS)  # set for segment children
    args = p.parse_args(argv)
    _check(args)
    return args


def _check(args: argparse.Namespace) -> None:
    if args.passes < 1 or args.target_windows < 0 or args.split_seed < 0:
        raise UsageError("--passes must be >= 1, --target-windows and --split-seed >= 0")
    if args.fresh_seed_base < 0 or args.fresh_seed_retries < 1:
        raise UsageError("--seed-base must be >= 0 and --seed-retries >= 1")
    if not 0 < args.project_cap <= 1 or not 0 <= args.seen_frac <= 1:
        raise UsageError("--project-cap must be in (0, 1] and --seen-frac in [0, 1]")
    if not 1 <= args.max_chunks <= 128:
        raise UsageError("--max-chunks must be in 1..128")
    args.tier_weight_map = _weights(args.tier_weights, "--tier-weights")
    args.level_weight_map = _weights(args.level_weights, "--level-weights")
    if not set(args.level_weight_map) <= LEVELS:
        raise UsageError("--level-weights: levels are L0..L4")
    args.jobs = max(1, min(args.jobs, os.cpu_count() or 1))
    tiers = args.heldout_programs_tiers
    args.heldout_programs_tier_list = None if tiers is None else sorted({t.strip() for t in tiers.split(",")} - {""})
    if args.heldout_programs_tier_list == []:
        raise UsageError("--heldout-programs-tiers: name at least one tier")


def _weights(spec: str, flag: str) -> dict[str, float]:
    """``name=w,...`` -> {name: w}, each w >= 0, not all 0."""
    out: dict[str, float] = {}
    for part in spec.split(","):
        name, _, value = (s.strip() for s in part.partition("="))
        try:
            out[name] = float(value) if name and name not in out else -1.0
        except ValueError:
            out[name] = -1.0
        if not 0 <= out[name] < float("inf"):
            raise UsageError(f"{flag}: bad entry {part!r} (want NAME=W, W >= 0, each name once)")
    if not any(out.values()):
        raise UsageError(f"{flag}: every weight is 0")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    from .build import build
    from .segment import maybe_segment
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parse_args(argv)
        segmented = maybe_segment(args, argv)
        if segmented is not None:
            return segmented
        build(args)
        return EXIT_OK
    except UsageError as exc:
        log(f"error: {exc}")
        return EXIT_USAGE
    except FreshEncodingError as exc:
        log(f"error: fresh encodings: {exc}")
        return EXIT_FRESH
    except MemoryLimitExceeded as exc:
        log(f"error: memory: {exc}; the output in {args.out} is incomplete")
        return EXIT_MEMORY
