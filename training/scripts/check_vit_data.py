#!/usr/bin/env python3
"""Check every window of one training split against the ViT data contract.

Loads the split with ``harness.vit.data.load_split``, builds model batches over one full pass in
index order and runs ``check_batch`` on each (bits re-pack to the bytes, tiling under the cut
rule, not-code labels, one field type per field). Prints windows checked, violations (the first
few), the share of windows with at least one cut row, and windows per level.

The dataset directory is ``--data`` or ``$AD_TRAIN_DATA``.

Exit status: 0 when clean, 1 on violations, 2 on bad arguments or inputs.
"""
from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from harness.vit.data import DATA_ENV, LEVELS, SPLITS, check_batch, load_split, make_batch, resolve_data_dir


class UsageError(Exception):
    """Invalid arguments or inputs (exit code 2)."""


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="check_vit_data.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, metavar="DIR", help=f"dataset directory (default ${DATA_ENV})")
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--shards", type=int, nargs="+", metavar="N", help="check only these shard numbers")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--show", type=int, default=10, metavar="N", help="violations to print")
    args = p.parse_args(argv)
    if args.batch_size < 1:
        raise UsageError("--batch-size must be positive")
    try:
        args.data = resolve_data_dir(args.data)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    return args


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        t0 = time.perf_counter()
        try:
            windows = load_split(args.data, args.split, args.shards)
        except ValueError as exc:
            raise UsageError(str(exc)) from None
    except UsageError as exc:
        log(f"error: {exc}")
        return 2
    load_s = time.perf_counter() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"split {args.split}: {len(windows)} windows loaded in {load_s:.1f} s, peak RSS {peak_mb:.0f} MB")

    t0 = time.perf_counter()
    violations: list[str] = []
    bad_windows: set[str] = set()
    cut_windows = head_windows = cut_rows = code_rows = 0
    for lo in range(0, len(windows), args.batch_size):
        ix = np.arange(lo, min(lo + args.batch_size, len(windows)))
        batch = make_batch(windows, ix)
        raw = windows.records(ix)
        found = check_batch(batch, raw["bytes"], raw["head_rows"], ids=ix.tolist())
        violations += found
        bad_windows.update(msg.split(":", 1)[0] for msg in found)
        cut = batch["cut"].numpy()
        cut_windows += int(cut.any(axis=1).sum())
        head_windows += int((raw["head_rows"] > 0).any(axis=1).sum())
        cut_rows += int(cut.sum())
        code_rows += int((batch["field_type"].numpy() != 4).reshape(len(ix), -1, 16).any(axis=2).sum())
    check_s = time.perf_counter() - t0

    n = max(len(windows), 1)
    print(f"windows checked: {len(windows)} in {check_s:.1f} s")
    print(f"violations: {len(violations)} in {len(bad_windows)} windows")
    for msg in violations[:args.show]:
        print(f"  {msg}")
    print(f"windows with a cut row: {cut_windows} ({cut_windows / n:.1%}); "
          f"with head rows: {head_windows} ({head_windows / n:.1%}); "
          f"cut share of code rows: {cut_rows / max(code_rows, 1):.2%}")
    counts = windows.level_counts()
    print("windows per level: " + ", ".join(f"L{k} {counts[k]}" for k in range(LEVELS)))
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
