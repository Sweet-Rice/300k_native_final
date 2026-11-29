"""Keep a build under --memory-limit-gb: plan segments up front, split again at run time.

The parent's peak grows with --target-windows (per-window fresh rows) and with the encodings
of every --disjoint-encodings-from dataset; each worker adds its own working set.
``estimate_bytes`` predicts the peak; above the limit the build runs as K segments, one after
another, each a complete dataset in ``OUT/<name>-segNN`` built by a child process:

- segment k gets about target/K windows and --rng-seed + k;
- its seeds start after the slots of the segments before it (--seed-base + R x windows before);
- it lists every earlier segment in --disjoint-encodings-from (language_ids unique overall).

Every build (one piece or a segment) runs as a child with the limit and stops with exit 5 when
its measured memory goes over (memory.py). The driver then rebuilds that piece with 2/3 of the
workers (down to MIN_JOBS: workers' memory does not shrink with fewer windows), and after that
splits it in two (same seed range and place), up to MAX_SEGMENTS. ``OUT/segments.json`` lists the
segments (the trainer reads them all); running the command again keeps finished segments and
resumes with the saved sizes.

Constants measured 2026-11-27: ext100k (6.6M windows, 2.4M disjoint encodings) peaked at 6.3 GB
in the parent; stage-b-cosine200k reached 11 GB in the parent at 6.57M windows with 11.8M
disjoint encodings and 16 workers, and was OOM-killed on a 30 GB machine.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .common import EXIT_MEMORY, UsageError, log

GIB = 1 << 30
BASE_BYTES = int(4.5 * GIB)        # parent: corpus index, plan, interpreter
PER_WINDOW_BYTES = 600             # parent: fresh row, seed and language_id per window
PER_DISJOINT_BYTES = 24            # parent: per disjoint seed or language_id (int64 arrays)
PER_WORKER_BYTES = int(1.4 * GIB)  # each worker's private memory
MAX_SEGMENTS = 64
MIN_JOBS = 4  # below this a piece over the limit is split instead of losing workers
_OWN = ("--out", "--target-windows", "--seed-base", "--rng-seed", "--no-segment", "--jobs")  # set per child


def disjoint_encodings(dirs: Sequence[Path]) -> int:
    """Seeds plus language_ids the parent will load from --disjoint-encodings-from datasets."""
    total = 0
    for d in map(Path, dirs):
        if not (d / "dataset.json").is_file():
            raise UsageError(f"--disjoint-encodings-from {d}: {d / 'dataset.json'} not found")
        if (d / "encodings.npz").is_file():
            with np.load(d / "encodings.npz") as table:
                total += 2 * int(table["seed"].shape[0])
        else:
            total += 2 * len(json.loads((d / "dataset.json").read_text(encoding="utf-8")).get("encodings", []))
    return total


def estimate_bytes(windows: int, disjoint: int, jobs: int) -> int:
    return BASE_BYTES + PER_WINDOW_BYTES * windows + PER_DISJOINT_BYTES * disjoint + PER_WORKER_BYTES * jobs


def segment_sizes(total: int, k: int) -> list[int]:
    base, extra = divmod(total, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


def plan_segments(args: argparse.Namespace) -> tuple[int, int]:
    """(segments, estimated peak bytes of the largest); segment i also loads segments 0..i-1."""
    disjoint = disjoint_encodings(args.disjoint_encodings_from)
    for k in range(1, MAX_SEGMENTS + 1):
        sizes = segment_sizes(args.target_windows, k)
        peak = max(estimate_bytes(n, disjoint + 2 * sum(sizes[:i]), args.jobs) for i, n in enumerate(sizes))
        if peak <= int(args.memory_limit_gb * GIB):
            return k, peak
    raise UsageError(f"--memory-limit-gb {args.memory_limit_gb}: even {MAX_SEGMENTS} segments are estimated "
                     f"above the limit; lower --jobs ({args.jobs} workers ~ "
                     f"{PER_WORKER_BYTES * args.jobs / GIB:.1f} GB) or raise the limit")


def _strip_own(argv: Sequence[str]) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a.split("=", 1)[0] in _OWN:
            skip = "=" not in a
        else:
            out.append(a)
    return out


def _clear(path: Path, single: bool) -> None:
    """Remove a piece's partial output (one-piece build: everything in --out)."""
    for p in (list(path.iterdir()) if single else [path]) if path.is_dir() else []:
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def _write_listing(out: Path, names: list[str], sizes: list[int], args, peak: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    unexpected = [p.name for p in out.iterdir() if p.name not in set(names) | {"segments.json"}]
    if unexpected:
        raise UsageError(f"--out {out} holds files that are not this build's segments: {unexpected[:5]}")
    (out / "segments.json").write_text(json.dumps({
        "segments": names, "windows": sizes, "target_windows": args.target_windows,
        "memory_limit_gb": args.memory_limit_gb, "estimated_peak_gb": round(peak / GIB, 2),
        "note": "each segment is a complete dataset; --data of the trainer accepts this folder"},
        indent=2) + "\n", encoding="utf-8")


def _saved_sizes(args, sizes: list[int]) -> list[int]:
    """Resume with the sizes of an earlier run of the same target (after its splits)."""
    listing = args.out / "segments.json"
    if listing.is_file():
        old = json.loads(listing.read_text(encoding="utf-8"))
        if old.get("target_windows") == args.target_windows:
            return list(old["windows"])
    return sizes


def _run_child(args, forwarded, seg_dir: Path, size: int, before: int, i: int, jobs: int, prev: list[Path]) -> int:
    child = forwarded + ["--out", str(seg_dir), "--target-windows", str(size),
                         "--seed-base", str(args.fresh_seed_base + args.fresh_seed_retries * before),
                         "--rng-seed", str(args.rng_seed + i), "--no-segment", "--jobs", str(jobs)]
    for p in prev:
        child += ["--disjoint-encodings-from", str(p)]
    return subprocess.call([sys.executable, sys.argv[0], *child])


def run_segments(args: argparse.Namespace, argv: Sequence[str], k: int, peak: int) -> int:
    """Build the pieces one after another; a piece that exits 5 is rebuilt with fewer workers,
    then split in two. Returns 0 or the first other failing exit status."""
    out, name = args.out, args.out.resolve().name
    sizes = _saved_sizes(args, segment_sizes(args.target_windows, k))
    single, jobs, forwarded = len(sizes) == 1, args.jobs, _strip_own(argv)
    log(f"memory: estimated peak {peak / GIB:.1f} GB <= --memory-limit-gb {args.memory_limit_gb}: one build "
        "(checked while it runs)" if single else
        f"memory: estimated peak as one build > --memory-limit-gb {args.memory_limit_gb}; {len(sizes)} segments "
        f"of {sizes[0]} windows (largest estimated {peak / GIB:.1f} GB) into {out}/{name}-segNN")
    i, before = 0, 0
    while i < len(sizes):
        names = [f"{name}-seg{j:02d}" for j in range(len(sizes))]
        seg_dir = out if single else out / names[i]
        label = "build" if single else f"segment {i + 1}/{len(sizes)} {names[i]}"
        if not single:
            _write_listing(out, names, sizes, args, peak)
        if not single and (seg_dir / "dataset.json").is_file():
            log(f"{label}: already built, kept")
            before, i = before + sizes[i], i + 1
            continue
        if not single and seg_dir.exists():
            log(f"{label}: removing a partly written segment")
            _clear(seg_dir, False)
        log(f"{label}: {sizes[i]} windows")
        prev = [] if single else [out / p for p in names[:i]]
        rc = _run_child(args, forwarded, seg_dir, sizes[i], before, i, jobs, prev)
        if rc == EXIT_MEMORY and jobs > MIN_JOBS:
            jobs = max(MIN_JOBS, jobs * 2 // 3)
            log(f"{label}: went over the memory limit at run time; rebuilding it with --jobs {jobs}")
            _clear(seg_dir, single)
            continue
        if rc == EXIT_MEMORY:
            if len(sizes) >= MAX_SEGMENTS or sizes[i] < 2:
                log(f"{label}: over the memory limit and cannot split further; lower --jobs or raise the limit")
                return rc
            log(f"{label}: went over the memory limit at run time; splitting it in two and rebuilding")
            _clear(seg_dir, single)
            single = False  # a one-piece build becomes segments
            sizes[i:i + 1] = [sizes[i] - sizes[i] // 2, sizes[i] // 2]
            continue
        if rc != 0:
            log(f"{label}: exit {rc}; run the same command again to resume here")
            return rc
        if args.plan_only:
            log("plan-only: planned the first piece only")
            return 0
        before, i = before + sizes[i], i + 1
    log("built one dataset" if single else f"built {len(sizes)} segments in {out}")
    return 0


def maybe_segment(args: argparse.Namespace, argv: Sequence[str]) -> int | None:
    """Run the build under the memory limit in child processes; None means build here (no limit,
    a segment child, or --plan-only of a one-piece build)."""
    if args.memory_limit_gb <= 0 or args.no_segment:
        return None
    k, peak = plan_segments(args)
    if k == 1 and args.plan_only:
        log(f"memory: estimated peak {peak / GIB:.1f} GB <= --memory-limit-gb {args.memory_limit_gb}: one build")
        return None
    return run_segments(args, argv, k, peak)
