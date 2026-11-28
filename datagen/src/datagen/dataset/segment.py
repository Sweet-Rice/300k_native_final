"""Keep a build under ``--memory-limit-gb``: plan segments up front, split again at run time.

The parent process keeps per-window bookkeeping for the whole build (fresh-encoding rows, seeds,
language_ids) plus the seeds and language_ids of every ``--disjoint-encodings-from`` dataset, and
each worker holds its own working set. Its peak therefore grows with ``--target-windows``. Before
building, ``estimate_bytes`` predicts that peak; when it is above the limit, the build runs as K
segments, one after another, each a complete dataset in ``OUT/<name>-segNN`` (its own
dataset.json, encodings.npz, train/ and seen/), written by a child process so its memory is
returned when it ends:

- segment k gets about target/K windows and ``--rng-seed`` + k;
- its seeds start after the slots of segments 0..k-1 (``--seed-base`` + R x windows before it),
  so segments never share a seed;
- it lists every earlier segment in ``--disjoint-encodings-from``, so the language_id check
  covers the whole build.

Runtime check: every build (segment or not) runs as a child process with the limit; its build
loop measures its memory (datagen.dataset.memory) and stops with exit status 5 when it goes
over. The driver then removes that segment's partial output, splits it into two halves (same
seed range, same place in the order) and builds those instead, up to ``MAX_SEGMENTS``. A build
planned as one piece that goes over becomes ``OUT/<name>-seg00``, ``-seg01``.

``OUT/segments.json`` lists the segments; the trainer's ``--data OUT`` reads all of them. A
segment whose dataset.json exists is kept when the command is run again, so a stopped build
resumes at the first unfinished segment (a partly written segment is removed and rebuilt).

The constants were measured on this machine's builds (2026-11-27): ext100k (6.6M windows, 2.4M
disjoint encodings) peaked at 6.3 GB in the parent; stage-b-cosine200k reached 11 GB in the
parent at 6.57M windows with 11.8M disjoint encodings, with 16 workers, and was OOM-killed on a
30 GB machine. The disjoint seeds and language_ids are now int64 arrays, not Python sets.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .common import UsageError, log

GIB = 1 << 30
BASE_BYTES = int(4.5 * GIB)       # parent: corpus index, plan (4M tasks at 40 passes), interpreter; measured 4.7 GB
PER_WINDOW_BYTES = 600            # parent: fresh-state row, seed and language_id per window
PER_DISJOINT_BYTES = 24           # parent: per seed and per language_id of a --disjoint-encodings-from dataset
#                                   (int64 arrays, see fresh.SortedInts; was ~250 as Python sets)
PER_WORKER_BYTES = int(1.4 * GIB)  # each worker's private memory (measured ~1.3 GB average over a long build)
MAX_SEGMENTS = 64

# Options the parent sets itself for each segment (removed from the forwarded command line).
_OWN = ("--out", "--target-windows", "--fresh-seed-base", "--seed-base", "--rng-seed", "--no-segment", "--jobs")
MIN_JOBS = 4   # below this, a piece over the limit is split instead of losing more workers


def disjoint_encodings(dirs: Sequence[Path]) -> int:
    """Seeds plus language_ids the parent will load from ``--disjoint-encodings-from`` datasets."""
    total = 0
    for d in dirs:
        doc_path = Path(d) / "dataset.json"
        if not doc_path.is_file():
            raise UsageError(f"--disjoint-encodings-from {d}: {doc_path} not found")
        npz = Path(d) / "encodings.npz"
        if npz.is_file():
            with np.load(npz) as table:
                total += 2 * int(table["seed"].shape[0])
        else:
            total += 2 * len(json.loads(doc_path.read_text(encoding="utf-8")).get("encodings", []))
    return total


def estimate_bytes(windows: int, disjoint: int, jobs: int) -> int:
    return BASE_BYTES + PER_WINDOW_BYTES * windows + PER_DISJOINT_BYTES * disjoint + PER_WORKER_BYTES * jobs


def segment_sizes(total: int, k: int) -> list[int]:
    base, extra = divmod(total, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


def plan_segments(args: argparse.Namespace) -> tuple[int, int]:
    """(number of segments, estimated peak bytes of the largest one) for ``args``."""
    limit = int(args.memory_limit_gb * GIB)
    disjoint = disjoint_encodings(args.disjoint_encodings_from)
    for k in range(1, MAX_SEGMENTS + 1):
        sizes = segment_sizes(args.target_windows, k)
        # segment i also loads the encodings of segments 0..i-1 (a seed and a language_id each)
        peaks = [estimate_bytes(n, disjoint + 2 * sum(sizes[:i]), args.jobs) for i, n in enumerate(sizes)]
        if max(peaks) <= limit:
            return k, max(peaks)
    raise UsageError(f"--memory-limit-gb {args.memory_limit_gb}: even {MAX_SEGMENTS} segments are estimated "
                     f"above the limit; lower --jobs ({args.jobs} workers ~ "
                     f"{PER_WORKER_BYTES * args.jobs / GIB:.1f} GB) or raise the limit")


def _strip_own(argv: Sequence[str]) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        name = a.split("=", 1)[0]
        if name in _OWN:
            skip = "=" not in a
            continue
        out.append(a)
    return out


def _write_listing(out: Path, names: list[str], sizes: list[int], args: argparse.Namespace, peak: int) -> None:
    (out / "segments.json").write_text(json.dumps({
        "segments": names, "windows": sizes, "target_windows": args.target_windows,
        "memory_limit_gb": args.memory_limit_gb, "estimated_peak_gb": round(peak / GIB, 2),
        "note": "each segment is a complete dataset; --data of the trainer accepts this folder"},
        indent=2) + "\n", encoding="utf-8")


def _clear(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)


def run_segments(args: argparse.Namespace, argv: Sequence[str], k: int, peak: int) -> int:
    """Build ``k`` planned pieces one after another in child processes; a piece that measures over
    the limit (exit 5) is split in two and rebuilt. Returns 0 or the first other failing exit."""
    from .common import EXIT_MEMORY
    out = args.out
    name = out.resolve().name
    sizes = segment_sizes(args.target_windows, k)
    listing = out / "segments.json"
    if listing.is_file():   # resume with the sizes of the earlier run (after its splits), not a new plan
        old = json.loads(listing.read_text(encoding="utf-8"))
        if old.get("target_windows") == args.target_windows:
            sizes, k = list(old["windows"]), len(old["windows"])
    single = k == 1
    jobs = args.jobs
    forwarded = _strip_own(argv)
    if single:
        log(f"memory: estimated peak {peak / GIB:.1f} GB <= --memory-limit-gb {args.memory_limit_gb}: one build "
            f"(checked while it runs)")
    else:
        log(f"memory: estimated peak as one build > --memory-limit-gb {args.memory_limit_gb}; {k} segments of "
            f"{sizes[0]} windows (largest estimated {peak / GIB:.1f} GB) into {out}/{name}-segNN")
    i, before = 0, 0
    while i < len(sizes):
        names = [f"{name}-seg{j:02d}" for j in range(len(sizes))]
        seg_dir = out if single else out / names[i]
        if not single:
            out.mkdir(parents=True, exist_ok=True)
            unexpected = [p.name for p in out.iterdir() if p.name not in set(names) | {"segments.json"}]
            if unexpected:
                raise UsageError(f"--out {out} holds files that are not this build's segments: {unexpected[:5]}")
            _write_listing(out, names, sizes, args, peak)
        label = "build" if single else f"segment {i + 1}/{len(sizes)} {names[i]}"
        if not single and (seg_dir / "dataset.json").is_file():
            log(f"{label}: already built, kept")
        else:
            if not single and seg_dir.exists():
                log(f"{label}: removing a partly written segment")
                _clear(seg_dir)
            child = forwarded + [
                "--out", str(seg_dir), "--target-windows", str(sizes[i]),
                "--seed-base", str(args.fresh_seed_base + args.fresh_seed_retries * before),
                "--rng-seed", str(args.rng_seed + i), "--no-segment", "--jobs", str(jobs)]
            if not single:
                for prev in names[:i]:
                    child += ["--disjoint-encodings-from", str(out / prev)]
            log(f"{label}: {sizes[i]} windows")
            rc = subprocess.call([sys.executable, sys.argv[0], *child])
            if rc == EXIT_MEMORY and jobs > MIN_JOBS:
                # Workers' memory does not shrink with a smaller piece (measured: 12 workers stayed at
                # 15-16 GB from 6.6M down to 0.4M windows), so first rebuild it with fewer workers.
                jobs = max(MIN_JOBS, jobs * 2 // 3)
                log(f"{label}: went over the memory limit at run time; rebuilding it with --jobs {jobs}")
                if single:
                    for p in list(out.iterdir()):
                        shutil.rmtree(p) if p.is_dir() else p.unlink()
                else:
                    _clear(seg_dir)
                continue
            if rc == EXIT_MEMORY:
                if len(sizes) >= MAX_SEGMENTS or sizes[i] < 2:
                    log(f"{label}: over the memory limit and cannot split further; lower --jobs or raise the limit")
                    return rc
                log(f"{label}: went over the memory limit at run time; splitting it in two and rebuilding")
                if single:   # the partial one-piece output goes; it becomes segments
                    for p in list(out.iterdir()):
                        shutil.rmtree(p) if p.is_dir() else p.unlink()
                    single = False
                else:
                    _clear(seg_dir)
                half = sizes[i] // 2
                sizes[i:i + 1] = [sizes[i] - half, half]
                continue
            if rc != 0:
                log(f"{label}: exit {rc}; run the same command again to resume here")
                return rc
            if args.plan_only:
                log("plan-only: planned the first piece only")
                return 0
        before += sizes[i]
        i += 1
    log("built one dataset" if single else f"built {len(sizes)} segments in {out}")
    return 0


def maybe_segment(args: argparse.Namespace, argv: Sequence[str]) -> int | None:
    """Run the build under the memory limit (child processes, see the module docstring);
    None means build in this process (no limit, --verify-only, a segment child, or --plan-only
    of a one-piece build)."""
    if args.verify_only or args.memory_limit_gb <= 0 or args.no_segment:
        return None
    k, peak = plan_segments(args)
    if k == 1 and args.plan_only:
        log(f"memory: estimated peak {peak / GIB:.1f} GB <= --memory-limit-gb {args.memory_limit_gb}: one build")
        return None
    return run_segments(args, argv, k, peak)
