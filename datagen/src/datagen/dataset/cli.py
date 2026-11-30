"""Command line, constants, the runtime memory check and segmented builds.

Exit status: 0 ok, 2 bad arguments or inputs, 3 fresh-encoding rule violated, 5 measured memory over
--memory-limit-gb. Above the estimated limit the build runs as segments OUT/<name>-segNN (children
with --rng-seed + k, seeds after earlier segments' slots, earlier segments disjoint). A child that
exits 5 is rebuilt with 2/3 of the jobs (down to MIN_JOBS), then split in two. OUT/segments.json
lists the segments; a rerun keeps finished ones."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EXIT_OK, EXIT_USAGE, EXIT_FRESH, EXIT_MEMORY = 0, 2, 3, 5
DATASET_FORMAT, INDEX_FORMAT, ENCODINGS_FILE = "ad-training-windows/1", "ad-corpus-scrambled/1", "encodings.npz"
SPLITS = ("train", "seen", "heldout_encodings", "heldout_programs", "heldout_both")
IDENTITY_SEED, UNTIERED = -1, "untiered"
WINDOW_BYTES, ALIGN, MIN_CODE_ROWS, SHARD_SIZE = 1024, 8, 0.5, 4096
FRESH_REJECT_REASONS = ("heldout_seed", "disjoint_from_seed", "level1_little_endian",
                        "randomized_transform_error", "randomized_capacity_0")
GIB = 1 << 30
# Peak estimate (measured 2026-11-27, cosine200k: 11 GB parent at 6.57M windows, 11.8M disjoint encodings)
BASE_BYTES, PER_WINDOW_BYTES, PER_DISJOINT_BYTES, PER_WORKER_BYTES = int(4.5 * GIB), 600, 24, int(1.4 * GIB)
MAX_SEGMENTS, MIN_JOBS = 64, 4
_OWN = ("--out", "--target-windows", "--seed-base", "--rng-seed", "--no-segment", "--jobs")  # set per child
UsageError, FreshEncodingError, MemoryLimitExceeded = (type(n, (Exception,), {}) for n in
                                                       ("UsageError", "FreshEncodingError", "MemoryLimitExceeded"))


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse_args(argv) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="build_dataset.py")
    path, req, many = dict(type=Path, required=True), dict(required=True), dict(action="append", default=[])
    for flag, kw in [("corpus", path), ("out", path), ("passes", dict(type=int, default=4)), ("heldout-seeds", req),
                     ("heldout-projects", req), ("heldout-programs", dict(default="0")), ("heldout-programs-tiers", {}),
                     ("split-seed", dict(type=int, default=0)), ("exclude-origin", many),
                     ("max-chunks", dict(type=int, default=1)), ("rng-seed", dict(type=int, default=0)),
                     ("share-identity", dict(action="store_true")), ("project-cap", dict(type=float, default=1.0)),
                     ("target-windows", dict(type=int, required=True)), ("seen-frac", dict(type=float, default=0.05)),
                     ("jobs", dict(type=int, default=os.cpu_count() or 1)),
                     ("memory-limit-gb", dict(type=float, default=20.0)),
                     ("emit", dict(choices=("train,seen", "eval"), default="train,seen")), ("stage", {}),
                     ("tier-weights", req), ("level-weights", req),
                     ("seed-base", dict(dest="fresh_seed_base", type=int, required=True)),
                     ("seed-retries", dict(dest="fresh_seed_retries", type=int, default=64)),
                     ("disjoint-encodings-from", {**many, "type": Path}),
                     ("heldout-superset-of", {**many, "type": Path}),
                     ("plan-only", dict(action="store_true")), ("no-segment", dict(action="store_true"))]:
        p.add_argument("--" + flag, **kw)
    a = p.parse_args(argv)
    for bad, msg in [(a.passes < 1 or a.target_windows < 0 or a.split_seed < 0, "--passes >= 1, --target-windows and "
                      "--split-seed >= 0"), (a.fresh_seed_base < 0 or a.fresh_seed_retries < 1, "--seed-base >= 0 "
                      "and --seed-retries >= 1"), (not 0 < a.project_cap <= 1 or not 0 <= a.seen_frac <= 1,
                      "--project-cap in (0, 1] and --seen-frac in [0, 1]"), (not 1 <= a.max_chunks <= 128,
                      "--max-chunks in 1..128")]:
        if bad:
            raise UsageError(f"want {msg}")
    a.tier_weight_map, a.level_weight_map = _weights(a.tier_weights, "tier"), _weights(a.level_weights, "level")
    if not set(a.level_weight_map) <= {f"L{i}" for i in range(5)}:
        raise UsageError("--level-weights: levels are L0..L4")
    a.jobs = max(1, min(a.jobs, os.cpu_count() or 1))
    tiers = a.heldout_programs_tiers
    a.heldout_programs_tier_list = None if tiers is None else sorted({t.strip() for t in tiers.split(",")} - {""})
    if a.heldout_programs_tier_list == []:
        raise UsageError("--heldout-programs-tiers: name at least one tier")
    return a


def _weights(spec: str, kind: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in spec.split(","):
        name, _, value = (s.strip() for s in part.partition("="))
        try:
            w = float(value)
        except ValueError:
            w = -1.0
        if not name or name in out or not 0 <= w < float("inf"):
            raise UsageError(f"--{kind}-weights: bad entry {part!r} (want NAME=W, W >= 0, each name once)")
        out[name] = w
    if not any(out.values()):
        raise UsageError(f"--{kind}-weights: every weight is 0")
    return out


def _kib(path: str, fields: tuple[str, ...]) -> int:
    try:
        with open(path) as f:
            return sum(int(line.split()[1]) for line in f if line.split(":", 1)[0] in fields)
    except OSError:
        return 0


def measure(pool=None) -> dict[str, int]:
    """Parent RSS plus the pool workers' private memory; the machine's available memory."""
    parent = _kib("/proc/self/status", ("VmRSS",)) * 1024
    workers = sum(_kib(f"/proc/{p.pid}/smaps_rollup", ("Private_Clean", "Private_Dirty", "SwapPss"))
                  for p in list(getattr(pool, "_pool", [])) if p.pid is not None) * 1024
    return {"parent": parent, "workers": workers, "total": parent + workers,
            "available": _kib("/proc/meminfo", ("MemAvailable",)) * 1024 or 1 << 62}


class MemoryGuard:
    """``check`` raises MemoryLimitExceeded over the limit or under 1 GiB available (every 5 s)."""

    def __init__(self, limit_gb: float) -> None:
        self.limit, self.last, self.peak = int(limit_gb * GIB) if limit_gb > 0 else 0, 0.0, 0

    def check(self, pool=None, where: str = "build", force: bool = False) -> None:
        if not force and time.monotonic() - self.last < 5.0:
            return
        self.last, m = time.monotonic(), measure(pool)
        self.peak = max(self.peak, m["total"])
        if self.limit and (m["total"] > self.limit or m["available"] < GIB):
            raise MemoryLimitExceeded(f"{where}: measured {m['total'] / GIB:.1f} GB (parent {m['parent'] / GIB:.1f}, "
                                      f"workers {m['workers'] / GIB:.1f}, machine available {m['available'] / GIB:.1f})"
                                      f", --memory-limit-gb {self.limit / GIB:.1f}")


def segment_sizes(total: int, k: int) -> list[int]:
    base, extra = divmod(total, k)
    return [base + (i < extra) for i in range(k)]


def plan_segments(args) -> tuple[int, int]:
    """(segments, estimated peak bytes of the largest); segment i also loads segments 0..i-1."""
    disjoint = 0  # seeds plus language_ids loaded from --disjoint-encodings-from
    for d in args.disjoint_encodings_from:
        if not (d / "dataset.json").is_file():
            raise UsageError(f"--disjoint-encodings-from {d}: {d / 'dataset.json'} not found")
        if (d / ENCODINGS_FILE).is_file():
            with np.load(d / ENCODINGS_FILE) as table:
                disjoint += 2 * int(table["seed"].shape[0])
        else:
            disjoint += 2 * len(json.loads((d / "dataset.json").read_text(encoding="utf-8")).get("encodings", []))
    for k in range(1, MAX_SEGMENTS + 1):
        sizes = segment_sizes(args.target_windows, k)
        peak = max(BASE_BYTES + PER_WINDOW_BYTES * n + PER_DISJOINT_BYTES * (disjoint + 2 * sum(sizes[:i]))
                   + PER_WORKER_BYTES * args.jobs for i, n in enumerate(sizes))
        if peak <= int(args.memory_limit_gb * GIB):
            return k, peak
    raise UsageError(f"--memory-limit-gb {args.memory_limit_gb}: {MAX_SEGMENTS} segments are still estimated above "
                     "it; lower --jobs or raise the limit")


def _clear(path: Path, single: bool) -> None:
    """Remove a piece's partial output (one-piece build: everything in --out)."""
    for p in (list(path.iterdir()) if single else [path]) if path.is_dir() else []:
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def run_segments(args, argv, k: int, peak: int) -> int:
    out, name, listing = args.out, args.out.resolve().name, args.out / "segments.json"
    sizes = segment_sizes(args.target_windows, k)
    if listing.is_file():  # resume with the sizes (after splits) of an earlier run of the same target
        old = json.loads(listing.read_text(encoding="utf-8"))
        sizes = list(old["windows"]) if old.get("target_windows") == args.target_windows else sizes
    forwarded = [a for i, a in enumerate(argv) if a.split("=", 1)[0] not in _OWN
                 and not (i and argv[i - 1] in _OWN)]
    single, jobs, i, before = len(sizes) == 1, args.jobs, 0, 0
    log(f"memory: estimated peak {peak / GIB:.1f} GB: " + ("one build" if single else f"{len(sizes)} segments"))
    while i < len(sizes):
        names = [f"{name}-seg{j:02d}" for j in range(len(sizes))]
        seg_dir, label = (out, "build") if single else (out / names[i], f"segment {i + 1}/{len(sizes)} {names[i]}")
        if not single:
            out.mkdir(parents=True, exist_ok=True)
            unexpected = [p.name for p in out.iterdir() if p.name not in set(names) | {"segments.json"}]
            if unexpected:
                raise UsageError(f"--out {out} holds files that are not this build's segments: {unexpected[:5]}")
            listing.write_text(json.dumps({
                "segments": names, "windows": sizes, "target_windows": args.target_windows,
                "memory_limit_gb": args.memory_limit_gb, "estimated_peak_gb": round(peak / GIB, 2),
                "note": "each segment is a complete dataset; --data of the trainer accepts this folder"},
                indent=2) + "\n", encoding="utf-8")
            if (seg_dir / "dataset.json").is_file():
                log(f"{label}: already built, kept")
                before, i = before + sizes[i], i + 1
                continue
            _clear(seg_dir, False)
        log(f"{label}: {sizes[i]} windows")
        child = forwarded + ["--out", str(seg_dir), "--target-windows", str(sizes[i]),
                             "--seed-base", str(args.fresh_seed_base + args.fresh_seed_retries * before),
                             "--rng-seed", str(args.rng_seed + i), "--no-segment", "--jobs", str(jobs)]
        for p in ([] if single else names[:i]):
            child += ["--disjoint-encodings-from", str(out / p)]
        rc = subprocess.call([sys.executable, sys.argv[0], *child])
        if rc == EXIT_MEMORY and (jobs > MIN_JOBS or (len(sizes) < MAX_SEGMENTS and sizes[i] >= 2)):
            _clear(seg_dir, single)
            if jobs > MIN_JOBS:
                jobs = max(MIN_JOBS, jobs * 2 // 3)
                log(f"{label}: over the memory limit at run time; rebuilding it with --jobs {jobs}")
            else:
                log(f"{label}: over the memory limit at run time; splitting it in two")
                single, sizes[i:i + 1] = False, [sizes[i] - sizes[i] // 2, sizes[i] // 2]
            continue
        if rc != 0:
            log(f"{label}: exit {rc}; run the same command again to resume here")
            return rc
        if args.plan_only:
            return 0  # planned the first piece only
        before, i = before + sizes[i], i + 1
    log("built one dataset" if single else f"built {len(sizes)} segments in {out}")
    return 0


def main(argv=None) -> int:
    from .build import build
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parse_args(argv)
        if args.memory_limit_gb > 0 and not args.no_segment:
            k, peak = plan_segments(args)
            if k > 1 or not args.plan_only:
                return run_segments(args, argv, k, peak)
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
