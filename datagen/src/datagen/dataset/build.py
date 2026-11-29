"""The build: index -> plan -> budget -> worker pool -> shards -> encodings.npz -> dataset.json."""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing
import time
from collections import deque
from pathlib import Path
from typing import Any

from datagen.corpus.windows import ShardWriter

from .budget import allocate
from .common import SHARD_SIZE, SPLITS, UNTIERED, UsageError, WINDOW_BYTES, ALIGN, MIN_CODE_ROWS, log
from .document import dataset_document
from .encodings import assign_fresh_slots, finish_fresh, fresh_plan, record_fresh_result
from .memory import MemoryGuard
from .plan import CORPUS_LANES, corpus_index, encoding_keys, plan
from .tasks import job_windows, pack_jobs, probe_image, run_job, split_jobs, unpack_results

IMAP_WINDOWS_IN_FLIGHT = 8_000  # windows submitted but not yet consumed (about 240 MB of records)
WORKER_POLL_S = 10.0            # how often a wait for a result checks for dead workers
_POOL_JOBS: tuple[Any, list] | None = None  # (func, jobs) of the pool being forked


class WorkerDied(RuntimeError):
    """A pool worker exited (e.g. OOM-killed) while jobs were outstanding."""


def _call_index(i: int):
    func, jobs = _POOL_JOBS
    return func(jobs[i])


def _get_or_raise(handle, pool, seen_workers: list):
    """``handle.get()``, raising when a pool worker died (its job would never complete)."""
    while True:
        try:
            return handle.get(timeout=WORKER_POLL_S)
        except multiprocessing.TimeoutError:
            pass
        seen_workers += [p for p in pool._pool if p not in seen_workers]
        dead = [(p.pid, p.exitcode) for p in seen_workers if p.exitcode not in (None, 0)]
        if dead:
            pool.terminate()
            raise WorkerDied(f"pool worker(s) exited mid-build (pid, exitcode; -9 = SIGKILL, e.g. OOM): {dead}")


def _bounded(pool, jobs: list, workers: int):
    """Results in job order, submitting ahead only while the windows in flight stay under the
    bound (always at least 4 jobs per worker), so finished results cannot pile up."""
    seen_workers, pending, in_flight, nxt = list(pool._pool), deque(), 0, 0
    while nxt < len(jobs) or pending:
        while nxt < len(jobs) and (in_flight < IMAP_WINDOWS_IN_FLIGHT or len(pending) < 4 * workers):
            w = max(1, job_windows(jobs[nxt]))
            pending.append((pool.apply_async(_call_index, (nxt,)), w))
            in_flight += w
            nxt += 1
        handle, w = pending.popleft()
        in_flight -= w
        yield _get_or_raise(handle, pool, seen_workers)


def _imap(func, jobs: list, workers: int, chunksize: int = 1):
    """(results in order, pool or None). Workers inherit ``jobs`` through the fork and get indices."""
    global _POOL_JOBS
    if workers <= 1:
        return map(func, jobs), None
    _POOL_JOBS = (func, jobs)
    gc.collect()
    gc.freeze()  # keep the collector off the inherited pages, so workers do not copy them
    pool = multiprocessing.get_context("fork").Pool(workers)
    if func is run_job:
        return _bounded(pool, jobs, workers), pool
    return pool.imap(_call_index, range(len(jobs)), chunksize=chunksize), pool


def _close(pool) -> None:
    if pool is not None:
        pool.close()
        pool.join()


def _tier(img: dict[str, Any]) -> str:
    return img["tier"] or UNTIERED


def _capacity_table(units: list[dict[str, Any]]) -> dict[str, Any]:
    table = {"windows": sum(u["capacity"] for u in units), "eligible_bytes": sum(u["eligible_bytes"] for u in units),
             "by_tier": {}}
    for u in units:
        row = table["by_tier"].setdefault(u["tier"], {"windows": 0, "eligible_bytes": 0, "projects": {}})
        prow = row["projects"].setdefault(u["project"], {"windows": 0, "eligible_bytes": 0})
        for r in (row, prow):
            r["windows"] += u["capacity"]
            r["eligible_bytes"] += u["eligible_bytes"]
    return table


def budget_plan(planned: dict[str, Any], params: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Measure each image's capacity once, allocate --target-windows and set each task's ``count``."""
    started = time.monotonic()
    tasks = planned["tasks"]
    by_stem = {t["image"]["stem"]: t["image"] for t in reversed(tasks)}
    stems = sorted(by_stem)
    results, pool = _imap(probe_image, [(by_stem[s], params) for s in stems], args.jobs, chunksize=8)
    try:
        per_image = dict(zip(stems, results))
    finally:
        _close(pool)
    log(f"capacity: {len(stems)} images measured once in {time.monotonic() - started:.1f}s "
        f"({sum(r['capacity'] for r in per_image.values())} windows per pass and lane)")
    units = []
    for t in tasks:
        r = per_image[t["image"]["stem"]]
        t["eligible_bytes"], t["capacity"] = r["eligible_bytes"], r["capacity"]
        units.append({"key": (t["encoding"]["dir"], t["image"]["stem"]), "tier": _tier(t["image"]),
                      "project": t["image"]["project"], "level": f"L{t['encoding']['level']}",
                      "profile": t["image"]["profile"], **r})
    budget = allocate(units, args)
    for t in tasks:
        t["count"] = budget["task_quota"].get((t["encoding"]["dir"], t["image"]["stem"]), 0)
    budget["capacity"] = _capacity_table(units)
    budget["quotas"] = {"target_windows": args.target_windows, "placed": sum(budget["task_quota"].values()),
                        "capacity": budget["capacity"], "tiers": budget["quotas"]}
    return budget


def _check_superset(planned: dict[str, Any], dirs: list[Path]) -> None:
    for d in dirs:
        theirs = json.loads((Path(d) / "dataset.json").read_text(encoding="utf-8"))["holdout_sets"]
        for key in ("groups", "projects"):
            missing = sorted(set(theirs.get(key, [])) - set(planned["holdout_sets"][key]))
            if missing:
                raise UsageError(f"--heldout-superset-of {d}: {len(missing)} held-out {key} of it are not held "
                                 f"out here, first {missing[:5]}")
        log(f"hold-outs include every group ({len(theirs.get('groups', []))}) and project "
            f"({len(theirs.get('projects', []))}) held out by {d}")


def _plan_only_report(planned: dict[str, Any], budget: dict[str, Any], args, started: float) -> None:
    """Placed windows per level and, per tier, programs, projects, unique eligible bytes (per image
    the largest over its tasks) and draws per code byte."""
    by_level: dict[str, int] = {}
    img_bytes: dict[int, int] = {}
    tiers: dict[str, dict[str, Any]] = {}
    for t in planned["tasks"]:
        img, lv = t["image"], f"L{t['encoding']['level']}"
        img_bytes[img["image_id"]] = max(img_bytes.get(img["image_id"], 0), int(t["eligible_bytes"]))
        row = tiers.setdefault(_tier(img), {"placed": 0, "images": set(), "groups": set(), "projects": set(),
                                            "by_level": {}})
        row["images"].add(img["image_id"])
        if t["count"]:
            by_level[lv] = by_level.get(lv, 0) + t["count"]
            row["placed"] += t["count"]
            row["groups"].add(img["group"])
            row["projects"].add(img["project"])
            row["by_level"][lv] = row["by_level"].get(lv, 0) + t["count"]
    log(f"plan-only: target {args.target_windows} placed {budget['quotas']['placed']} "
        f"capacity {budget['capacity']['windows']} shortfall {budget['shortfall']['total']} "
        f"by level {dict(sorted(by_level.items()))} warnings {budget['warnings'][:3]}")
    for tier, row in sorted(tiers.items()):
        ub = sum(img_bytes[i] for i in row["images"])
        lv = {k: round(100 * v / max(1, row["placed"]), 2) for k, v in sorted(row["by_level"].items())}
        log(f"plan-only tier {tier}: placed {row['placed']} "
            f"({100 * row['placed'] / max(1, budget['quotas']['placed']):.2f}%), groups {len(row['groups'])}, "
            f"projects {len(row['projects'])}, unique eligible bytes {ub}, "
            f"draws per code byte {row['placed'] * WINDOW_BYTES / max(1, ub):.2f}, levels % {lv}")
    log(f"plan-only: planned in {time.monotonic() - started:.1f}s")


def _bump(d: dict, key: str, n: int = 1) -> None:
    d[key] = d.get(key, 0) + n


class Tally:
    """Counts, coverage and composition of the written windows."""

    def __init__(self, planned: dict[str, Any]) -> None:
        self.counts = {s: {"windows": 0, "by_level": {f"L{i}": 0 for i in range(5)}} for s in SPLITS}
        self.stats = {k: v for k, v in planned["skipped_selection"].items() if v}
        if planned["skipped_quarantine"]:
            self.stats["quarantined_group"] = planned["skipped_quarantine"]
        self.coverage = {"windows_by_level": {f"L{i}": 0 for i in range(5)}, "windows_by_lane": {},
                         "start_rows_by_length_parcels": {str(n): 0 for n in range(1, 5)},
                         "randomized_register_counts": {}}
        self.cells: dict[str, Any] = {}
        self.by_compiler: dict[str, dict[str, int]] = {}
        self.by_profile: dict[str, dict[str, int]] = {}

    def add(self, job: tuple, result: dict[str, Any]) -> None:
        enc, img = job[0]["encoding"], job[0]["image"]
        level, tier = f"L{enc['level']}", _tier(img)
        lane = "identity" if enc["identity"] else f"scrambler-l{enc['scrambler_level']}" + ("-r" if enc["randomize"] else "")
        for split in ("train", "seen"):
            cell = self.cells.setdefault(split, {}).setdefault(tier, {}).setdefault(img["project"], {}) \
                .setdefault(level, {"windows": 0, "eligible_bytes": 0, "tasks": 0})
            cell["eligible_bytes"] += int(result["eligible_bytes"])
            cell["tasks"] += 1 if len(job) < 3 or job[2][0] == 0 else 0  # a task's first part counts it
        for split, _ in result["records"]:
            self.counts[split]["windows"] += 1
            self.counts[split]["by_level"][level] += 1
            self.coverage["windows_by_level"][level] += 1
            self.cells[split][tier][img["project"]][level]["windows"] += 1
            _bump(self.by_compiler.setdefault(split, {}), img["compiler"])
            _bump(self.by_profile.setdefault(split, {}), img["profile"])
            _bump(self.coverage["windows_by_lane"], lane)
        for n in range(1, 5):
            self.coverage["start_rows_by_length_parcels"][str(n)] += int(result["lengths"][n])
        if result.get("register_counts"):
            self.coverage["randomized_register_counts"].setdefault(enc["dir"], []).extend(result["register_counts"])
        for k, v in result["stats"].items():
            _bump(self.stats, k, int(v))

    def finish(self) -> dict[str, Any]:
        """Sorted register counts, empty levels and per-cell coverage; returns the composition."""
        cov = self.coverage
        cov["randomized_register_counts"] = {d: sorted(set(v)) for d, v in cov["randomized_register_counts"].items()}
        cov["levels_without_windows"] = [k for k, v in cov["windows_by_level"].items() if not v]
        for tiers in self.cells.values():
            for projects in tiers.values():
                for levels in projects.values():
                    for cell in levels.values():
                        cell["coverage"] = (round(cell["windows"] * WINDOW_BYTES / cell["eligible_bytes"], 6)
                                            if cell["eligible_bytes"] else None)
        return {"cells": _sorted_tree(self.cells), "compiler": _sorted_tree(self.by_compiler),
                "profile": _sorted_tree(self.by_profile)}


def _write_windows(jobs, args, writers, tally: Tally, fresh_state) -> tuple[int, MemoryGuard]:
    """Run the jobs in the pool and write their records in order; returns the peak worker RSS."""
    results, pool = _imap(run_job, jobs, args.jobs)
    guard, started, max_rss, written = MemoryGuard(args.memory_limit_gb), time.monotonic(), 0, 0
    try:
        for n, (job, result) in enumerate(unpack_results(jobs, results), 1):
            written += len(result["records"])
            guard.check(pool, f"build at {written} windows")
            max_rss = max(max_rss, result.pop("max_rss_kib", 0))
            if n % 500 == 0:
                elapsed = time.monotonic() - started
                log(f"build: {n} tasks, {written} windows, {n / elapsed:.1f} tasks/s, {written / elapsed:.1f} "
                    f"windows/s, peak worker RSS {max_rss / 1024:.0f} MiB; {guard.summary()}")
            record_fresh_result(fresh_state, job[0], result)
            tally.add(job, result)
            for split, record in result["records"]:
                writers[split].add(record)
    except BaseException:
        if pool is not None:
            pool.terminate()  # do not wait for the rest of a failed build
        raise
    finally:
        _close(pool)
    return max_rss, guard


def build(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    index = corpus_index(args.corpus, args.passes, args.jobs)
    log(f"corpus: {len(index['images'])} images, {args.passes} passes x {len(CORPUS_LANES)} lanes + identity "
        f"({index['nolibc_twins_skipped']} nolibc twins out of plain lanes), {time.monotonic() - started:.1f}s")
    planned = plan(index, args)
    disjoint_sets = []
    for d in args.disjoint_encodings_from:
        disjoint_sets.append(encoding_keys(d))
        log(f"disjoint encodings from {d}: {len(disjoint_sets[-1]['all_seeds'])} seeds, "
            f"{len(disjoint_sets[-1]['all_language_ids'])} language_ids")
    _check_superset(planned, args.heldout_superset_of)
    if args.out.exists() and any(args.out.iterdir()):
        raise UsageError(f"--out {args.out} exists and is not empty")
    params = {"root": str(args.corpus), "window_bytes": WINDOW_BYTES, "align": ALIGN, "max_chunks": args.max_chunks,
              "min_code_rows": MIN_CODE_ROWS, "exclude_origin": frozenset(args.exclude_origin),
              "seen_frac": args.seen_frac, "rng_seed": args.rng_seed}
    budget = budget_plan(planned, params, args)
    if args.plan_only:
        _plan_only_report(planned, budget, args, started)
        return {}
    fresh_state = fresh_plan(planned, disjoint_sets, params, args)
    disjoint_sets.clear()  # fresh_plan holds their union
    assign_fresh_slots(planned["tasks"], fresh_state)
    jobs = pack_jobs(split_jobs(planned["tasks"], params))
    args.out.mkdir(parents=True, exist_ok=True)
    writers = {s: ShardWriter(args.out / s, SHARD_SIZE, WINDOW_BYTES, args.max_chunks) for s in SPLITS}
    tally = Tally(planned)
    build_started = time.monotonic()
    max_rss, guard = _write_windows(jobs, args, writers, tally, fresh_state)
    shards = {}
    for split, writer in writers.items():
        writer.flush()
        shards[split] = writer.shards
    composition = tally.finish()
    written = tally.counts["train"]["windows"] + tally.counts["seen"]["windows"]
    budget["quotas"]["written"] = written
    if written != budget["quotas"]["placed"]:  # capacity was measured with the same rng: never expected
        budget["warnings"].append(f"wrote {written} train+seen windows, planned {budget['quotas']['placed']}")
    document = dataset_document(args, index, planned, tally.counts, dict(sorted(tally.stats.items())),
                                tally.coverage, shards, budget, composition)
    finish_fresh(fresh_state, document, planned, args)
    (args.out / "dataset.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    seconds = time.monotonic() - build_started
    log(f"wrote {written} train+seen windows in {seconds:.1f}s, peak worker RSS {max_rss / 1024:.0f} MiB")
    log_composition(document, time.monotonic() - started)
    guard.check(None, "end of build", force=True)
    log(guard.summary())
    return document


def _sorted_tree(tree: Any) -> Any:
    return {k: _sorted_tree(tree[k]) for k in sorted(tree)} if isinstance(tree, dict) else tree


def _level_share_lines(shares: dict[str, Any]) -> list[str]:
    """Requested / achieved level shares in percent, overall then per tier."""
    columns = [("all", shares["overall"])] + list(shares["by_tier"].items())
    widths = [max(len(name), 13) for name, _ in columns]
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}"  # noqa: E731
    lines = ["level share % (requested / achieved)",
             f"  {'level':<6}" + "  ".join(f"{name:>{w}}" for (name, _), w in zip(columns, widths))]
    for lv in sorted({lv for _, t in columns for lv in t["levels"]}):
        rows = [t["levels"].get(lv, {"requested": None, "achieved": None}) for _, t in columns]
        lines.append(f"  {lv:<6}" + "  ".join(f"{pct(r['requested']) + ' / ' + pct(r['achieved']):>{w}}"
                                              for r, w in zip(rows, widths)))
    return lines


def log_composition(document: dict[str, Any], seconds: float) -> None:
    """Windows, eligible MB and coverage per split, tier and project; budget summary and warnings."""
    lines = [f"{'split':<18} {'tier':<12} {'project':<22} {'windows':>9} {'elig MB':>9} {'cover':>6}"]
    for split, tiers in document["composition"].items():
        for tier, projects in tiers.items():
            for project, levels in projects.items():
                windows = sum(c["windows"] for c in levels.values())
                eligible = sum(c["eligible_bytes"] for c in levels.values())
                cover = f"{windows * WINDOW_BYTES / eligible:6.3f}" if eligible else "     -"
                lines.append(f"{split:<18} {tier:<12} {project:<22} {windows:>9} {eligible / 1e6:>9.2f} {cover}")
    q = document["quotas"]
    lines.append(f"target {q['target_windows']}  placed {q['placed']}  written {q['written']}  "
                 f"capacity {q['capacity']['windows']}  shortfall {document['shortfall']['total']}")
    lines += _level_share_lines(document["level_shares"])
    lines += [f"warning: {w}" for w in document["warnings"]]
    lines.append(f"build time {seconds:.1f}s")
    log("\n".join(lines))
