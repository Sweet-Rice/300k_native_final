"""The build: plan -> budget -> worker pool (fork, jobs inherited, indices sent) -> shards ->
encodings.npz -> dataset.json."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any

from datagen.corpus.windows import ShardWriter

from .budget import allocate
from .memory import MemoryGuard, log_peak
from .common import SPLITS, UNTIERED, UsageError, log
from .document import dataset_document
from .fresh import FRESH_PART, assign_fresh_slots, compact_encoding_sets, finish_fresh, fresh_plan, record_fresh_result
from .plan import CORPUS_LANES, corpus_index, dataset_encoding_sets, plan
from .tasks import job_windows, pack_jobs, unpack_results, probe_image, run_job


_POOL_JOBS: tuple[Any, list] | None = None  # (func, jobs) of the pool being forked


def _call_index(i: int):
    func, jobs = _POOL_JOBS
    return func(jobs[i])


IMAP_WINDOWS_IN_FLIGHT = 8_000  # bound on windows submitted but not yet consumed (about 240 MB of records)
WORKER_POLL_S = 10.0  # how often a wait for a result checks that no pool worker has died


class WorkerDied(RuntimeError):
    """A pool worker exited while jobs were outstanding: its job's result will never arrive."""


def _get_or_raise(handle, pool, seen_workers: list):
    """``handle.get()``, but raise when a pool worker died (e.g. OOM-killed): its job never completes."""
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
    Workers inherit ``jobs`` through the fork and receive only indices."""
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
                    w = job_windows(jobs[nxt])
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
    side = planned["tasks"]
    probe = [t for t in side if profile_w.get(t["image"]["profile"], 1.0) > 0]
    started = time.monotonic()
    by_stem = {}  # capacity once per image, shared by every lane and pass
    for t in probe:
        by_stem.setdefault(t["image"]["stem"], t["image"])
    stems = sorted(by_stem)
    results, pool = _imap(probe_image, [(by_stem[st], params) for st in stems], args.jobs, chunksize=8)
    try:
        per_image = dict(zip(stems, results))
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    log(f"capacity: {len(stems)} images measured once in {time.monotonic() - started:.1f}s "
        f"({sum(r['capacity'] for r in per_image.values())} windows per pass and lane)")
    log(f"pre-pass: {len(probe)} tasks in {time.monotonic() - started:.1f}s")
    units = []
    for t in probe:
        r = per_image[t["image"]["stem"]]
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
    index = corpus_index(args.corpus, args.passes, args.skip_nolibc_twins, args.jobs)
    log(f"corpus: {len(index['images'])} images, {args.passes} passes x {len(CORPUS_LANES)} lanes "
        f"+ identity ({index['nolibc_twins_skipped']} nolibc twins out of plain lanes), "
        f"{time.monotonic() - started:.1f}s")
    planned = plan(index, args)
    disjoint_sets = []
    for d in args.disjoint_encodings_from:
        path = Path(d) / "dataset.json"
        if not path.is_file():
            raise UsageError(f"--disjoint-encodings-from {d}: {path} not found")
        sets = dataset_encoding_sets(Path(d), json.loads(path.read_text(encoding="utf-8")))
        sets = compact_encoding_sets(sets)  # int64 arrays: a fraction of the sets' memory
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
    params = {"root": str(args.corpus), "window_bytes": args.window_bytes, "align": args.align,
              "max_chunks": args.max_chunks, "min_code_rows": args.min_code_rows,
              "exclude_origin": frozenset(args.exclude_origin), "seen_frac": args.seen_frac,
              "rng_seed": args.rng_seed}
    budget = budget_plan(planned, params, args)
    if args.plan_only:
        by_level: dict[str, int] = {}
        for t in planned["tasks"]:
            if t.get("count"):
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
            if "eligible_bytes" not in t:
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
    fresh_state = fresh_plan(planned, disjoint_sets, params, args)
    disjoint_sets.clear()  # fresh_plan holds their union; free the per-dataset arrays
    args.out.mkdir(parents=True, exist_ok=True)
    writers = {s: ShardWriter(args.out / s, args.shard_size, args.window_bytes, args.max_chunks) for s in SPLITS}
    counts = {s: {"windows": 0, "by_level": {f"L{i}": 0 for i in range(5)}} for s in SPLITS}
    stats: dict[str, int] = {k: v for k, v in planned["skipped_selection"].items() if v}
    if planned["skipped_quarantine"]:
        stats["quarantined_group"] = planned["skipped_quarantine"]
        log(f"quarantined {len(planned['splits']['quarantined'])} groups "
            f"({planned['skipped_quarantine']} (encoding, image) pairs)")
    coverage = {"windows_by_level": {f"L{i}": 0 for i in range(5)}, "windows_by_lane": {},
                "start_rows_by_length_parcels": {str(n): 0 for n in range(1, 5)},
                "randomized_register_counts": {}}
    cells: dict[str, dict[str, dict[str, dict[str, dict[str, int]]]]] = {}
    by_compiler: dict[str, dict[str, int]] = {}
    by_profile: dict[str, dict[str, int]] = {}
    profile_w = args.profile_weight_map or {}
    jobs = [(task, params) for task in planned["tasks"] if profile_w.get(task["image"]["profile"], 1.0) > 0]
    assign_fresh_slots(jobs, fresh_state)
    # Split large fresh tasks into parts of at most FRESH_PART windows (consumed in order, so the
    # output is unchanged), then pack small consecutive jobs to balance workers by windows.
    split_jobs = []
    for task, p in jobs:
        count = task.get("count", 0) if "fresh_slot" in task else 0
        if count > FRESH_PART:
            split_jobs.extend((task, p, (k0, min(count, k0 + FRESH_PART))) for k0 in range(0, count, FRESH_PART))
        else:
            split_jobs.append((task, p))
    n_tasks = len(split_jobs)
    jobs = pack_jobs(split_jobs)
    log(f"build: packed {n_tasks} fresh jobs into {len(jobs)} (FRESH_PART={FRESH_PART})")
    results, pool = _imap(run_job, jobs, args.jobs)
    guard = MemoryGuard(getattr(args, "memory_limit_gb", 0.0))
    build_started = time.monotonic()
    max_rss = 0
    written_so_far = 0
    try:
        for n, (job, result) in enumerate(unpack_results(jobs, results), 1):
            task = job[0]
            first_part = len(job) < 3 or job[2][0] == 0
            written_so_far += len(result["records"])
            guard.check(pool, f"build at {written_so_far} windows")
            max_rss = max(max_rss, result.pop("max_rss_kib", 0))
            if n % 500 == 0:
                elapsed = time.monotonic() - build_started
                log(f"build: {n}/{n_tasks} tasks, {written_so_far} windows, {n / elapsed:.1f} tasks/s, "
                    f"{written_so_far / elapsed:.1f} windows/s, peak worker RSS {max_rss / 1024:.0f} MiB; "
                    f"{guard.summary()}")
            enc, img = task["encoding"], task["image"]
            record_fresh_result(fresh_state, task, result)
            level = f"L{enc['level']}"
            for split in ("train", "seen"):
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
    written = counts["train"]["windows"] + counts["seen"]["windows"]
    budget["quotas"]["written"] = written
    if written != budget["quotas"]["placed"]:  # capacity was measured with the same rng: never expected
        budget["warnings"].append(f"wrote {written} train+seen windows, planned {budget['quotas']['placed']}")
    document = dataset_document(args, index, planned, counts, dict(sorted(stats.items())), coverage, shards,
                                budget, composition)
    finish_fresh(fresh_state, document, planned, args)
    (args.out / "dataset.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    total = sum(c["windows"] for c in counts.values())
    log(f"wrote {total} windows: " + ", ".join(f"{s}={counts[s]['windows']}" for s in SPLITS))
    log(f"build pass {time.monotonic() - build_started:.1f}s, {total / max(time.monotonic() - build_started, 1e-9):.1f} "
        f"windows/s, peak worker RSS {max_rss / 1024:.0f} MiB")
    log_composition(document, args.window_bytes, time.monotonic() - started)
    guard.check(None, "end of build", force=True)
    log_peak(guard)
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
