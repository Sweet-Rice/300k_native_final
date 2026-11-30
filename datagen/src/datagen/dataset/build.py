"""The build: index -> plan -> quotas -> worker pool -> shards, encodings.npz and dataset.json.

encodings.npz: one row per scrambled window (windows = 1) and per used identity encoding, sorted by
encoding_id; language_id without language_id_prefix; template_encoding_id is the planned task's
encoding; split indexes splits_order (-1 identity)."""
from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing
import time
from collections import deque
from pathlib import Path

import numpy as np

from datagen.corpus.labels import CLASS_NAMES, FIELD_TYPE_NAMES
from datagen.corpus.windows import RECORD_FIELDS, ShardWriter, write_npz
from datagen.scrambler.mapping import LANGUAGE_PREFIX

from .cli import (ALIGN, DATASET_FORMAT, ENCODINGS_FILE, FRESH_REJECT_REASONS, GIB, IDENTITY_SEED, MIN_CODE_ROWS,
                  SHARD_SIZE, SPLITS, UNTIERED, WINDOW_BYTES, FreshEncodingError, MemoryGuard, UsageError, log)
from .plan import CORPUS_LANES, allocate, corpus_index, encoding_keys, lid_key, plan
from .work import is_in, make_jobs, part_windows, probe_image, run_job

IN_FLIGHT = 8_000  # windows submitted to the pool but not yet consumed (about 240 MB of records)
IMAGE_KEYS = ("image_id", "stem", "group", "sha256", "size", "project", "program", "tier", "lane",
              "compiler", "profile")
COLUMNS = {"encoding_id": "int32", "seed": "int32", "scrambler_level": "int8", "level": "uint8",
           "randomize": "bool", "image_id": "int32", "language_id": "S64", "template_encoding_id": "int32",
           "split": "int8", "windows": "int32"}
_POOL_JOBS = None  # (func, jobs) inherited by forked workers


def _call(i: int):
    return _POOL_JOBS[0](_POOL_JOBS[1][i])


def _bounded(pool, jobs: list, workers: int):
    """Results in order, submitting ahead while under IN_FLIGHT windows (or 4 jobs per worker);
    raises when a worker died (e.g. OOM-killed), whose job would never finish."""
    seen, pending, in_flight, nxt = list(pool._pool), deque(), 0, 0
    while nxt < len(jobs) or pending:
        while nxt < len(jobs) and (in_flight < IN_FLIGHT or len(pending) < 4 * workers):
            pending.append((pool.apply_async(_call, (nxt,)), max(1, sum(map(part_windows, jobs[nxt])))))
            in_flight, nxt = in_flight + pending[-1][1], nxt + 1
        handle, w = pending.popleft()
        in_flight -= w
        while not handle.ready():
            handle.wait(10.0)
            seen += [p for p in pool._pool if p not in seen]
            if dead := [(p.pid, p.exitcode) for p in seen if p.exitcode not in (None, 0)]:
                pool.terminate()
                raise RuntimeError(f"pool worker(s) exited mid-build (pid, exitcode): {dead}")
        yield handle.get()


def _imap(func, jobs: list, workers: int):
    """(results in order, pool or None)."""
    global _POOL_JOBS
    if workers <= 1:
        return map(func, jobs), None
    _POOL_JOBS = (func, jobs)
    gc.collect()
    gc.freeze()  # keep the collector off the inherited pages, so workers do not copy them
    pool = multiprocessing.get_context("fork").Pool(workers)
    return (_bounded(pool, jobs, workers) if func is run_job else pool.imap(_call, range(len(jobs)), chunksize=8)), pool


def _close(pool) -> None:
    if pool is not None:
        pool.close()
        pool.join()


def _bump(d: dict, key, n: int = 1) -> None:
    d[key] = d.get(key, 0) + n


def build(args) -> None:
    started = time.monotonic()
    index = corpus_index(args.corpus, args.passes, args.jobs)
    log(f"corpus: {len(index['images'])} images, {args.passes} passes x {len(CORPUS_LANES)} lanes + identity "
        f"({index['nolibc_twins_skipped']} nolibc twins out of plain lanes)")
    planned = plan(index, args)
    tasks = planned["tasks"]
    disjoint = [encoding_keys(d) for d in args.disjoint_encodings_from]
    for d in args.heldout_superset_of:
        theirs = json.loads((Path(d) / "dataset.json").read_text(encoding="utf-8"))["holdout_sets"]
        for key in ("groups", "projects"):
            if missing := sorted(set(theirs.get(key, [])) - set(planned["holdout_sets"][key])):
                raise UsageError(f"--heldout-superset-of {d}: {len(missing)} held-out {key} of it are not held "
                                 f"out here, first {missing[:5]}")
    if args.out.exists() and any(args.out.iterdir()):
        raise UsageError(f"--out {args.out} exists and is not empty")
    params = {"root": str(args.corpus), "max_chunks": args.max_chunks, "exclude_origin": frozenset(args.exclude_origin),
              "seen_frac": args.seen_frac, "rng_seed": args.rng_seed}

    # Quotas: capacity measured once per image, then each task's ``count``.
    by_stem = {t["image"]["stem"]: t["image"] for t in reversed(tasks)}
    stems = sorted(by_stem)
    results, pool = _imap(probe_image, [(by_stem[s], params) for s in stems], args.jobs)
    try:
        per_image = dict(zip(stems, results))
    finally:
        _close(pool)
    units = []
    for t in tasks:
        t.update(per_image[t["image"]["stem"]])
        units.append({"key": (t["encoding"]["dir"], t["image"]["stem"]), "tier": t["image"]["tier"] or UNTIERED,
                      "project": t["image"]["project"], "level": f"L{t['encoding']['level']}",
                      "profile": t["image"]["profile"], "eligible_bytes": t["eligible_bytes"],
                      "capacity": t["capacity"]})
    budget = allocate(units, args)
    for t, u in zip(tasks, units):
        t["count"] = budget["task_quota"][u["key"]]
    placed = sum(budget["task_quota"].values())
    if args.plan_only:
        by_level, by_tier = {}, {}
        for t, u in zip(tasks, units):
            _bump(by_level, u["level"], t["count"])
            _bump(by_tier, u["tier"], t["count"])
        log(f"plan-only: target {args.target_windows} placed {placed} capacity {sum(u['capacity'] for u in units)} "
            f"shortfall {budget['shortfall']['total']} by level {dict(sorted(by_level.items()))} "
            f"by tier {dict(sorted(by_tier.items()))} warnings {budget['warnings'][:3]}")
        return

    # Fresh encodings: window slot s of the scrambled tasks tries seeds seed_base + s * retries + r.
    seed_info = planned["splits"]["seeds"]
    heldout = set(seed_info["heldout"]) | {int(s) for s in seed_info.get("listed", [])}
    seeds = np.concatenate([np.zeros(0, np.int64)] + [s["all_seeds"] for s in disjoint])
    dis_seeds = np.unique(seeds[seeds != IDENTITY_SEED])
    forbidden = np.unique(np.concatenate([np.zeros(0, np.int64)] + [s["all_language_ids"] for s in disjoint]))
    del disjoint, seeds
    fp = params["fresh"] = {"seed_base": args.fresh_seed_base, "retries": args.fresh_seed_retries,
                            "id_base": max(e["encoding_id"] for e in planned["encodings"] if e["identity"]) + 1,
                            "heldout_seeds": frozenset(heldout), "disjoint_seeds": dis_seeds}
    slots = 0
    for t in tasks:
        if not t["encoding"]["identity"] and t["count"] > 0:
            t["fresh_slot"], slots = slots, slots + t["count"]
    if fp["seed_base"] + slots * fp["retries"] > 2**31 - 1 or fp["id_base"] + slots > 2**31 - 1:
        raise UsageError(f"--seed-base {fp['seed_base']}: {slots} window slots x {fp['retries']} seeds "
                         "do not fit the int32 seed and encoding_id fields")
    lids, used_seeds, rows, identity_windows = {}, set(), [], {}
    rejected = dict.fromkeys(FRESH_REJECT_REASONS, 0)

    jobs = make_jobs(tasks, params)
    args.out.mkdir(parents=True, exist_ok=True)
    writers = {s: ShardWriter(args.out / s, SHARD_SIZE, WINDOW_BYTES, args.max_chunks) for s in SPLITS}
    counts = {s: {"windows": 0, "by_level": {f"L{i}": 0 for i in range(5)}} for s in SPLITS}
    stats = {k: v for k, v in planned["skipped_selection"].items() if v}
    if planned["skipped_quarantine"]:
        stats["quarantined_group"] = planned["skipped_quarantine"]
    cov = {"windows_by_level": {f"L{i}": 0 for i in range(5)}, "windows_by_lane": {},
           "start_rows_by_length_parcels": {str(n): 0 for n in range(1, 5)}, "randomized_register_counts": {}}
    guard, written = MemoryGuard(args.memory_limit_gb), 0
    results, pool = _imap(run_job, jobs, args.jobs)
    try:
        for n, (part, result) in enumerate((p, r) for job, rs in zip(jobs, results) for p, r in zip(job, rs)):
            written += len(result["records"])
            guard.check(pool, f"build at {written} windows")
            if n % 1000 == 999:
                log(f"build: {n + 1} parts, {written} windows, {time.monotonic() - started:.0f}s, "
                    f"peak {guard.peak / GIB:.1f} GB")
            enc, img = part[0]["encoding"], part[0]["image"]
            if enc["identity"]:
                _bump(identity_windows, enc["encoding_id"], len(result["records"]))
            for eid, seed, lid, split_index in result["fresh_rows"]:  # check uniqueness as they arrive
                where = f"{enc['dir']}/{img['stem']} fresh seed {seed} (encoding_id {eid})"
                if seed in used_seeds or seed in heldout or is_in(dis_seeds, seed):
                    raise FreshEncodingError(f"{where}: seed used twice, held out or used by a --disjoint-from dataset")
                if is_in(forbidden, lid_key(lid)):
                    raise FreshEncodingError(f"{where}: language_id {lid} is an encoding of a --disjoint-from dataset")
                if lid in lids or not lid.startswith(LANGUAGE_PREFIX):
                    raise FreshEncodingError(f"{where}: language_id {lid} used twice or without {LANGUAGE_PREFIX}")
                lids[lid] = eid
                used_seeds.add(seed)
                rows.append((eid, seed, enc["scrambler_level"], enc["level"], enc["randomize"], img["image_id"],
                             lid[len(LANGUAGE_PREFIX):].encode("ascii"), enc["encoding_id"], split_index, 1))
            for reason, k in result["fresh_rejected"].items():
                rejected[reason] += k
            level = f"L{enc['level']}"
            lane = "identity" if enc["identity"] else f"scrambler-l{enc['scrambler_level']}{'-r' * enc['randomize']}"
            for split, record in result["records"]:
                writers[split].add(record)
                counts[split]["windows"] += 1
                counts[split]["by_level"][level] += 1
                cov["windows_by_level"][level] += 1
                _bump(cov["windows_by_lane"], lane)
            for k in range(1, 5):
                cov["start_rows_by_length_parcels"][str(k)] += int(result["lengths"][k])
            if result["register_counts"]:
                cov["randomized_register_counts"].setdefault(enc["dir"], []).extend(result["register_counts"])
            for k, v in result["stats"].items():
                _bump(stats, k, int(v))
    except BaseException:
        if pool is not None:
            pool.terminate()  # do not wait for the rest of a failed build
        raise
    finally:
        _close(pool)
    for writer in writers.values():
        writer.flush()
    cov["randomized_register_counts"] = {d: sorted(set(v)) for d, v in cov["randomized_register_counts"].items()}
    cov["levels_without_windows"] = [k for k, v in cov["windows_by_level"].items() if not v]
    if written != placed:  # capacity was measured with the same rng: never expected
        budget["warnings"].append(f"wrote {written} train+seen windows, planned {placed}")

    for e in planned["encodings"]:
        if e["identity"] and identity_windows.get(e["encoding_id"]):
            rows.append((e["encoding_id"], IDENTITY_SEED, -1, e["level"], False, -1, b"", e["encoding_id"], -1,
                         identity_windows[e["encoding_id"]]))
    rows.sort(key=lambda r: r[0])
    if len({r[0] for r in rows}) != len(rows):
        raise FreshEncodingError("an encoding_id was assigned twice")
    arrays = {name: np.asarray([r[i] for r in rows], dtype=dtype) for i, (name, dtype) in enumerate(COLUMNS.items())}
    write_npz(args.out / ENCODINGS_FILE, arrays)
    ref = {"file": ENCODINGS_FILE, "sha256": hashlib.sha256((args.out / ENCODINGS_FILE).read_bytes()).hexdigest()}
    scrambled = int((arrays["seed"] >= 0).sum())
    a = args
    doc = {
        "format": DATASET_FORMAT, "stage": a.stage,
        "parameters": {
            "window_bytes": WINDOW_BYTES, "align": ALIGN, "max_chunks": a.max_chunks, "min_code_rows": MIN_CODE_ROWS,
            "exclude_origin": sorted(set(a.exclude_origin)), "heldout_seeds": a.heldout_seeds,
            "heldout_projects": a.heldout_projects, "heldout_programs": a.heldout_programs,
            "heldout_programs_tiers": a.heldout_programs_tier_list, "seen_frac": a.seen_frac,
            "split_seed": a.split_seed, "emit": a.emit, "shard_size": SHARD_SIZE, "rng_seed": a.rng_seed,
            "target_windows": a.target_windows, "tier_weights": a.tier_weight_map, "project_cap": a.project_cap,
            "level_weights": a.level_weight_map, "disjoint_encodings_from": [str(d) for d in a.disjoint_encodings_from],
            "heldout_superset_of": [str(d) for d in a.heldout_superset_of], "corpus": str(a.corpus),
            "passes": a.passes, "share_identity": a.share_identity, "fresh_encodings": True,
            "fresh_seed_base": a.fresh_seed_base, "fresh_seed_retries": a.fresh_seed_retries},
        "source": {"index_format": index["format"], "corpus_sha256": index["corpus_sha256"]},
        "record_format": {name: {"dtype": np.dtype(dtype).name, "shape": list(shape)}
                          for name, (dtype, shape) in RECORD_FIELDS(WINDOW_BYTES, a.max_chunks).items()},
        "labels": {"field_type": {str(i): name for i, name in enumerate(FIELD_TYPE_NAMES)},
                   "instr_class": list(CLASS_NAMES), "level": {str(i): f"L{i}" for i in range(5)}},
        "images": [{k: img[k] for k in IMAGE_KEYS} for img in planned["images"]],
        "template_encodings": [{k: v for k, v in e.items() if k != "images"} | {"image_count": len(e["images"])}
                               for e in planned["encodings"]],
        "splits": planned["splits"], "holdout_sets": planned["holdout_sets"],
        "holdout_fingerprint": planned["holdout_fingerprint"],
        "identity_lane_sharing": {"share_identity": a.share_identity,
                                  "in_train_side": any(t["encoding"]["identity"] for t in tasks)},
        "counts": counts, "shards": {s: w.shards for s, w in writers.items()}, "skipped": dict(sorted(stats.items())),
        "dedup": planned["dedup"], "ladder_coverage": {"observed": cov}, "weights": budget["weights"],
        "shortfall": budget["shortfall"], "warnings": budget["warnings"],
        "encodings": {**ref, "rows": len(rows), "sorted_by": "encoding_id", "language_id_prefix": LANGUAGE_PREFIX,
                      "splits_order": list(SPLITS), "columns": {k: {"dtype": v} for k, v in COLUMNS.items()}},
        "train_side": {
            "seeds": {**ref, "column": "seed", "rows": "all", "count": int(len(np.unique(arrays["seed"])))},
            "language_ids": {**ref, "column": "language_id", "rows": "all with a non-empty language_id",
                             "prefix": LANGUAGE_PREFIX, "count": scrambled}},
        "fresh_encodings": {"seed_base": fp["seed_base"], "retries_per_slot": fp["retries"],
                            "encoding_id_base": fp["id_base"], "slots": slots, "windows": scrambled,
                            "rejected_seeds": rejected, "forbidden": {
                                "disjoint_from_language_ids": len(forbidden), "index_language_ids": 0,
                                "heldout_seeds": len(heldout), "disjoint_from_seeds": len(dis_seeds)}}}
    (args.out / "dataset.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    guard.check(None, "end of build", force=True)
    log(f"wrote {written} train+seen windows (placed {placed}, shortfall {budget['shortfall']['total']}) in "
        f"{time.monotonic() - started:.1f}s, peak {guard.peak / GIB:.1f} GB"
        + "".join(f"\nwarning: {w}" for w in budget["warnings"]))
