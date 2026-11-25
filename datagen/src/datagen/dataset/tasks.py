"""Per-task work run in the worker pool: capacity probes, identity tasks, fresh tasks, and the
packing of an image's consecutive jobs into one."""
from __future__ import annotations

import resource
from pathlib import Path
from typing import Any

import numpy as np

from datagen.corpus.labels import OffsetMap
from datagen.corpus.windows import assemble_record
from datagen.scrambler.image import load_code_map

from .fresh import FRESH_PART, plain_code_rows, run_fresh_task
from .sampling import disjoint_rng, task_key, window_sampler, load_image


CAPACITY_KEY_DIR = "capacity"  # task key of the one capacity measurement per image


def probe_image(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Pre-pass: capacity of one image, measured once on its plain code rows (the rows of
    every ordinary encoding) and used for every lane and pass of the image."""
    img, params = job
    root = Path(params["root"])
    data = (root / f"{img['stem']}.bin").read_bytes()
    plain = plain_code_rows(data, load_code_map(root / f"{img['stem']}.ranges.json"))
    sampler = window_sampler(plain, OffsetMap(None, False), img, params)
    windows, _ = sampler.sample_disjoint(disjoint_rng(params, task_key(CAPACITY_KEY_DIR, img["stem"])), None,
                                         params["max_chunks"])
    return {"eligible_bytes": sampler.eligible_bytes, "capacity": len(windows)}


def run_task(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """An identity-lane task (scrambled tasks are fresh, see ``run_fresh_task``)."""
    task, params = job
    enc, img = task["encoding"], task["image"]
    if task.get("count") == 0:  # nothing asked: skip the load
        return {"records": [], "stats": {}, "lengths": [0] * 5, "register_count": None,
                "eligible_bytes": task["eligible_bytes"]}
    loaded = load_image(Path(params["root"]), img["stem"])
    sampler = window_sampler(loaded.labels, loaded.offsets, img, params)
    key = task_key(enc["dir"], img["stem"])
    windows, stats = sampler.sample_disjoint(disjoint_rng(params, key), task["count"], params["max_chunks"])
    if len(loaded.labels.data) < params["window_bytes"]:
        stats = {**stats, "image_too_small": 1}
    split_rng = np.random.default_rng([params["rng_seed"], key, 1])
    meta = {"level": enc["level"], "seed": enc["seed"], "scrambler_level": enc["scrambler_level"],
            "randomize": enc["randomize"], "image_id": img["image_id"], "encoding_id": enc["encoding_id"]}
    out = []
    lengths = np.zeros(5, dtype=np.int64)
    for chunks in windows:
        record = assemble_record(loaded.labels, chunks, max_chunks=params["max_chunks"], meta=meta)
        split = "seen" if split_rng.random() < params["seen_frac"] else "train"
        lengths += np.bincount(record["length"], minlength=5)[:5]
        out.append((split, record))
    return {"records": out, "stats": stats, "lengths": lengths.tolist(), "register_count": None,
            "eligible_bytes": sampler.eligible_bytes}


def run_job(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Build pass: one task (fresh when it has a ``fresh_slot``) plus the worker's peak RSS (KiB).
    A packed job (``(PACKED, [jobs])``) runs its jobs in order and returns ``{"packed": [results]}``."""
    if job[0] == PACKED:
        return {"packed": [run_job(j) for j in job[1]]}
    result = run_fresh_task(job) if "fresh_slot" in job[0] else run_task(job)
    result["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result


PACK_MAX_JOBS = 128  # an image's tasks (identity + passes x 9 lanes) are consecutive; pack them together
PACKED = "packed"  # job[0] of a packed job: (PACKED, [job, ...])


def pack_jobs(jobs: list) -> list:
    """Pack runs of consecutive small jobs into packed jobs of at most FRESH_PART windows, so
    workers are balanced by windows. Unpacking (``unpack_results``) gives back ``jobs`` in order."""
    out: list = []
    run: list = []
    total = 0

    def flush():
        nonlocal run, total
        if len(run) == 1:
            out.append(run[0])
        elif run:
            out.append((PACKED, run))
        run, total = [], 0

    for job in jobs:
        empty = job[0].get("count") == 0  # nothing asked (run_task returns at once)
        if not empty and ("fresh_slot" not in job[0] or (w := _fresh_windows(job)) >= FRESH_PART):
            flush()
            out.append(job)
            continue
        if empty:
            w = 0
        if total + w > FRESH_PART or len(run) >= PACK_MAX_JOBS:
            flush()
        run.append(job)
        total += w
    flush()
    return out


def unpack_results(jobs: list, results):
    """(job, result) pairs in the original job order, with packed jobs and results expanded."""
    for job, result in zip(jobs, results):
        if job[0] == PACKED:
            yield from zip(job[1], result["packed"], strict=True)
        else:
            yield job, result


def job_windows(job: tuple) -> int:
    """Windows a build job will return, for bounding the work in flight."""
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
