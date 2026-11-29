"""Worker jobs: capacity probes, identity tasks, fresh tasks, and packing small consecutive jobs."""
from __future__ import annotations

import resource
from pathlib import Path
from typing import Any

import numpy as np

from datagen.corpus.labels import OffsetMap, load_identity_image
from datagen.corpus.windows import assemble_record
from datagen.scrambler.image import load_code_map

from .common import WINDOW_BYTES
from .fresh import FRESH_PART, disjoint_rng, plain_code_rows, run_fresh_task, task_key, window_sampler

PACKED = "packed"  # job[0] of a packed job: (PACKED, [job, ...])
PACK_MAX_JOBS = 128


def probe_image(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Capacity of one image, measured once on its plain code rows and used for every lane and pass."""
    img, params = job
    root = Path(params["root"])
    data = (root / f"{img['stem']}.bin").read_bytes()
    plain = plain_code_rows(data, load_code_map(root / f"{img['stem']}.ranges.json"))
    sampler = window_sampler(plain, OffsetMap(None, False), img, params)
    rng = disjoint_rng(params, task_key("capacity", img["stem"]))
    windows, _ = sampler.sample_disjoint(rng, None, params["max_chunks"])
    return {"eligible_bytes": sampler.eligible_bytes, "capacity": len(windows)}


def run_identity(task: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """An identity-lane task: ``count`` windows of the image as it is."""
    enc, img = task["encoding"], task["image"]
    if task["count"] == 0:
        return {"records": [], "stats": {}, "lengths": [0] * 5, "eligible_bytes": task["eligible_bytes"]}
    root = Path(params["root"])
    loaded = load_identity_image(root / f"{img['stem']}.bin", root / f"{img['stem']}.ranges.json", bit_labels=True)
    sampler = window_sampler(loaded.labels, loaded.offsets, img, params)
    key = task_key(enc["dir"], img["stem"])
    windows, stats = sampler.sample_disjoint(disjoint_rng(params, key), task["count"], params["max_chunks"])
    if len(loaded.labels.data) < WINDOW_BYTES:
        stats = {**stats, "image_too_small": 1}
    split_rng = np.random.default_rng([params["rng_seed"], key, 1])
    meta = {"level": enc["level"], "seed": enc["seed"], "scrambler_level": enc["scrambler_level"],
            "randomize": enc["randomize"], "image_id": img["image_id"], "encoding_id": enc["encoding_id"]}
    out, lengths = [], np.zeros(5, dtype=np.int64)
    for chunks in windows:
        record = assemble_record(loaded.labels, chunks, max_chunks=params["max_chunks"], meta=meta)
        out.append(("seen" if split_rng.random() < params["seen_frac"] else "train", record))
        lengths += np.bincount(record["length"], minlength=5)[:5]
    return {"records": out, "stats": stats, "lengths": lengths.tolist(), "eligible_bytes": sampler.eligible_bytes}


def run_job(job: tuple) -> dict[str, Any]:
    """One task (fresh when it has a ``fresh_slot``) plus the worker's peak RSS; a packed job runs
    its jobs in order."""
    if job[0] == PACKED:
        return {"packed": [run_job(j) for j in job[1]]}
    result = run_fresh_task(job) if "fresh_slot" in job[0] else run_identity(job[0], job[1])
    result["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result


def split_jobs(tasks: list[dict[str, Any]], params: dict[str, Any]) -> list[tuple]:
    """One job per task; fresh tasks over FRESH_PART windows become parts ``(task, params, (k0, k1))``."""
    jobs = []
    for task in tasks:
        count = task["count"] if "fresh_slot" in task else 0
        if count > FRESH_PART:
            jobs += [(task, params, (k, min(count, k + FRESH_PART))) for k in range(0, count, FRESH_PART)]
        else:
            jobs.append((task, params))
    return jobs


def job_windows(job: tuple) -> int:
    """Windows a job asks for (exact for fresh jobs)."""
    if job[0] == PACKED:
        return sum(job_windows(j) for j in job[1])
    return job[2][1] - job[2][0] if len(job) > 2 else job[0]["count"]


def pack_jobs(jobs: list) -> list:
    """Pack runs of consecutive small fresh (or empty) jobs into packed jobs of at most FRESH_PART
    windows, so workers are balanced by windows; ``unpack_results`` restores the order."""
    out, run, total = [], [], 0

    def flush() -> None:
        if run:
            out.append(run[0] if len(run) == 1 else (PACKED, list(run)))
        run.clear()

    for job in jobs:
        w = job_windows(job)
        if w and ("fresh_slot" not in job[0] or w >= FRESH_PART):  # big or identity: its own job
            flush()
            out.append(job)
            total = 0
            continue
        if total + w > FRESH_PART or len(run) >= PACK_MAX_JOBS:
            flush()
            total = 0
        run.append(job)
        total += w
    flush()
    return out


def unpack_results(jobs: list, results):
    """(job, result) pairs in the original job order."""
    for job, result in zip(jobs, results):
        if job[0] == PACKED:
            yield from zip(job[1], result["packed"], strict=True)
        else:
            yield job, result
