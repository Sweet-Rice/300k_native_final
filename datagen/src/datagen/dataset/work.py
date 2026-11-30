"""Worker side: capacity probes and task parts. Every scrambled window gets its own fresh encoding:
window slot s tries seeds seed_base + s * retries + r and keeps the first usable one."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from datagen.corpus.labels import CodeRows, OffsetMap, label_transformed_image, load_identity_image
from datagen.corpus.windows import Chunk, WindowSampler, assemble_record
from datagen.scrambler import analyze_image, build_mapping, language_id, transform_image
from datagen.scrambler import backend as scrambler_backend
from datagen.scrambler.image import CodeMap, load_code_map

from .cli import ALIGN, FRESH_REJECT_REASONS, MIN_CODE_ROWS, SPLITS, WINDOW_BYTES, FreshEncodingError

FRESH_PART, PACK_MAX_PARTS = 256, 128  # most windows per part / per job, most parts per job
_SOURCES: dict[str, tuple[bytes, Any, Any]] = {}  # the last 2 source images of this worker


def is_in(sorted_values: np.ndarray, x: int) -> bool:
    i = int(np.searchsorted(sorted_values, x))
    return i < len(sorted_values) and int(sorted_values[i]) == x


def task_key(enc_dir: str, stem: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{enc_dir}\0{stem}".encode()).digest()[:8], "little")


def _rng(params, key: int, *more) -> np.random.Generator:
    return np.random.default_rng([params["rng_seed"], key, *more])


def _sampler(labels, offsets: OffsetMap, img, params) -> WindowSampler:
    origin = [(r["start"], r["end"]) for r in img["regions"] if r.get("origin") in params["exclude_origin"]]
    return WindowSampler(labels, excluded=offsets.map_ranges(img["excluded_ranges"]),
                         origin_excluded=offsets.map_ranges(origin), window_bytes=WINDOW_BYTES, align=ALIGN,
                         min_code_frac=MIN_CODE_ROWS,
                         labeled_excluded={k: offsets.map_ranges(v) for k, v in img["plan_excluded"].items()})


def _plain_sampler(data: bytes, code_map, img, params) -> WindowSampler:
    """Sampler on the code rows shared by every offset-preserving encoding of an image."""
    rows, native = (len(data) + 1) // 2, scrambler_backend.engine()
    code_rows = np.empty(rows, dtype=bool)
    if native is None or not native.code_rows(code_map.code_ranges, code_rows):
        mark = np.zeros(rows + 1, dtype=np.int64)
        for start, end in code_map.code_ranges:
            mark[start // 2] += 1
            mark[end // 2] -= 1
        code_rows = np.cumsum(mark[:-1]) > 0
    return _sampler(CodeRows(bytes(data), code_rows), OffsetMap(None, False), img, params)


def probe_image(job) -> dict[str, Any]:
    """Capacity of one image on its plain code rows (used for every lane and pass)."""
    img, params = job
    root = Path(params["root"])
    sampler = _plain_sampler((root / f"{img['stem']}.bin").read_bytes(),
                             load_code_map(root / f"{img['stem']}.ranges.json"), img, params)
    windows, _ = sampler.sample_disjoint(_rng(params, task_key("capacity", img["stem"]), 2), None, params["max_chunks"])
    return {"eligible_bytes": sampler.eligible_bytes, "capacity": len(windows)}


def _source(root: Path, img) -> tuple[bytes, Any, Any]:
    """Bytes, code map and analysis of one corpus image (cached per worker)."""
    stem = img["stem"]
    if stem not in _SOURCES:
        data = (root / f"{stem}.bin").read_bytes()
        if hashlib.sha256(data).hexdigest() != img["sha256"]:
            raise ValueError(f"image {stem}: the .bin does not match the index sha256")
        code_map = load_code_map(root / f"{stem}.ranges.json")
        while len(_SOURCES) >= 2:
            _SOURCES.pop(next(iter(_SOURCES)))
        _SOURCES[stem] = (data, code_map, analyze_image(data, code_map, level=0))
    return _SOURCES[stem]


def _window_only(mapping, source, chunks, spans):
    """An ordinary encoding applied to one window only: each chunk widened to whole instructions,
    the pieces joined, transformed and labeled (equal to cutting the transformed image, since
    ordinary geometry rewrites in place). Returns the labels and the chunks in the small image."""
    data, code_map, _ = source
    starts, ends = spans
    pieces, ranges, moved, base = [], [], [], 0
    for chunk in chunks:
        a, b = chunk.offset, chunk.offset + chunk.size
        i = int(np.searchsorted(starts, a, side="right")) - 1
        if i >= 0 and ends[i] > a:
            a = int(starts[i])
        j = int(np.searchsorted(starts, b - 1, side="right")) - 1
        if j >= 0 and ends[j] > b:
            b = int(ends[j])
        ranges += [(base + max(lo, a) - a, base + min(hi, b) - a) for lo, hi in code_map.code_ranges
                   if max(lo, a) < min(hi, b)]
        pieces.append(data[a:b])
        moved.append(Chunk(base + chunk.offset - a, chunk.size))
        base += b - a
    result = transform_image(b"".join(pieces), mapping, CodeMap(code_ranges=tuple(ranges),
                                                                  base_address=code_map.base_address))
    return label_transformed_image(result.data, mapping, result.image).labels, moved


def _fresh_window(slot, enc, img, source, params, key, chunks, spans, rejected) -> tuple:
    """(seed, mapping, labels, chunks, source chunks) under the first usable seed of ``slot``."""
    fp, level, randomize = params["fresh"], enc["scrambler_level"], enc["randomize"]
    mine = dict.fromkeys(FRESH_REJECT_REASONS, 0)
    for r in range(fp["retries"]):
        seed = fp["seed_base"] + slot * fp["retries"] + r
        reason = ("heldout_seed" if seed in fp["heldout_seeds"] else
                  "disjoint_from_seed" if is_in(fp["disjoint_seeds"], seed) else None)
        if reason is None:
            mapping = build_mapping(seed, level=level, randomize=randomize,
                                    used_registers=tuple(sorted(set(source[2].used_registers))))
            if level == 1 and mapping.parcel_endian != "big":
                reason = "level1_little_endian"
            elif not randomize:
                got = (seed, mapping, *_window_only(mapping, source, chunks, spans), chunks)
            else:  # a randomized encoding of the whole image and one window in it
                try:
                    result = transform_image(source[0], mapping, source[1], analysis=source[2])
                except ValueError:
                    reason = "randomized_transform_error"
                else:
                    loaded = label_transformed_image(result.data, mapping, result.image)
                    sampler = _sampler(loaded.labels, loaded.offsets, img, params)
                    windows, _ = sampler.sample_disjoint(_rng(params, key, 3, seed), 1, params["max_chunks"])
                    reason = None if windows else "randomized_capacity_0"
                    got = (seed, mapping, loaded.labels, windows[0] if windows else None, ())
            if reason is None:
                for k, n in mine.items():
                    rejected[k] += n
                return got
        mine[reason] += 1
    raise FreshEncodingError(f"{enc['dir']}/{img['stem']} window slot {slot}: all {fp['retries']} seeds rejected "
                             f"({', '.join(f'{k} {v}' for k, v in mine.items() if v)})")


def run_part(part) -> dict[str, Any]:
    """Windows [k0, k1) of a task. Identity: the image as it is. Scrambled: each window in a fresh
    encoding; ordinary lanes sample positions on the plain code rows, randomized ones per encoding."""
    task, params, (k0, k1) = part
    enc, img, mc = task["encoding"], task["image"], params["max_chunks"]
    key, root = task_key(enc["dir"], img["stem"]), Path(params["root"])
    split_rng, lengths, registers = _rng(params, key, 1), np.zeros(5, dtype=np.int64), set()
    res = {"records": [], "stats": {}, "fresh_rows": [], "fresh_rejected": dict.fromkeys(FRESH_REJECT_REASONS, 0)}

    def emit(labels, chunks, seed, eid, source_chunks=()) -> str:
        nonlocal lengths
        record = assemble_record(labels, chunks, max_chunks=mc, meta={
            "level": enc["level"], "seed": seed, "scrambler_level": enc["scrambler_level"],
            "randomize": enc["randomize"], "image_id": img["image_id"], "encoding_id": eid})
        for i, chunk in enumerate(source_chunks):  # window-only: whole-image offsets
            record["offset"][i] = chunk.offset
        split = task.get("split") or ("seen" if split_rng.random() < params["seen_frac"] else "train")
        lengths += np.bincount(record["length"], minlength=5)[:5]
        res["records"].append((split, record))
        return split

    if task["count"] and enc["identity"]:
        loaded = load_identity_image(root / f"{img['stem']}.bin", root / f"{img['stem']}.ranges.json", bit_labels=True)
        windows, res["stats"] = _sampler(loaded.labels, loaded.offsets, img, params).sample_disjoint(
            _rng(params, key, 2), task["count"], mc)
        if len(loaded.labels.data) < WINDOW_BYTES:
            res["stats"] = {**res["stats"], "image_too_small": 1}
        for chunks in windows:
            emit(loaded.labels, chunks, enc["seed"], enc["encoding_id"])
    elif task["count"]:
        source = _source(root, img)
        positions, spans = [None] * task["count"], None
        if not enc["randomize"]:
            positions, stats = _plain_sampler(source[0], source[1], img, params).sample_disjoint(
                _rng(params, key, 2), task["count"], mc)
            res["stats"] = {} if k0 else stats  # per-task figures come from the first part only
            if positions:
                offsets, lens = source[2].__dict__["_native"].spans()
                starts = np.frombuffer(offsets, dtype=np.int64)
                order = np.argsort(starts, kind="stable")
                spans = starts[order], (starts + np.frombuffer(lens, dtype=np.int64))[order]
        stop = min(k1, len(positions))  # fewer positions than count: a part beyond them writes nothing
        for _ in range(min(k0, stop)):  # replay the train/seen draws of the earlier parts
            split_rng.random()
        for k in range(k0, stop):
            slot = task["fresh_slot"] + k
            seed, mapping, labels, chunks, source_chunks = _fresh_window(
                slot, enc, img, source, params, key, positions[k], spans, res["fresh_rejected"])
            eid = params["fresh"]["id_base"] + slot
            split = emit(labels, chunks, seed, eid, source_chunks)
            res["fresh_rows"].append((eid, seed, language_id(mapping), SPLITS.index(split)))
            if mapping.randomize:
                registers.add(len(mapping.registers))
    return {**res, "lengths": lengths.tolist(), "register_counts": sorted(registers)}


def part_windows(part) -> int:
    return part[2][1] - part[2][0]


def make_jobs(tasks, params) -> list[list]:
    """Jobs as lists of parts (task, params, (k0, k1)): fresh tasks over FRESH_PART windows are split;
    runs of small fresh or empty parts are packed up to FRESH_PART windows to balance the workers."""
    jobs, total = [], None  # total: windows of the last job while it can take more parts
    for task in tasks:
        n = task["count"]
        split = "fresh_slot" in task and n > FRESH_PART
        for k in range(0, n, FRESH_PART) if split else [0]:
            part = (task, params, (k, min(n, k + FRESH_PART) if split else n))
            w = part_windows(part)
            if w and ("fresh_slot" not in task or w >= FRESH_PART):  # big or identity: its own job
                jobs.append([part])
                total = None
            elif total is None or total + w > FRESH_PART or len(jobs[-1]) >= PACK_MAX_PARTS:
                jobs.append([part])
                total = w
            else:
                jobs[-1].append(part)
                total += w
    return jobs


def run_job(job: list) -> list:
    return [run_part(part) for part in job]
