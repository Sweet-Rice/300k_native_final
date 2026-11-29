"""Worker side of fresh encodings: every scrambled window in its own new encoding (seed from
its slot, see encodings.SEED_SCHEME), plus the per-image window sampling shared with tasks."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from datagen.corpus.labels import CodeRows, OffsetMap, label_transformed_image
from datagen.corpus.windows import Chunk, WindowSampler, assemble_record
from datagen.scrambler import analyze_image, build_mapping, language_id, transform_image
from datagen.scrambler import backend as scrambler_backend
from datagen.scrambler.image import CodeMap, load_code_map

from .common import ALIGN, FRESH_REJECT_REASONS, MIN_CODE_ROWS, SPLITS, WINDOW_BYTES, FreshEncodingError

FRESH_PART = 256  # most windows per build job (larger tasks are split into parts)
SOURCE_CACHE = 2  # source images kept per worker
_SOURCES: dict[str, tuple[bytes, Any, Any]] = {}


def task_key(enc_dir: str, stem: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{enc_dir}\0{stem}".encode()).digest()[:8], "little")


def disjoint_rng(params: dict[str, Any], key: int) -> np.random.Generator:
    return np.random.default_rng([params["rng_seed"], key, 2])


def window_sampler(labels: Any, offsets: OffsetMap, img: dict[str, Any], params: dict[str, Any]) -> WindowSampler:
    """The sampler of one image in one encoding (source intervals mapped through ``offsets``)."""
    origin = [(r["start"], r["end"]) for r in img["regions"] if r.get("origin") in params["exclude_origin"]]
    planned = {k: offsets.map_ranges(v) for k, v in img.get("plan_excluded", {}).items()}
    return WindowSampler(labels, excluded=offsets.map_ranges(img["excluded_ranges"]),
                         origin_excluded=offsets.map_ranges(origin), window_bytes=WINDOW_BYTES, align=ALIGN,
                         min_code_frac=MIN_CODE_ROWS, labeled_excluded=planned)


def fresh_source(root: Path, img: dict[str, Any]) -> tuple[bytes, Any, Any]:
    """Bytes, code map and analysis of one corpus image (cached per worker)."""
    stem = img["stem"]
    if stem not in _SOURCES:
        data = (root / f"{stem}.bin").read_bytes()
        if hashlib.sha256(data).hexdigest() != img["sha256"]:
            raise ValueError(f"image {stem}: the .bin does not match the index sha256")
        code_map = load_code_map(root / f"{stem}.ranges.json")
        while len(_SOURCES) >= SOURCE_CACHE:
            _SOURCES.pop(next(iter(_SOURCES)))
        _SOURCES[stem] = (data, code_map, analyze_image(data, code_map, level=0))
    return _SOURCES[stem]


def plain_code_rows(data: bytes, code_map: Any) -> CodeRows:
    """Code rows of any ordinary (offset-preserving) encoding of an image."""
    rows = (len(data) + 1) // 2
    native = scrambler_backend.engine()
    if native is not None:
        code_rows = np.empty(rows, dtype=bool)
        if native.code_rows(code_map.code_ranges, code_rows):
            return CodeRows(bytes(data), code_rows)
        scrambler_backend.note_fallback()
    mark = np.zeros(rows + 1, dtype=np.int64)
    for start, end in code_map.code_ranges:
        mark[start // 2] += 1
        mark[end // 2] -= 1
    return CodeRows(bytes(data), np.cumsum(mark[:-1]) > 0)


def instruction_spans(analysis: Any) -> tuple[np.ndarray, np.ndarray]:
    """Start and end offsets of an image's instructions, sorted by start."""
    handle = analysis.__dict__.get("_native") if scrambler_backend.engine() is not None else None
    if handle is not None:
        offsets, lengths = handle.spans()
        starts = np.frombuffer(offsets, dtype=np.int64)
        ends = starts + np.frombuffer(lengths, dtype=np.int64)
    else:
        starts = np.array([i.offset for i in analysis.instructions], dtype=np.int64)
        ends = starts + np.array([i.length for i in analysis.instructions], dtype=np.int64)
    order = np.argsort(starts, kind="stable")
    return starts[order], ends[order]


def window_only_scramble(mapping, source, chunks: Sequence[Any], spans) -> tuple[Any, list[Any]]:
    """An ordinary encoding applied to one window's bytes only: each chunk widened to whole
    instructions, the pieces joined into a small image, transformed and labeled. Ordinary
    geometry rewrites instructions in place, so this equals cutting the whole transformed image.
    Returns the labels and the chunks re-addressed in the small image."""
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
    small = CodeMap(code_ranges=tuple(ranges), base_address=code_map.base_address)
    result = transform_image(b"".join(pieces), mapping, small)
    return label_transformed_image(result.data, mapping, result.image), moved


def _try_randomized(mapping, img, source, params, key: int, seed: int):
    """A randomized fresh encoding of the whole image and one window in it, or a reject reason."""
    data, code_map, analysis = source
    try:
        result = transform_image(data, mapping, code_map, analysis=analysis)
    except ValueError:
        return "randomized_transform_error", None, None
    loaded = label_transformed_image(result.data, mapping, result.image)
    sampler = window_sampler(loaded.labels, loaded.offsets, img, params)
    rng = np.random.default_rng([params["rng_seed"], key, 3, seed])
    windows, _ = sampler.sample_disjoint(rng, 1, params["max_chunks"])
    return (None, loaded, windows[0]) if windows else ("randomized_capacity_0", None, None)


def fresh_window(slot: int, enc, img, source, params, key: int, chunks, spans) -> dict[str, Any]:
    """The first usable seed of window slot ``slot`` and the window under it; FreshEncodingError
    when every seed of the slot is rejected."""
    fp = params["fresh"]
    level, randomize = enc["scrambler_level"], enc["randomize"]
    rejected = dict.fromkeys(FRESH_REJECT_REASONS, 0)
    for r in range(fp["retries"]):
        seed = fp["seed_base"] + slot * fp["retries"] + r
        reason = ("heldout_seed" if seed in fp["heldout_seeds"] else
                  "disjoint_from_seed" if seed in fp["disjoint_seeds"] else None)
        if reason is None:
            mapping = build_mapping(seed, level=level, randomize=randomize,
                                    used_registers=tuple(sorted(set(source[2].used_registers))))
            if level == 1 and mapping.parcel_endian != "big":
                reason = "level1_little_endian"
            elif not randomize:
                loaded, moved = window_only_scramble(mapping, source, chunks, spans)
                return {"seed": seed, "mapping": mapping, "loaded": loaded, "chunks": moved,
                        "source_chunks": chunks, "rejected": rejected}
            else:
                reason, loaded, window = _try_randomized(mapping, img, source, params, key, seed)
                if reason is None:
                    return {"seed": seed, "mapping": mapping, "loaded": loaded, "chunks": window,
                            "rejected": rejected}
        rejected[reason] += 1
    raise FreshEncodingError(f"{enc['dir']}/{img['stem']} window slot {slot}: all {fp['retries']} seeds rejected "
                             f"({', '.join(f'{k} {v}' for k, v in rejected.items() if v)})")


def run_fresh_task(job: tuple) -> dict[str, Any]:
    """A scrambled task's windows ``[k0, k1)``, each in its own fresh encoding. Ordinary lanes
    sample positions on the plain code rows; randomized lanes sample in each encoding's layout."""
    task, params = job[0], job[1]
    k0, k1 = job[2] if len(job) > 2 else (0, task["count"])
    enc, img = task["encoding"], task["image"]
    source = fresh_source(Path(params["root"]), img)
    key = task_key(enc["dir"], img["stem"])
    split_rng = np.random.default_rng([params["rng_seed"], key, 1])
    stats: dict[str, int] = {}
    if enc["randomize"]:
        positions, eligible, spans = [None] * task["count"], task["eligible_bytes"], None
    else:
        sampler = window_sampler(plain_code_rows(source[0], source[1]), OffsetMap(None, False), img, params)
        positions, stats = sampler.sample_disjoint(disjoint_rng(params, key), task["count"], params["max_chunks"])
        eligible = sampler.eligible_bytes
        spans = instruction_spans(source[2]) if positions else None
    stop = min(k1, len(positions))  # fewer positions than count: a part beyond them writes nothing
    for _ in range(min(k0, stop)):  # replay the train/seen draws of the earlier parts
        split_rng.random()
    out, rows, registers = [], [], set()
    rejected = dict.fromkeys(FRESH_REJECT_REASONS, 0)
    lengths = np.zeros(5, dtype=np.int64)
    for k in range(k0, stop):
        slot = task["fresh_slot"] + k
        got = fresh_window(slot, enc, img, source, params, key, positions[k], spans)
        for reason, n in got["rejected"].items():
            rejected[reason] += n
        eid = params["fresh"]["id_base"] + slot
        meta = {"level": enc["level"], "seed": got["seed"], "scrambler_level": enc["scrambler_level"],
                "randomize": enc["randomize"], "image_id": img["image_id"], "encoding_id": eid}
        record = assemble_record(got["loaded"].labels, got["chunks"], max_chunks=params["max_chunks"], meta=meta)
        for i, chunk in enumerate(got.get("source_chunks", ())):  # window-only: whole-image offsets
            record["offset"][i] = chunk.offset
        split = "seen" if split_rng.random() < params["seen_frac"] else "train"
        lengths += np.bincount(record["length"], minlength=5)[:5]
        out.append((split, record))
        rows.append((eid, got["seed"], language_id(got["mapping"]), SPLITS.index(split)))
        if got["mapping"].randomize:
            registers.add(len(got["mapping"].registers))
    if k0 > 0:  # per-task figures come from the first part only
        stats, eligible = {}, 0
    return {"records": out, "stats": stats, "lengths": lengths.tolist(), "register_counts": sorted(registers),
            "eligible_bytes": eligible, "fresh_rows": rows, "fresh_rejected": rejected}
