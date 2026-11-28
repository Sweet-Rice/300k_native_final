"""Fresh encodings: every scrambled window in its own new encoding (seed from its slot,
``FRESH_SEED_SCHEME``), the seed/language_id rules, and the encodings table."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from datagen.corpus.labels import CodeRows, LoadedImage, OffsetMap, label_transformed_image
from datagen.corpus.windows import Chunk, assemble_record, write_npz
from datagen.scrambler import analyze_image, build_mapping, language_id, transform_image
from datagen.scrambler import backend as scrambler_backend
from datagen.scrambler.image import CodeMap, load_code_map
from datagen.scrambler.mapping import LANGUAGE_PREFIX

from .common import ENCODINGS_FILE, FRESH_REJECT_REASONS, FreshEncodingError, SPLITS, UsageError
from .plan import IDENTITY_SEED
from .sampling import disjoint_rng, task_key, window_sampler


_SOURCES: dict[str, tuple[bytes, Any, Any]] = {}  # per process: stem -> (bytes, code map, analysis)
SOURCE_CACHE = 2  # source images kept per process (a task's windows share one image)
FRESH_PART = int(os.environ.get("AD_FRESH_PART", "256"))  # most windows per build job (larger tasks are split)


def fresh_source(root: Path, img: dict[str, Any]) -> tuple[bytes, Any, Any]:
    """Source bytes, code map and analysis of one corpus image (cached per process)."""
    stem = img["stem"]
    hit = _SOURCES.get(stem)
    if hit is not None:
        return hit
    bin_path = root / f"{stem}.bin"
    try:
        data = bin_path.read_bytes()
        code_map = load_code_map(root / f"{stem}.ranges.json")
    except (OSError, ValueError) as exc:
        raise ValueError(f"image {stem}: cannot read the source image for fresh encodings: {exc}") from exc
    if img.get("sha256") and hashlib.sha256(data).hexdigest() != img["sha256"]:
        raise ValueError(f"image {stem}: {bin_path} does not match the index sha256")
    try:
        analysis = analyze_image(data, code_map, level=0)  # level-independent
    except (ValueError, TypeError) as exc:
        raise ValueError(f"image {stem}: {exc}") from exc
    while len(_SOURCES) >= SOURCE_CACHE:
        _SOURCES.pop(next(iter(_SOURCES)))
    _SOURCES[stem] = (data, code_map, analysis)
    return _SOURCES[stem]


def plain_code_rows(data: bytes, code_map: Any) -> CodeRows:
    """Code rows of any ordinary (offset-preserving) encoding of an image: its code ranges' rows."""
    rows = (len(data) + 1) // 2
    native = scrambler_backend.engine()
    if native is not None:  # the same row loop in C++, or None: the loop below runs
        code_rows = np.empty(rows, dtype=bool)
        if native.code_rows(code_map.code_ranges, code_rows):
            return CodeRows(bytes(data), code_rows)
        scrambler_backend.note_fallback()
    mark = np.zeros(rows + 1, dtype=np.int64)
    for start, end in code_map.code_ranges:
        mark[start // 2] += 1
        mark[end // 2] -= 1
    return CodeRows(bytes(data), np.cumsum(mark[:-1]) > 0)


def encoding_mapping(seed: int, level: int, randomize: bool, used_registers: Any) -> Any:
    """A fresh encoding of one image (a randomized one selects registers from ``used_registers``)."""
    return build_mapping(seed, level=level, randomize=randomize, used_registers=tuple(sorted(set(used_registers))))


def transform(stem: str, data: bytes, code_map: Any, mapping: Any, analysis: Any = None) -> Any:
    """``transform_image`` of one image under ``mapping``, naming the image when it fails."""
    try:
        return transform_image(data, mapping, code_map, analysis=analysis)
    except ValueError as exc:
        raise ValueError(f"image {stem} ({stem}): {exc}") from exc


def fresh_scramble(seed: int, level: int, randomize: bool, stem: str, source: tuple[bytes, Any, Any], *,
                   bit_labels: bool = True, mapping: Any = None) -> tuple[Any, LoadedImage]:
    """One whole image under one fresh encoding, in memory: (mapping, labels)."""
    data, code_map, analysis = source
    if mapping is None:
        mapping = encoding_mapping(seed, level, randomize, analysis.used_registers)
    result = transform(stem, data, code_map, mapping, analysis=analysis)
    return mapping, label_transformed_image(result.data, mapping, result.image, bit_labels=bit_labels)


def instruction_spans(analysis: Any) -> tuple[np.ndarray, np.ndarray]:
    """Offsets and end offsets of a source image's instructions, sorted by offset."""
    handle = analysis.__dict__.get("_native") if scrambler_backend.engine() is not None else None
    if handle is not None:  # the native analysis' offsets and lengths, without instruction objects
        offsets, lengths = handle.spans()
        starts = np.frombuffer(offsets, dtype=np.int64)
        ends = starts + np.frombuffer(lengths, dtype=np.int64)
    else:
        insts = analysis.instructions
        starts = np.fromiter((i.offset for i in insts), dtype=np.int64, count=len(insts))
        ends = starts + np.fromiter((i.length for i in insts), dtype=np.int64, count=len(insts))
    order = np.argsort(starts, kind="stable")
    return starts[order], ends[order]


def window_only_scramble(mapping: Any, stem: str, source: tuple[bytes, Any, Any], chunks: Sequence[Any],
                         spans: tuple[np.ndarray, np.ndarray]) -> tuple[LoadedImage, list[Any]]:
    """An ordinary (offset-preserving) encoding applied to one window's bytes only.

    Each chunk is widened to whole instructions and the pieces are concatenated into a small
    image (code ranges clipped to the pieces) that is transformed and labeled like a whole image.
    Returns its labels and the chunks re-addressed inside it. Ordinary geometry rewrites each
    instruction in place, so this equals cutting the window from the whole transformed image.
    """
    data, code_map, _ = source
    starts, ends = spans
    pieces, ranges, moved = [], [], []
    base = 0
    for chunk in chunks:
        a, b = chunk.offset, chunk.offset + chunk.size
        i = int(np.searchsorted(starts, a, side="right")) - 1
        if i >= 0 and ends[i] > a:
            a = int(starts[i])
        j = int(np.searchsorted(starts, b - 1, side="right")) - 1
        if j >= 0 and ends[j] > b:
            b = int(ends[j])
        for lo, hi in code_map.code_ranges:
            lo, hi = max(lo, a), min(hi, b)
            if lo < hi:
                ranges.append((base + lo - a, base + hi - a))
        pieces.append(data[a:b])
        moved.append(Chunk(base + chunk.offset - a, chunk.size))
        base += b - a
    small_map = CodeMap(code_ranges=tuple(ranges), base_address=code_map.base_address)
    result = transform(stem, b"".join(pieces), small_map, mapping)
    return label_transformed_image(result.data, mapping, result.image), moved


def fresh_rng(params: dict[str, Any], key: int, seed: int) -> np.random.Generator:
    """Window position of a randomized fresh encoding: the task's key plus the fresh seed."""
    return np.random.default_rng([params["rng_seed"], key, 3, seed])


def fresh_window(slot: int, enc: dict[str, Any], img: dict[str, Any], source: tuple[bytes, Any, Any],
                 params: dict[str, Any], key: int, plain_rows: CodeRows | None, *,
                 window_only: tuple[Sequence[Any], tuple[np.ndarray, np.ndarray]] | None = None
                 ) -> dict[str, Any]:
    """The first usable seed of window slot ``slot`` and the image under it.

    Seeds ``base + slot * retries + r`` are tried in order (see FRESH_SEED_SCHEME for the
    rejections); FreshEncodingError when every seed of the slot is rejected.
    """
    fp = params["fresh"]
    level, randomize = enc["scrambler_level"], enc["randomize"]
    rejected = {reason: 0 for reason in FRESH_REJECT_REASONS}
    retries = fp["retries"]
    for r in range(retries):
        seed = fp["seed_base"] + slot * retries + r
        if seed in fp["heldout_seeds"]:
            rejected["heldout_seed"] += 1
            continue
        if seed in fp["disjoint_seeds"]:
            rejected["disjoint_from_seed"] += 1
            continue
        mapping = encoding_mapping(seed, level, randomize, source[2].used_registers)
        if level == 1 and mapping.parcel_endian != "big":
            rejected["level1_little_endian"] += 1
            continue
        if window_only is not None and not randomize:
            loaded, moved = window_only_scramble(mapping, img["stem"], source, *window_only)
            return {"seed": seed, "mapping": mapping, "loaded": loaded, "chunks": moved,
                    "rejected": rejected, "source_chunks": window_only[0]}
        try:
            _, loaded = fresh_scramble(seed, level, randomize, img["stem"], source, mapping=mapping)
        except ValueError:
            if not randomize:
                raise
            rejected["randomized_transform_error"] += 1
            continue
        if not randomize:
            if (len(loaded.labels.data) != len(plain_rows.data)
                    or not np.array_equal(loaded.labels.code_rows, plain_rows.code_rows)):
                raise ValueError(f"image {img['stem']} seed {seed}: ordinary encoding moved code rows")
            return {"seed": seed, "mapping": mapping, "loaded": loaded, "chunks": None, "rejected": rejected}
        sampler = window_sampler(loaded.labels, loaded.offsets, img, params)
        windows, _ = sampler.sample_disjoint(fresh_rng(params, key, seed), 1, params["max_chunks"])
        if not windows:
            rejected["randomized_capacity_0"] += 1
            continue
        return {"seed": seed, "mapping": mapping, "loaded": loaded, "chunks": windows[0], "rejected": rejected}
    raise FreshEncodingError(f"{enc['dir']}/{img['stem']} window slot {slot}: all {retries} seeds rejected "
                             f"({', '.join(f'{k} {v}' for k, v in rejected.items() if v)})")


def run_fresh_task(job: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """A scrambled task: ``count`` windows, each in its own fresh encoding.

    Ordinary lane: window positions are sampled on the plain code rows (ordinary geometry keeps
    offsets); window k is cut from the image under slot ``fresh_slot + k``'s encoding.
    Randomized lane: window k is sampled (``fresh_rng``) in the layout of slot k's encoding.
    """
    task, params = job[0], job[1]
    part = job[2] if len(job) > 2 else (0, task["count"])  # windows [k0, k1) of the task
    enc, img = task["encoding"], task["image"]
    fp = params["fresh"]
    source = fresh_source(Path(params["root"]), img)
    key = task_key(enc["dir"], img["stem"])
    split_rng = np.random.default_rng([params["rng_seed"], key, 1])
    plain_rows = None
    stats: dict[str, int] = {}
    if enc["randomize"]:
        positions: list[Any] = [None] * task["count"]
        eligible = task["eligible_bytes"]
    else:
        plain_rows = plain_code_rows(source[0], source[1])
        sampler = window_sampler(plain_rows, OffsetMap(None, False), img, params)
        positions, stats = sampler.sample_disjoint(disjoint_rng(params, key), task["count"], params["max_chunks"])
        eligible = sampler.eligible_bytes
    out, rows, registers = [], [], []
    rejected = {reason: 0 for reason in FRESH_REJECT_REASONS}
    lengths = np.zeros(5, dtype=np.int64)
    spans = None
    if fp.get("window_only") and not enc["randomize"] and positions:
        spans = instruction_spans(source[2])
    # positions may hold fewer than count windows; a part beyond them writes nothing
    stop = min(part[1], len(positions))
    for _ in range(min(part[0], stop)):  # the train/seen draws of the windows before this part
        split_rng.random()
    for k in range(part[0], stop):
        chunks = positions[k]
        slot = task["fresh_slot"] + k
        got = fresh_window(slot, enc, img, source, params, key, plain_rows,
                           window_only=(chunks, spans) if spans is not None else None)
        for reason, n in got["rejected"].items():
            rejected[reason] += n
        mapping = got["mapping"]
        encoding_id = fp["id_base"] + slot
        meta = {"level": enc["level"], "seed": got["seed"], "scrambler_level": enc["scrambler_level"],
                "randomize": enc["randomize"], "image_id": img["image_id"], "encoding_id": encoding_id}
        record = assemble_record(got["loaded"].labels, got["chunks"] or chunks, max_chunks=params["max_chunks"],
                                 meta=meta)
        if "source_chunks" in got:  # window-only: offsets are those in the whole image
            for index, chunk in enumerate(got["source_chunks"]):
                record["offset"][index] = chunk.offset
        draw = split_rng.random()
        split = "seen" if draw < params["seen_frac"] else "train"
        lengths += np.bincount(record["length"], minlength=5)[:5]
        out.append((split, record))
        lid = language_id(mapping)
        rows.append((encoding_id, got["seed"], lid, SPLITS.index(split)))
        if mapping.randomize:
            registers.append(len(mapping.registers))
    if part[0] > 0:  # per-task figures are reported by the task's first part only
        stats, eligible = {}, 0
    return {"records": out, "stats": stats, "lengths": lengths.tolist(), "register_count": None,
            "register_counts": sorted(set(registers)), "eligible_bytes": eligible, "fresh_rows": rows,
            "fresh_rejected": rejected}


FRESH_SEED_SCHEME = (
    "Window slots are numbered 0, 1, ... over the scrambled train-side tasks in plan order (the "
    "order records are written), each task taking `count` consecutive slots, so a slot depends "
    "on the plan only (not on --jobs or scheduling). Slot s owns the seeds seed_base + s * "
    "retries + r for r = 0 .. retries - 1 and uses the first one not rejected; its encoding_id is "
    "encoding_id_base + s. A seed is rejected when it is a held-out seed (every seed the "
    "--heldout-seeds list names, in the input or not), a seed of any encoding a --disjoint-from "
    "dataset lists, a scrambler-level-1 seed whose parcel order is little-endian (so scrambler "
    "level 1 keeps meaning big-endian parcels; the little-endian ones equal level 0 of the same "
    "seed), or, for a randomized template, a seed whose layout the image cannot be transformed "
    "into or that leaves no window position. Slots own disjoint seed ranges, so no seed is used "
    "twice (not even at two levels). A slot whose seeds are all rejected fails the build.")


def lid_key(lid: str) -> int:
    """A language_id as a signed 64-bit key (blake2b); a key collision can only refuse an encoding."""
    return int.from_bytes(hashlib.blake2b(lid.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


class SortedInts:
    """A read-only set of int64 values held as one sorted numpy array (8 bytes a value, where a
    Python set of ints costs about 60): ``x in s`` and ``len(s)``."""
    __slots__ = ("values",)

    def __init__(self, values: Any) -> None:
        self.values = np.unique(np.asarray(values, dtype=np.int64))

    def __contains__(self, x: int) -> bool:
        i = int(np.searchsorted(self.values, x))
        return i < len(self.values) and int(self.values[i]) == x

    def __len__(self) -> int:
        return len(self.values)


def compact_encoding_sets(sets: dict[str, set]) -> dict[str, np.ndarray]:
    """``all_seeds`` and ``all_language_ids`` of ``dataset_encoding_sets`` as int64 arrays
    (language_ids as ``lid_key``), so the sets can be freed."""
    return {"all_seeds": np.fromiter(sets["all_seeds"], dtype=np.int64, count=len(sets["all_seeds"])),
            "all_language_ids": np.fromiter((lid_key(x) for x in sets["all_language_ids"]), dtype=np.int64,
                                            count=len(sets["all_language_ids"]))}


def fresh_plan(planned: dict[str, Any], disjoint_sets: list[dict[str, set]],
               params: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Fresh-encoding parameters (``params["fresh"]``, read by the workers) and the parent's state."""
    seed_info = planned["splits"]["seeds"]
    heldout = set(seed_info["heldout"]) | {int(s) for s in seed_info.get("listed", [])}
    empty = np.zeros(0, dtype=np.int64)
    seeds = np.concatenate([empty] + [s["all_seeds"] for s in disjoint_sets])
    disjoint_seeds = SortedInts(seeds[seeds != IDENTITY_SEED])
    forbidden = SortedInts(np.concatenate([empty] + [s["all_language_ids"] for s in disjoint_sets]))
    identity_ids = [e["encoding_id"] for e in planned["encodings"] if e["identity"]]
    params["fresh"] = {"seed_base": args.fresh_seed_base, "retries": args.fresh_seed_retries,
                       "id_base": max(identity_ids) + 1 if identity_ids else 0,
                       "heldout_seeds": frozenset(heldout), "disjoint_seeds": disjoint_seeds,
                       # AD_FRESH_WINDOW_ONLY=1: ordinary encodings scramble the window's bytes only
                       "window_only": os.environ.get("AD_FRESH_WINDOW_ONLY") == "1"}
    return {"params": params["fresh"], "forbidden_language_ids": forbidden,
            "forbidden_counts": {"disjoint_from_language_ids": len(forbidden), "index_language_ids": 0,
                                 "heldout_seeds": len(heldout), "disjoint_from_seeds": len(disjoint_seeds)},
            "language_ids": {}, "seeds": set(), "rows": [], "identity_windows": {},
            "rejected": {reason: 0 for reason in FRESH_REJECT_REASONS}, "slots": 0}


def assign_fresh_slots(jobs: list[tuple[dict[str, Any], dict[str, Any]]], state: dict[str, Any]) -> None:
    """Give every scrambled train-side task with a quota its first window slot (``fresh_slot``)."""
    cursor = 0
    for task, _ in jobs:
        if task["split"] is None and not task["encoding"]["identity"] and task.get("count", 0) > 0:
            task["fresh_slot"] = cursor
            cursor += task["count"]
    state["slots"] = cursor
    fp = state["params"]
    if fp["seed_base"] + cursor * fp["retries"] > np.iinfo(np.int32).max or fp["id_base"] + cursor > np.iinfo(np.int32).max:
        raise UsageError(f"--fresh-seed-base {fp['seed_base']}: {cursor} window slots x {fp['retries']} seeds "
                         "do not fit the int32 seed and encoding_id fields")


def record_fresh_result(state: dict[str, Any], task: dict[str, Any], result: dict[str, Any]) -> None:
    """Check a task's fresh encodings as they arrive: no seed or language_id twice, none forbidden."""
    enc, img = task["encoding"], task["image"]
    if "fresh_rows" not in result:
        if enc["identity"]:
            eid = enc["encoding_id"]
            state["identity_windows"][eid] = state["identity_windows"].get(eid, 0) + len(result["records"])
        elif result["records"]:
            raise FreshEncodingError(f"{enc['dir']}/{img['stem']}: scrambled windows written in the template encoding")
        return
    fp = state["params"]
    for eid, seed, lid, split_index in result["fresh_rows"]:
        where = f"{enc['dir']}/{img['stem']} fresh seed {seed} (encoding_id {eid})"
        if seed in state["seeds"] or seed in fp["heldout_seeds"] or seed in fp["disjoint_seeds"]:
            raise FreshEncodingError(f"{where}: seed used twice, held out or used by a --disjoint-from dataset")
        if lid_key(lid) in state["forbidden_language_ids"]:
            raise FreshEncodingError(f"{where}: language_id {lid} is an encoding of a --disjoint-from dataset")
        if lid in state["language_ids"]:
            raise FreshEncodingError(f"{where}: language_id {lid} equals that of encoding_id "
                                     f"{state['language_ids'][lid]}")
        if not lid.startswith(LANGUAGE_PREFIX):
            raise FreshEncodingError(f"{where}: language_id {lid} lacks the prefix {LANGUAGE_PREFIX}")
        state["language_ids"][lid] = eid
        state["seeds"].add(seed)
        state["rows"].append((eid, seed, enc["scrambler_level"], enc["level"], enc["randomize"], img["image_id"],
                              lid[len(LANGUAGE_PREFIX):], enc["encoding_id"], split_index, 1))
    for reason, n in result["fresh_rejected"].items():
        state["rejected"][reason] += n


ENCODING_COLUMNS = {
    "encoding_id": ("int32", "the value records store; rows sorted by it"),
    "seed": ("int32", "scrambler seed; -1 for the identity lane"),
    "scrambler_level": ("int8", "scrambler --level; -1 for the identity lane"),
    "level": ("uint8", "design ladder level 0-4"),
    "randomize": ("bool", "scrambler --randomize"),
    "image_id": ("int32", "the one image this encoding was applied to; -1 for an encoding not tied to one image "
                          "(the identity lane)"),
    "language_id": ("S64", "the 64 hex digits of the language_id after language_id_prefix; empty for the "
                           "identity lane"),
    "windows": ("int32", "windows written in this encoding"),
    "template_encoding_id": ("int32", "index into template_encodings: the planned (encoding, image) task whose "
                                      "quota and window positions (ordinary) or train/seen draws this window "
                                      "takes; the identity lane is its own template"),
    "split": ("int8", "index into splits_order of the window's split; -1 for an encoding with several windows "
                      "(the identity lane)"),
}


def finish_fresh(state: dict[str, Any], document: dict[str, Any], planned: dict[str, Any],
                 args: argparse.Namespace) -> None:
    """Write ``encodings.npz`` and turn ``document`` into the fresh-encodings shape."""
    rows = list(state["rows"])  # (id, seed, scrambler level, level, randomize, image, language, template, split, windows)
    for e in planned["encodings"]:
        windows = state["identity_windows"].get(e["encoding_id"], 0)
        if e["identity"] and windows:
            rows.append((e["encoding_id"], IDENTITY_SEED, -1, e["level"], False, -1, "", e["encoding_id"], -1, windows))
    rows.sort(key=lambda r: r[0])
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids):
        raise FreshEncodingError("an encoding_id was assigned twice")
    arrays = {
        "encoding_id": np.asarray(ids, dtype=np.int32),
        "seed": np.asarray([r[1] for r in rows], dtype=np.int32),
        "scrambler_level": np.asarray([r[2] for r in rows], dtype=np.int8),
        "level": np.asarray([r[3] for r in rows], dtype=np.uint8),
        "randomize": np.asarray([r[4] for r in rows], dtype=np.bool_),
        "image_id": np.asarray([r[5] for r in rows], dtype=np.int32),
        "language_id": np.asarray([r[6].encode("ascii") for r in rows], dtype="S64"),
        "template_encoding_id": np.asarray([r[7] for r in rows], dtype=np.int32),
        "split": np.asarray([r[8] for r in rows], dtype=np.int8),
        "windows": np.asarray([r[9] for r in rows], dtype=np.int32),
    }
    path = args.out / ENCODINGS_FILE
    write_npz(path, arrays)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    fp = state["params"]
    scrambled_rows = arrays["seed"] >= 0
    document["parameters"].update({"fresh_encodings": True, "fresh_seed_base": fp["seed_base"],
                                   "fresh_seed_retries": fp["retries"]})
    document["template_encodings"] = document["encodings"]
    file_ref = {"file": ENCODINGS_FILE, "sha256": sha}
    document["encodings"] = {
        **file_ref, "rows": len(rows), "sorted_by": "encoding_id", "language_id_prefix": LANGUAGE_PREFIX,
        "splits_order": list(SPLITS),
        "columns": {name: {"dtype": dtype, "meaning": meaning} for name, (dtype, meaning) in ENCODING_COLUMNS.items()},
        "notes": ("One row per encoding records use. With --fresh-encodings every scrambled window has its own "
                  "encoding (windows = 1), applied to that window's image alone; the identity lane (L0) is one "
                  "row as without the flag. template_encodings lists the planned encodings (the scrambled "
                  "input's directories) the plan, quotas and positions come from; records never use their ids "
                  "except the identity lane's, which keeps its id."),
    }
    document["train_side"] = {
        "seeds": {**file_ref, "column": "seed", "rows": "all", "count": int(len(np.unique(arrays["seed"])))},
        "language_ids": {**file_ref, "column": "language_id", "rows": "all with a non-empty language_id",
                         "prefix": LANGUAGE_PREFIX, "count": int(scrambled_rows.sum())},
        "notes": ("Every encoding of this dataset is on the train side (its windows are in train or seen); "
                  "--disjoint-from reads the seeds and language_ids from the file."),
    }
    seen_meaning = (
        "seen windows are drawn per window (seen_frac) from train-side programs, with the draws the plan "
        "makes without --fresh-encodings. With --fresh-encodings each scrambled window has its own "
        "encoding, so a seen scrambled window's encoding (seed and language_id) appears nowhere in train: "
        "seen measures seen programs under unseen encodings. Identity-lane (L0) seen windows share the one "
        "identity encoding with train, as without the flag.")
    document["splits"]["seen_meaning"] = seen_meaning
    document["fresh_encodings"] = {
        "seed_base": fp["seed_base"], "retries_per_slot": fp["retries"], "encoding_id_base": fp["id_base"],
        "slots": state["slots"], "windows": int(scrambled_rows.sum()), "seed_scheme": FRESH_SEED_SCHEME,
        "rejected_seeds": dict(state["rejected"]),
        "rejected_seeds_notes": ("Seeds tried and rejected over all slots, by reason (see seed_scheme); "
                                 "randomized_capacity_0 counts fresh randomized layouts with no window position."),
        "forbidden": state["forbidden_counts"],
        "uniqueness": ("Checked as windows are written (and again by --verify): every scrambled window's "
                       "language_id differs from every other window's, from every language_id any "
                       "--disjoint-from dataset lists (all its encodings, held-out ones included) and from every "
                       "encoding of the scrambled input; no fresh seed is a held-out seed or a seed of a "
                       "--disjoint-from dataset; no seed is used twice. A violation fails the build (exit 3)."),
        "positions": ("Ordinary template (encoding e, image i, q windows): the q window positions and train/seen "
                      "draws are exactly those of (e, i) without the flag (ordinary geometry keeps offsets); "
                      "window k is cut from image i under slot k's fresh encoding. Randomized template: q fresh "
                      "randomized encodings of image i alone (registers from that image's used registers), one "
                      "window each, sampled by sample_disjoint in its own layout with rng default_rng([rng_seed, "
                      "task key, 3, fresh seed]); train/seen draws as for (e, i)."),
        "scrambling": ("Through scramble_corpus.py (encoding_mapping + transform_one = scramble_image), in memory; "
                       "scramble_corpus.py --seeds SEED --levels LEVEL --randomize on|off --images STEM writes the "
                       "same bytes and mapping. Labels are built from the mapping object and transform result "
                       "(labels.label_transformed_image), which equals loading the written mapping."),
        "seen": seen_meaning,
    }
