"""Parent side of fresh encodings: seed slots, the uniqueness checks as results arrive, and
``encodings.npz`` plus its part of dataset.json."""
from __future__ import annotations

import argparse
import hashlib
from typing import Any

import numpy as np

from datagen.corpus.windows import write_npz
from datagen.scrambler.mapping import LANGUAGE_PREFIX

from .common import ENCODINGS_FILE, FRESH_REJECT_REASONS, IDENTITY_SEED, SPLITS, FreshEncodingError, UsageError

SEED_SCHEME = (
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
COLUMNS = {  # name: (dtype, meaning)
    "encoding_id": ("int32", "the value records store; rows sorted by it"),
    "seed": ("int32", "scrambler seed; -1 for the identity lane"),
    "scrambler_level": ("int8", "scrambler --level; -1 for the identity lane"),
    "level": ("uint8", "design ladder level 0-4"),
    "randomize": ("bool", "scrambler --randomize"),
    "image_id": ("int32", "the one image this encoding was applied to; -1 for an encoding not tied to one image "
                          "(the identity lane)"),
    "language_id": ("S64", "the 64 hex digits of the language_id after language_id_prefix; empty for the "
                           "identity lane"),
    "template_encoding_id": ("int32", "index into template_encodings: the planned (encoding, image) task whose "
                                      "quota and window positions (ordinary) or train/seen draws this window "
                                      "takes; the identity lane is its own template"),
    "split": ("int8", "index into splits_order of the window's split; -1 for an encoding with several windows "
                      "(the identity lane)"),
    "windows": ("int32", "windows written in this encoding"),
}
ENCODINGS_NOTES = (
    "One row per encoding records use. With --fresh-encodings every scrambled window has its own "
    "encoding (windows = 1), applied to that window's image alone; the identity lane (L0) is one "
    "row as without the flag. template_encodings lists the planned encodings (the scrambled "
    "input's directories) the plan, quotas and positions come from; records never use their ids "
    "except the identity lane's, which keeps its id.")
TRAIN_SIDE_NOTES = ("Every encoding of this dataset is on the train side (its windows are in train or seen); "
                    "--disjoint-from reads the seeds and language_ids from the file.")
SEEN_MEANING = (
    "seen windows are drawn per window (seen_frac) from train-side programs, with the draws the plan "
    "makes without --fresh-encodings. With --fresh-encodings each scrambled window has its own "
    "encoding, so a seen scrambled window's encoding (seed and language_id) appears nowhere in train: "
    "seen measures seen programs under unseen encodings. Identity-lane (L0) seen windows share the one "
    "identity encoding with train, as without the flag.")
TEXTS = {
    "rejected_seeds_notes": ("Seeds tried and rejected over all slots, by reason (see seed_scheme); "
                             "randomized_capacity_0 counts fresh randomized layouts with no window position."),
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
    "seen": SEEN_MEANING,
}


def lid_key(lid: str) -> int:
    """A language_id as a signed 64-bit key; a collision can only refuse an encoding."""
    return int.from_bytes(hashlib.blake2b(lid.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


class SortedInts:
    """A read-only int64 set as one sorted array (8 bytes a value, a Python set ~60)."""
    __slots__ = ("values",)

    def __init__(self, values: Any) -> None:
        self.values = np.unique(np.asarray(values, dtype=np.int64))

    def __contains__(self, x: int) -> bool:
        i = int(np.searchsorted(self.values, x))
        return i < len(self.values) and int(self.values[i]) == x

    def __len__(self) -> int:
        return len(self.values)


def fresh_plan(planned, disjoint_sets: list[dict[str, np.ndarray]], params, args: argparse.Namespace) -> dict:
    """Set ``params["fresh"]`` (read by workers) and return the parent's state."""
    seed_info = planned["splits"]["seeds"]
    heldout = set(seed_info["heldout"]) | {int(s) for s in seed_info.get("listed", [])}
    empty = np.zeros(0, dtype=np.int64)
    seeds = np.concatenate([empty] + [s["all_seeds"] for s in disjoint_sets])
    disjoint_seeds = SortedInts(seeds[seeds != IDENTITY_SEED])
    forbidden = SortedInts(np.concatenate([empty] + [s["all_language_ids"] for s in disjoint_sets]))
    identity_ids = [e["encoding_id"] for e in planned["encodings"] if e["identity"]]
    params["fresh"] = {"seed_base": args.fresh_seed_base, "retries": args.fresh_seed_retries,
                       "id_base": max(identity_ids) + 1, "heldout_seeds": frozenset(heldout),
                       "disjoint_seeds": disjoint_seeds}
    return {"params": params["fresh"], "forbidden_language_ids": forbidden,
            "forbidden_counts": {"disjoint_from_language_ids": len(forbidden), "index_language_ids": 0,
                                 "heldout_seeds": len(heldout), "disjoint_from_seeds": len(disjoint_seeds)},
            "language_ids": {}, "seeds": set(), "rows": [], "identity_windows": {},
            "rejected": dict.fromkeys(FRESH_REJECT_REASONS, 0), "slots": 0}


def assign_fresh_slots(tasks: list[dict[str, Any]], state: dict[str, Any]) -> None:
    """Give every scrambled task with a quota its first window slot (``fresh_slot``)."""
    cursor = 0
    for task in tasks:
        if not task["encoding"]["identity"] and task["count"] > 0:
            task["fresh_slot"] = cursor
            cursor += task["count"]
    state["slots"] = cursor
    fp, top = state["params"], np.iinfo(np.int32).max
    if fp["seed_base"] + cursor * fp["retries"] > top or fp["id_base"] + cursor > top:
        raise UsageError(f"--seed-base {fp['seed_base']}: {cursor} window slots x {fp['retries']} seeds "
                         "do not fit the int32 seed and encoding_id fields")


def record_fresh_result(state: dict[str, Any], task: dict[str, Any], result: dict[str, Any]) -> None:
    """Check a task's fresh encodings as they arrive: no seed or language_id twice, none forbidden."""
    enc, img = task["encoding"], task["image"]
    if "fresh_rows" not in result:  # identity lane, or a scrambled task asked for nothing
        if enc["identity"]:
            eid = enc["encoding_id"]
            state["identity_windows"][eid] = state["identity_windows"].get(eid, 0) + len(result["records"])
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
                              lid[len(LANGUAGE_PREFIX):].encode("ascii"), enc["encoding_id"], split_index, 1))
    for reason, n in result["fresh_rejected"].items():
        state["rejected"][reason] += n


def _write_table(state, planned, path) -> dict[str, np.ndarray]:
    rows = list(state["rows"])
    for e in planned["encodings"]:
        windows = state["identity_windows"].get(e["encoding_id"], 0)
        if e["identity"] and windows:
            rows.append((e["encoding_id"], IDENTITY_SEED, -1, e["level"], False, -1, b"", e["encoding_id"], -1, windows))
    rows.sort(key=lambda r: r[0])
    if len({r[0] for r in rows}) != len(rows):
        raise FreshEncodingError("an encoding_id was assigned twice")
    order = ("encoding_id", "seed", "scrambler_level", "level", "randomize", "image_id", "language_id",
             "template_encoding_id", "split", "windows")  # the tuple order of state["rows"]
    arrays = {name: np.asarray([r[i] for r in rows], dtype=COLUMNS[name][0]) for i, name in enumerate(order)}
    write_npz(path, arrays)
    return arrays


def finish_fresh(state, document: dict[str, Any], planned, args: argparse.Namespace) -> None:
    """Write ``encodings.npz`` and give ``document`` its fresh-encodings shape."""
    path = args.out / ENCODINGS_FILE
    arrays = _write_table(state, planned, path)
    file_ref = {"file": ENCODINGS_FILE, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    fp, scrambled = state["params"], int((arrays["seed"] >= 0).sum())
    document["parameters"].update(fresh_encodings=True, fresh_seed_base=fp["seed_base"],
                                  fresh_seed_retries=fp["retries"])
    document["template_encodings"] = document["encodings"]
    document["encodings"] = {
        **file_ref, "rows": len(arrays["seed"]), "sorted_by": "encoding_id", "language_id_prefix": LANGUAGE_PREFIX,
        "splits_order": list(SPLITS), "notes": ENCODINGS_NOTES,
        "columns": {name: {"dtype": dtype, "meaning": meaning} for name, (dtype, meaning) in COLUMNS.items()}}
    document["train_side"] = {
        "seeds": {**file_ref, "column": "seed", "rows": "all", "count": int(len(np.unique(arrays["seed"])))},
        "language_ids": {**file_ref, "column": "language_id", "rows": "all with a non-empty language_id",
                         "prefix": LANGUAGE_PREFIX, "count": scrambled},
        "notes": TRAIN_SIDE_NOTES}
    document["splits"]["seen_meaning"] = SEEN_MEANING
    document["fresh_encodings"] = {
        "seed_base": fp["seed_base"], "retries_per_slot": fp["retries"], "encoding_id_base": fp["id_base"],
        "slots": state["slots"], "windows": scrambled, "seed_scheme": SEED_SCHEME,
        "rejected_seeds": dict(state["rejected"]), "forbidden": state["forbidden_counts"], **TEXTS}
