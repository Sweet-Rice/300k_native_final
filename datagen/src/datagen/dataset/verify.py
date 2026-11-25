"""``--verify``: every record checked against its image, encoding and labels, in parallel slices;
fresh-encoding table and overlap checks."""
from __future__ import annotations

import functools
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Any

import numpy as np

from datagen.corpus.labels import LoadedImage
from datagen.corpus.windows import load_shard, verify_record
from datagen.scrambler import language_id

from .common import ENCODINGS_FILE, SPLITS
from .fresh import fresh_scramble, fresh_source
from .plan import dataset_encoding_sets, load_encoding_table
from .sampling import load_image


VERIFY_ERROR_LIMIT = 200  # verify stops after the record that takes the error list past this
VERIFY_SLICE_RECORDS = 256  # records per parallel verify task (cut at (encoding, image) run boundaries)


class RecordVerifier:
    """Per-record checks of one dataset; holds the decoded dataset.json and an image cache."""

    def __init__(self, out: Path, root: Path):
        self.out = out
        self.root = root
        self.document = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
        params = self.document["parameters"]
        self.window_bytes, self.align, self.max_chunks = params["window_bytes"], params["align"], params["max_chunks"]
        self.table = load_encoding_table(out, self.document)
        self.encodings = self.document["template_encodings"]
        self.images = self.document["images"]
        self.held_seeds = set(self.document["splits"]["seeds"]["heldout"])
        splits = self.document["splits"]
        self.held_groups = set(splits["groups"]["heldout"]) | set(splits.get("projects", {}).get("heldout_groups", []))
        self.held_projects = set(splits.get("projects", {}).get("heldout", []))
        self.quarantined = {q["group"] for q in splits.get("quarantined", [])}
        self.resolve = functools.lru_cache(maxsize=8)(self._load)

    def encoding(self, encoding_id: int) -> dict[str, Any]:
        """The ``encodings.npz`` row of a record (an identity row resolves to its template)."""
        ids = self.table["encoding_id"]
        i = int(np.searchsorted(ids, encoding_id))
        if i >= len(ids) or int(ids[i]) != encoding_id:
            raise KeyError(f"encoding_id {encoding_id} is not in {ENCODINGS_FILE}")
        template = self.encodings[int(self.table["template_encoding_id"][i])]
        if int(self.table["seed"][i]) < 0:
            return template
        seed, level = int(self.table["seed"][i]), int(self.table["scrambler_level"][i])
        randomize = bool(self.table["randomize"][i])
        return {"fresh": True, "identity": False, "encoding_id": encoding_id, "seed": seed,
                "scrambler_level": level, "randomize": randomize, "level": int(self.table["level"][i]),
                "image_id": int(self.table["image_id"][i]),
                "language_id": self.document["encodings"]["language_id_prefix"] + self.table["language_id"][i].decode(),
                "split": int(self.table["split"][i]), "template": template,
                "dir": f"fresh s{seed}-l{level}{'-r' if randomize else ''} (template {template['dir']})"}

    def _load(self, encoding_id: int, image_id: int) -> LoadedImage:
        # verify_record reads the image bytes, row cover and codec, never the per-bit label arrays.
        enc = self.encoding(encoding_id)
        img = self.images[image_id]
        if not enc.get("fresh"):
            return load_image(self.root, img["stem"], bit_labels=False)
        # A fresh encoding is derived again from its recorded seed, level, randomize and image.
        source = fresh_source(self.root, img)
        mapping, loaded = fresh_scramble(enc["seed"], enc["scrambler_level"], enc["randomize"], img["stem"],
                                         source, bit_labels=False)
        lid = language_id(mapping)
        if lid != enc["language_id"]:
            raise ValueError(f"fresh seed {enc['seed']}: derived language_id {lid} != "
                             f"{ENCODINGS_FILE} {enc['language_id']}")
        if enc["scrambler_level"] == 1 and mapping.parcel_endian != "big":
            raise ValueError(f"fresh seed {enc['seed']}: scrambler level 1 with little-endian parcels")
        return loaded

    def check_slice(self, task: tuple[str, str, int, int | None]):
        """``(split, shard name, first, end or None)`` -> (shard record count, lazy per-record errors)."""
        split, name, first, end = task
        shard = load_shard(self.out / split / name)
        n = len(shard["bytes"])
        stop = n if end is None else min(end, n)
        return n, (self.check_record(split, name, i, {k: v[i] for k, v in shard.items()})
                   for i in range(first, stop))

    def check_record(self, split: str, name: str, i: int, record: dict[str, np.ndarray]) -> list[str]:
        errors: list[str] = []
        try:
            enc = self.encoding(int(record["encoding_id"]))
        except KeyError as exc:
            return [f"{split}/{name}[{i}]: {exc.args[0]}"]
        img = self.images[int(record["image_id"])]
        if enc.get("fresh"):
            if enc["image_id"] != img["image_id"]:
                errors.append(f"{split}/{name}[{i}]: image_id {img['image_id']} but fresh encoding "
                              f"{enc['encoding_id']} is of image {enc['image_id']}")
            if SPLITS[enc["split"]] != split:
                errors.append(f"{split}/{name}[{i}]: {ENCODINGS_FILE} puts encoding {enc['encoding_id']} in "
                              f"{SPLITS[enc['split']]}")
        seed_out = not enc["identity"] and enc["seed"] in self.held_seeds
        group_out = img["group"] in self.held_groups
        want = ("heldout_both" if seed_out and group_out else "heldout_encodings" if seed_out
                else "heldout_programs" if group_out else None)
        if (want or "train") != split and not (want is None and split == "seen"):
            errors.append(f"{split}/{name}[{i}]: seed/group assignment says {want or 'train/seen'}")
        if img["group"] in self.quarantined:
            errors.append(f"{split}/{name}[{i}]: group {img['group']} is quarantined")
        if split in ("train", "seen") and img.get("project") in self.held_projects:
            errors.append(f"{split}/{name}[{i}]: project {img['project']} is held out")
        try:
            loaded = self.resolve(int(record["encoding_id"]), int(record["image_id"]))
        except ValueError as exc:
            errors.append(f"{split}/{name}[{i}]: cannot load image: {exc}")
            return errors
        for msg in verify_record(record, window_bytes=self.window_bytes, align=self.align,
                                 max_chunks=self.max_chunks, encoding_meta=enc, image=loaded):
            errors.append(f"{split}/{name}[{i}] ({enc['dir']}/{img['stem']}): {msg}")
        return errors


def _slices(path: Path) -> list[tuple[int, int | None]]:
    """Cut one shard into record ranges of about VERIFY_SLICE_RECORDS at (encoding, image) changes,
    so each image is loaded by one worker; an unreadable shard is one range (its worker raises)."""
    try:
        with np.load(path, allow_pickle=False) as z:
            pairs = np.stack([z["encoding_id"], z["image_id"]], axis=1)
    except Exception:  # any read error is raised again by the worker that loads the shard
        return [(0, None)]
    n = len(pairs)
    starts = [0] + [int(i) for i in np.flatnonzero((pairs[1:] != pairs[:-1]).any(axis=1)) + 1] + [n]
    ranges: list[tuple[int, int | None]] = []
    first = 0
    for a, b in zip(starts, starts[1:]):
        if a > first and b - first > VERIFY_SLICE_RECORDS:
            ranges.append((first, a))
            first = a
        while b - first > VERIFY_SLICE_RECORDS:
            ranges.append((first, first + VERIFY_SLICE_RECORDS))
            first += VERIFY_SLICE_RECORDS
    ranges.append((first, None))
    return ranges


_VERIFIER: RecordVerifier | None = None  # per worker process, set by _verify_init


def _verify_init(verifier: RecordVerifier) -> None:
    global _VERIFIER
    _VERIFIER = verifier  # inherited through fork, not pickled; each worker fills its own cache


def _verify_slice(task: tuple[str, str, int, int | None]) -> tuple[int, list[list[str]]]:
    n, records = _VERIFIER.check_slice(task)
    return n, list(records)


def verify(out: Path, root: Path, jobs: int = 1) -> list[str]:
    """Verify every shard listed in ``out/dataset.json``; return error messages (empty = pass).
    The parallel run collects results in shard and record order, as the serial one."""
    verifier = RecordVerifier(out, root)
    document = verifier.document
    shard_size = document["parameters"]["shard_size"]
    listed = {split: document["shards"].get(split, []) for split in SPLITS}
    # Record ranges of each listed shard, in replay order; serially a shard is one range.
    ranges = {(split, index): _slices(out / split / name) if jobs > 1 else [(0, None)]
              for split in SPLITS for index, name in enumerate(listed[split])}
    tasks = [(split, name, first, end) for split in SPLITS for index, name in enumerate(listed[split])
             for first, end in ranges[split, index]]
    if jobs > 1:
        pool = multiprocessing.get_context("fork").Pool(jobs, initializer=_verify_init,
                                                        initargs=(verifier,))
        results = pool.imap(_verify_slice, tasks, chunksize=1)
    else:
        pool = None
        results = map(verifier.check_slice, tasks)
    try:
        errors: list[str] = []
        for split in SPLITS:
            present = sorted(p.name for p in (out / split).glob("shard-*.npz")) if (out / split).is_dir() else []
            if present != sorted(listed[split]):
                errors.append(f"{split}: shards on disk {present} != dataset.json {listed[split]}")
            seen_count = 0
            for index, name in enumerate(listed[split]):
                for part in range(len(ranges[split, index])):
                    n, records = next(results)
                    if part == 0:
                        if n > shard_size:
                            errors.append(f"{split}/{name}: {n} records > shard_size")
                        seen_count += n
                    for messages in records:
                        errors.extend(messages)
                        if len(errors) > VERIFY_ERROR_LIMIT:
                            return errors
            if seen_count != document["counts"][split]["windows"]:
                errors.append(f"{split}: {seen_count} records != dataset.json count "
                              f"{document['counts'][split]['windows']}")
        errors.extend(fresh_table_errors(out, document, verifier.table)[:VERIFY_ERROR_LIMIT + 1 - len(errors)])
        errors.extend(overlap_errors(out, document, VERIFY_ERROR_LIMIT + 1 - len(errors)))
        return errors
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()


def fresh_table_errors(out: Path, document: dict[str, Any], table: dict[str, np.ndarray]) -> list[str]:
    """Checks of ``encodings.npz``: rows sorted and unique, ``windows`` matching the records, and
    every fresh row's seed (in its slot's range, not held out or used elsewhere) and language_id unique."""
    errors: list[str] = []
    spec, fresh = document["encodings"], document["fresh_encodings"]
    path = out / spec["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec.get("sha256"):
        errors.append(f"{spec['file']}: sha256 differs from dataset.json")
    ids = table["encoding_id"].astype(np.int64)
    if len(ids) != spec["rows"] or (np.diff(ids) <= 0).any():
        errors.append(f"{spec['file']}: {len(ids)} rows (dataset.json {spec['rows']}), encoding_id not strictly increasing")
        return errors
    used: dict[int, int] = {}
    for split in SPLITS:
        for name in document["shards"].get(split, []):
            try:
                with np.load(out / split / name, allow_pickle=False) as z:
                    values, counts = np.unique(z["encoding_id"], return_counts=True)
            except Exception:  # reported by the record pass
                continue
            for v, c in zip(values.tolist(), counts.tolist()):
                used[v] = used.get(v, 0) + c
    have = dict(zip(ids.tolist(), table["windows"].tolist()))
    for eid in sorted(set(used) | set(have)):
        if used.get(eid, 0) != have.get(eid, 0):
            errors.append(f"encoding_id {eid}: {used.get(eid, 0)} records, {ENCODINGS_FILE} says {have.get(eid, 0)}")
    rows = table["seed"] >= 0
    seeds, lids = table["seed"][rows].astype(np.int64), table["language_id"][rows]
    if (table["windows"][rows] != 1).any():
        errors.append("a fresh encoding has more than one window")
    if len(np.unique(seeds)) != len(seeds):
        errors.append("a fresh seed is used by more than one encoding")
    if (lids == b"").any() or len(np.unique(lids)) != len(lids):
        errors.append("fresh language_ids are missing or not distinct")
    slot = ids[rows] - fresh["encoding_id_base"]
    low = fresh["seed_base"] + slot * fresh["retries_per_slot"]
    bad = np.flatnonzero((slot < 0) | (seeds < low) | (seeds >= low + fresh["retries_per_slot"]))
    for k in bad[:20].tolist():
        errors.append(f"encoding_id {int(ids[rows][k])}: seed {int(seeds[k])} outside its slot's seed range")
    seed_info = document["splits"]["seeds"]
    heldout = set(seed_info["heldout"]) | {int(s) for s in seed_info.get("listed", [])}
    clash = sorted(set(seeds.tolist()) & heldout)
    if clash:
        errors.append(f"fresh seeds {clash[:5]} are held out")
    prefix = spec["language_id_prefix"]
    mine = {prefix + lid.decode("ascii") for lid in lids.tolist()}
    others = []
    for d in document["parameters"].get("disjoint_from", []) + document["parameters"].get("disjoint_encodings_from", []):
        try:
            other = json.loads((Path(d) / "dataset.json").read_text(encoding="utf-8"))
            sets = dataset_encoding_sets(Path(d), other)
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"--disjoint-from {d}: cannot re-check fresh encodings against it: {exc}")
            continue
        others.append((f"--disjoint-from {d}", sets["all_seeds"], sets["all_language_ids"]))
    for who, their_seeds, their_lids in others:
        shared_seeds = sorted(set(seeds.tolist()) & their_seeds)
        shared_lids = sorted(mine & their_lids)
        if shared_seeds:
            errors.append(f"fresh seeds {shared_seeds[:5]} are used by {who}")
        if shared_lids:
            errors.append(f"fresh language_ids {shared_lids[:3]} are listed by {who}")
    return errors


def _overlap_keys(document: dict[str, Any], table: dict[str, np.ndarray], enc: np.ndarray):
    """Overlap key per record and a namer: an ordinary window counts under its template (its
    positions come from the template task), a randomized one under its own encoding."""
    templates = document["template_encodings"]
    rows = np.clip(np.searchsorted(table["encoding_id"], enc), 0, len(table["encoding_id"]) - 1)
    own = table["randomize"][rows] & (table["seed"][rows] >= 0)
    key = np.where(own, len(templates) + enc, table["template_encoding_id"][rows].astype(np.int64))
    return key, lambda k: (templates[k]["dir"] if k < len(templates) else f"fresh encoding_id {k - len(templates)}")


def overlap_errors(out: Path, document: dict[str, Any], limit: int) -> list[str]:
    """No byte of an (encoding, image) may be in two windows: chunks become intervals keyed by
    (``_overlap_keys``, image_id); sorted by start within a key, an overlap is a start below the previous end."""
    table = load_encoding_table(out, document)
    namer = None
    keys, starts, ends, where = [], [], [], []
    for split in SPLITS:
        for name in document["shards"].get(split, []):
            try:
                with np.load(out / split / name, allow_pickle=False) as z:
                    offset, chunk_id = z["offset"], z["chunk_id"].astype(np.int64)
                    enc, img = z["encoding_id"].astype(np.int64), z["image_id"].astype(np.int64)
            except Exception:  # unreadable shards are reported by the record pass
                continue
            enc, namer = _overlap_keys(document, table, enc)
            k = offset.shape[1]
            sizes = np.stack([(chunk_id == c).sum(axis=1) * 2 for c in range(k)], axis=1)
            valid = offset >= 0
            rec = np.broadcast_to(np.arange(len(offset))[:, None], offset.shape)
            keys.append(((enc << 32) | img)[:, None].repeat(k, axis=1)[valid])
            starts.append(offset[valid])
            ends.append(offset[valid] + sizes[valid])
            where.extend(f"{split}/{name}[{i}]" for i in rec[valid].tolist())
    if not keys:
        return []
    keys, starts, ends = np.concatenate(keys), np.concatenate(starts), np.concatenate(ends)
    order = np.lexsort((starts, keys))
    keys, starts, ends = keys[order], starts[order], ends[order]
    bad = np.flatnonzero((keys[1:] == keys[:-1]) & (starts[1:] < ends[:-1]))
    errors = []
    for i in bad[:max(limit, 0)].tolist():
        enc_id, img_id = int(keys[i]) >> 32, int(keys[i]) & 0xFFFFFFFF
        errors.append(f"{where[order[i]]} and {where[order[i + 1]]}: windows of encoding "
                      f"{namer(enc_id)} image {document['images'][img_id]['stem']} "
                      f"overlap ([{starts[i]}, {ends[i]}) and [{starts[i + 1]}, {ends[i + 1]}))")
    return errors
