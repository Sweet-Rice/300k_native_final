"""Planning: corpus index, hold-outs (seeds, projects, program groups), linkage, dedup and the
task list of identity + virtual-template lanes."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Any

import numpy as np

from datagen.corpus.labels import merge_intervals

from .common import IDENTITY_DIR, INDEX_FORMAT, UNTIERED, UsageError

VIRTUAL_SEED_BASE = 2_140_000_000  # virtual template seed of pass p (never scrambled)
CORPUS_LANES = ((0, False), (1, False), (1, True), (2, False), (2, True), (3, False), (3, True),
                (4, False), (4, True))  # (scrambler level, randomize)
DEDUP_ROLES = ("common", "nolibc")  # sources linked into every program of a project
IMAGE_KEYS = ("group", "project", "program", "tier", "lane", "compiler", "profile", "isa", "opt", "randomize_ok")

SPLITS_RULE = (
    "heldout_both = held-out seed and group; heldout_encodings = held-out seed; "
    "heldout_programs = held-out group; otherwise train, except a seen_frac share of "
    "windows drawn per window into seen. A held-out seed is held out at every "
    "scrambler level and randomize setting. A group is held out when drawn or listed by "
    "--heldout-programs (with its linked component) or when its project is held out. "
    "Quarantined groups get no windows.")
IDENTITY_NOTE = ("Seed null (L0, real RV32IMC) is not an encoding hold-out: its windows go to "
                 "train/seen, or heldout_programs when the image's group is held out.")
LINKAGE_RULE = (
    "groups link through shared program_related tags (program-level tags); a group whose images "
    "lack that key links through its related tags unless the tag is on every group of a project "
    "with two or more groups (taken as a project-level tag); --heldout-programs holds out whole "
    "linked components")
DEDUP_NOTES = (
    "Source-image bytes, summed over images (every ISA, opt level and lane) of groups that "
    "are not quarantined. dedup_cross_project: regions of a source file (sha256) found in "
    "several projects, excluded outside its owner (a held-out project if any has it, else "
    "a purposeful one, else the first in sorted order). dedup_common: regions of common/"
    "nolibc sources outside the one group per project that keeps them (the first group, "
    "sorted, that is neither held out nor quarantined). eligible_region_bytes: regions "
    "whose origin is not excluded. A window is skipped when more than ORIGIN_MAX_SHARE of "
    "its code rows lie in excluded-origin or deduplicated regions; never deduplicated "
    "across opt levels, ISAs, compilers or profiles of one program.")


def _read_image(path: str) -> dict[str, Any]:
    """One corpus image: its sidecar's corpus fields, sha256 and size."""
    data = Path(path).read_bytes()
    meta = json.loads(Path(path).with_suffix(".ranges.json").read_text(encoding="utf-8"))["corpus"]
    img = {k: meta[k] for k in IMAGE_KEYS}
    img.update(stem=Path(path).stem, sha256=hashlib.sha256(data).hexdigest(), size=len(data),
               excluded_ranges=[list(r) for r in meta["excluded_ranges"]], regions=meta["regions"],
               related=sorted(set(meta["related"])), program_related=sorted(set(meta["program_related"] or [])),
               sources=[{"sha256": s["sha256"], "role": s["role"]} for s in meta["sources"]])
    return img


def corpus_index(corpus: Path, passes: int, jobs: int) -> dict[str, Any]:
    """Images (sorted by stem) and encodings (sorted by dir): the identity lane per pass plus, per
    pass, one virtual template per scrambler lane. Plain lanes drop nolibc twins of hosted images;
    randomized lanes hold the randomize_ok images."""
    bins = sorted(str(p) for p in corpus.glob("*.bin")) if corpus.is_dir() else []
    if not bins:
        raise UsageError(f"--corpus {corpus}: no .bin images")
    with multiprocessing.get_context("fork").Pool(min(jobs, 8)) as pool:
        images = sorted(pool.map(_read_image, bins, chunksize=64), key=lambda img: img["stem"])
    for i, img in enumerate(images):
        img["image_id"] = i
    twin_key = lambda img: (img["group"], img["isa"], img["opt"], img["profile"])  # noqa: E731
    hosted = {twin_key(img) for img in images if img["lane"] == "ordinary"}
    twins = [img["stem"] for img in images if img["lane"] == "nolibc" and twin_key(img) in hosted]
    plain = [img["stem"] for img in images if img["stem"] not in set(twins)]
    rand = [img["stem"] for img in images if img["randomize_ok"] is True]
    lanes = [(f"p{p}-{IDENTITY_DIR}" if p else IDENTITY_DIR, -1, -1, False, plain) for p in range(passes)]
    lanes += [(f"p{p}-l{lv}{'-r' if r else ''}", VIRTUAL_SEED_BASE + p, lv, r, rand if r else plain)
              for p in range(passes) for lv, r in CORPUS_LANES]
    encodings = [{"encoding_id": i, "dir": d, "identity": seed < 0, "seed": seed, "scrambler_level": lv,
                  "randomize": r, "level": max(lv, 1) if seed >= 0 else 0, "language_id": None, "images": stems}
                 for i, (d, seed, lv, r, stems) in enumerate(sorted(lanes))]
    h = hashlib.sha256(b"".join(d.encode("ascii") + b"\n" for d in sorted(img["sha256"] for img in images)))
    return {"format": INDEX_FORMAT, "corpus_sha256": h.hexdigest(), "images": images,
            "encodings": encodings, "nolibc_twins_skipped": len(twins)}


def _read_list(spec: str) -> list:
    """A hold-out FILE: a JSON list or whitespace-separated words."""
    if not Path(spec).is_file():
        raise UsageError(f"hold-out list {spec} is not a file")
    text = Path(spec).read_text(encoding="utf-8")
    try:
        items = json.loads(text)
        return items if isinstance(items, list) else text.split()
    except ValueError:
        return text.split()


def _from_file(spec: str, universe: list, cast=str) -> tuple[list, dict[str, Any]]:
    try:
        listed = sorted({cast(x) for x in _read_list(spec)})
    except (TypeError, ValueError):
        raise UsageError(f"{spec}: held-out values must be {cast.__name__}") from None
    return sorted(set(listed) & set(universe)), {"source": "file", "file": str(spec), "listed": listed,
                                                 "absent_from_input": sorted(set(listed) - set(universe))}


def _draw(frac: float, universe: list, rng: np.random.Generator) -> list:
    """``frac`` of ``universe`` (at least one if frac > 0, never all when there are two or more)."""
    n = len(universe)
    count = int(round(frac * n))
    if n >= 2:
        count = min(max(count, 1 if frac > 0 else 0), n - 1)
    order = list(rng.permutation(n)) if n else []
    return sorted(universe[i] for i in order[:count])


def _components(groups: list[str], link_sets: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Connected components of groups linked by a shared tag (sorted tuples, sorted)."""
    parent = {g: g for g in groups}

    def find(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    first: dict[str, str] = {}
    for g in groups:
        for t in sorted(link_sets[g]):
            a, b = find(first.setdefault(t, g)), find(g)
            parent[max(a, b)] = min(a, b)
    members: dict[str, list[str]] = {}
    for g in groups:
        members.setdefault(find(g), []).append(g)
    return sorted(tuple(sorted(m)) for m in members.values())


def _project_table(images: list[dict[str, Any]]) -> dict[str, Any]:
    """Per group: project, related tags, program_related tags and tiers; per project: tiers, groups, tags."""
    t: dict[str, Any] = {"project": {}, "tags": {}, "links": {}, "tiers": {}, "projects": {}}
    for img in images:
        g = img["group"]
        t["project"].setdefault(g, img["project"])
        t["tags"].setdefault(g, set()).update(img["related"])
        t["links"].setdefault(g, set()).update(img["program_related"])
        t["tiers"].setdefault(g, set()).add(img["tier"] or UNTIERED)
        info = t["projects"].setdefault(img["project"], {"tiers": set(), "groups": set(), "tags": set()})
        info["tiers"].add(img["tier"])
        info["groups"].add(g)
        info["tags"].update(img["related"])
    return t


def _held_projects(args: argparse.Namespace, projects: dict[str, Any], purposeful: list[str]):
    listed = sorted({str(x) for x in _read_list(args.heldout_projects)})
    unknown = [p for p in listed if p not in projects]
    other = [p for p in listed if p in projects and p not in purposeful]
    if unknown or other:
        raise UsageError(f"{args.heldout_projects}: " + "; ".join(
            s for s in (f"unknown projects {unknown}" if unknown else "",
                        f"projects not in the purposeful tier {other}" if other else "") if s))
    return listed, {"source": "file", "file": str(args.heldout_projects)}


def _quarantine(t: dict[str, Any], groups: list[str], held: list[str]) -> tuple[dict, dict]:
    """Groups outside held-out projects sharing a tag with (or named after) one: reach and candidates."""
    reach = {h: {h} | t["projects"][h]["tags"] for h in held}
    candidates = {}
    for g in groups:
        if t["project"][g] in held:
            continue
        reasons = [{"heldout_project": h, "shared_tags": sorted(t["tags"][g] & reach[h]),
                    "project_name_match": t["project"][g] in reach[h]} for h in held]
        reasons = [r for r in reasons if r["shared_tags"] or r["project_name_match"]]
        if reasons:
            candidates[g] = reasons
    return reach, candidates


def _held_groups(args, groups, components, blocked, tiers) -> tuple[list[str], dict[str, Any]]:
    """--heldout-programs: a FILE of groups or a FRAC of eligible linked components (whole components)."""
    component_of = {g: c for c in components for g in c}
    if Path(args.heldout_programs).is_file():
        listed, info = _from_file(args.heldout_programs, groups)
        held = sorted({m for g in listed for m in component_of[g]})
        return held, {**info, "expanded_by_linkage": sorted(set(held) - set(listed))}
    try:
        frac = float(args.heldout_programs)
    except ValueError:
        raise UsageError(f"held-out groups {args.heldout_programs!r} is neither a fraction nor a file") from None
    if not 0 <= frac <= 1:
        raise UsageError(f"held-out group fraction {frac} is outside [0, 1]")
    eligible = [c for c in components if not set(c) & blocked]
    allowed = args.heldout_programs_tier_list
    if allowed is not None:
        eligible = [c for c in eligible if all(tiers[g] <= set(allowed) for g in c)]
    heads = _draw(frac, [c[0] for c in eligible], np.random.default_rng([args.split_seed, 2]))
    info = {"source": "fraction", "fraction": frac, "eligible_components": len(eligible)}
    if allowed is not None:
        info["tiers"] = list(allowed)
    return sorted({m for h in heads for m in component_of[h]}), info


def _plan_groups(images: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Project and group hold-outs, linked components and quarantine."""
    t = _project_table(images)
    groups, projects = sorted(t["project"]), t["projects"]
    purposeful = sorted(p for p, info in projects.items() if "purposeful" in info["tiers"])
    held_projects, project_info = _held_projects(args, projects, purposeful)
    project_groups = sorted(g for g in groups if t["project"][g] in held_projects)
    reach, candidates = _quarantine(t, groups, held_projects)
    project_level = set()  # tags on every group of a multi-group project (reported only)
    for info in projects.values():
        if len(info["groups"]) >= 2:
            project_level |= set.intersection(*(t["tags"][g] for g in info["groups"]))
    components = _components(groups, t["links"])
    held_groups, group_info = _held_groups(args, groups, components, set(project_groups) | set(candidates),
                                           t["tiers"])
    held_all = set(held_groups) | set(project_groups)
    quarantined = {g: r for g, r in candidates.items() if g not in held_all}
    return {
        "held_all": sorted(held_all), "quarantined": quarantined,
        "projects": {"heldout": held_projects, "seen": [p for p in purposeful if p not in held_projects],
                     "purposeful": purposeful, "other": sorted(p for p in projects if p not in purposeful),
                     "heldout_groups": project_groups, **project_info,
                     "reach": {h: sorted(reach[h]) for h in held_projects}},
        "groups": {"heldout": held_groups, **group_info,
                   "seen": [g for g in groups if g not in held_all and g not in quarantined],
                   "linked_components": [list(c) for c in components if len(c) > 1],
                   "link_tags": sorted(set().union(*t["links"].values())),
                   "project_level_tags": sorted(project_level), "program_related_groups": len(groups),
                   "fallback_groups": 0, "linkage_rule": LINKAGE_RULE},
    }


def _dedup_owners(images, groups) -> tuple[dict, dict]:
    """Owner project of each source found in several projects; keeper group of each shared common source."""
    held_projects, purposeful = set(groups["projects"]["heldout"]), set(groups["projects"]["purposeful"])
    held_all, quarantined = set(groups["held_all"]), groups["quarantined"]
    sha_projects: dict[str, set[str]] = {}
    shared: dict[tuple[str, str], set[str]] = {}
    for img in images:
        for src in img["sources"]:
            sha_projects.setdefault(src["sha256"], set()).add(img["project"])
            if src["role"] in DEDUP_ROLES:
                shared.setdefault((img["project"], src["sha256"]), set()).add(img["group"])
    owner = {sha: (sorted(ps & held_projects) or sorted(ps & purposeful) or sorted(ps))[0]
             for sha, ps in sha_projects.items() if len(ps) > 1}
    keeper = {}
    for key, gs in shared.items():
        ordered = sorted(gs)
        keeper[key] = ([g for g in ordered if g not in held_all and g not in quarantined]
                       or [g for g in ordered if g not in quarantined] or ordered)[0]
    return owner, keeper


def _plan_dedup(images: list[dict[str, Any]], groups: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Set each image's ``plan_excluded`` (reason -> source intervals) and count the bytes per project."""
    owner, keeper = _dedup_owners(images, groups)
    per_project: dict[str, dict[str, int]] = {}
    for img in images:
        by_object: dict[str, list[tuple[int, int]]] = {}
        for r in img["regions"]:
            by_object.setdefault(r.get("object"), []).append((int(r["start"]), int(r["end"])))
        excluded: dict[str, list[tuple[int, int]]] = {}
        for src in img["sources"]:
            sha = src["sha256"]
            if sha in owner and owner[sha] != img["project"]:
                excluded.setdefault("dedup_cross_project", []).extend(by_object.get(src.get("object"), []))
            elif src["role"] in DEDUP_ROLES and keeper[img["project"], sha] != img["group"]:
                excluded.setdefault("dedup_common", []).extend(by_object.get(src.get("object"), []))
        img["plan_excluded"] = {k: sorted(v) for k, v in sorted(excluded.items()) if v}
        if img["group"] in groups["quarantined"]:
            continue
        stats = per_project.setdefault(img["project"], dict.fromkeys(
            ("region_bytes", "eligible_region_bytes", "dedup_cross_project", "dedup_common"), 0))
        for r in img["regions"]:
            stats["region_bytes"] += int(r["end"]) - int(r["start"])
            if r.get("origin") not in args.exclude_origin:
                stats["eligible_region_bytes"] += int(r["end"]) - int(r["start"])
        for reason, intervals in img["plan_excluded"].items():
            stats[reason] += sum(b - a for a, b in merge_intervals(intervals))
    return {"owners": {sha: owner[sha] for sha in sorted(owner)},
            "shared_keepers": [{"project": p, "sha256": s, "group": g} for (p, s), g in sorted(keeper.items())],
            "bytes_by_project": dict(sorted(per_project.items())),
            "bytes_total": {k: sum(v[k] for v in per_project.values()) for k in
                            ("region_bytes", "eligible_region_bytes", "dedup_cross_project", "dedup_common")},
            "notes": DEDUP_NOTES}


def _tasks(index, held_seeds: set, held_groups: set, quarantined) -> tuple[list, int, int]:
    """One task per (encoding, image) that is not held out or quarantined, in (image, encoding) order."""
    by_stem = {img["stem"]: img for img in index["images"]}
    tasks, n_quarantined, n_held = [], 0, 0
    for enc in index["encodings"]:
        for stem in enc["images"]:
            img = by_stem[stem]
            if img["group"] in quarantined:
                n_quarantined += 1
            elif (not enc["identity"] and enc["seed"] in held_seeds) or img["group"] in held_groups:
                n_held += 1  # held-out windows belong to the eval set
            else:
                tasks.append({"encoding": enc, "image": img})
    tasks.sort(key=lambda t: (t["image"]["image_id"], t["encoding"]["encoding_id"]))
    return tasks, n_quarantined, n_held


def plan(index: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Split assignment and one task per (encoding, image)."""
    images = index["images"]
    seeds = sorted({e["seed"] for e in index["encodings"] if not e["identity"]})
    held_seeds, seed_info = _from_file(args.heldout_seeds, seeds, int)
    groups = _plan_groups(images, args)
    quarantined = groups["quarantined"]
    dedup = _plan_dedup(images, groups, args)
    tasks, n_quarantined, n_held = _tasks(index, set(held_seeds), set(groups["held_all"]), quarantined)
    splits = {
        "seeds": {"heldout": held_seeds, "seen": [s for s in seeds if s not in held_seeds], **seed_info},
        "projects": groups["projects"], "groups": groups["groups"],
        "quarantined": [{"group": g, "reasons": quarantined[g]} for g in sorted(quarantined)],
        "seen_frac": args.seen_frac, "identity_lane": IDENTITY_NOTE, "rule": SPLITS_RULE,
        "streams": "seeds: default_rng([split_seed, 0]); projects: [split_seed, 1]; groups: [split_seed, 2]",
        "train_seeds": None, "emit": ["seen", "train"],
    }
    holdout_sets = {"seeds": held_seeds, "projects": groups["projects"]["heldout"],
                    "groups": groups["held_all"], "quarantined_groups": sorted(quarantined)}
    if args.heldout_programs_tier_list is not None:
        holdout_sets["heldout_programs_tiers"] = list(args.heldout_programs_tier_list)
    fingerprint = hashlib.sha256(json.dumps(holdout_sets, sort_keys=True, separators=(",", ":")).encode())
    return {"images": images, "encodings": index["encodings"], "tasks": tasks, "splits": splits,
            "skipped_quarantine": n_quarantined, "skipped_selection": {"not_emitted": n_held},
            "dedup": dedup, "holdout_sets": holdout_sets, "holdout_fingerprint": fingerprint.hexdigest(),
            "train_side": {"seeds": sorted({t["encoding"]["seed"] for t in tasks}), "language_ids": []}}


def encoding_keys(directory: Path) -> dict[str, np.ndarray]:
    """Every seed and language_id (as ``lid_key``) a dataset lists, as int64 arrays: its train
    side plus its listed encodings (inline ``encodings`` or ``encodings.npz``)."""
    from .encodings import lid_key
    path = Path(directory) / "dataset.json"
    if not path.is_file():
        raise UsageError(f"--disjoint-encodings-from {directory}: {path} not found")
    doc = json.loads(path.read_text(encoding="utf-8"))
    listed = list(doc.get("skipped_encodings") or [])
    if isinstance(doc["encodings"], dict):  # encodings.npz: every row is train side
        with np.load(Path(directory) / doc["encodings"]["file"], allow_pickle=False) as z:
            seed_col, lid_col = z["seed"], z["language_id"]
        prefix = doc["encodings"]["language_id_prefix"]
        seeds = set(seed_col.tolist())
        lids = {prefix + lid.decode("ascii") for lid in lid_col.tolist() if lid}
        listed += doc.get("template_encodings", [])
    else:
        seeds, lids = set(doc["train_side"]["seeds"]), set(doc["train_side"]["language_ids"])
        listed += doc["encodings"]
    seeds |= {int(e["seed"]) for e in listed if e.get("seed") is not None}
    lids |= {e["language_id"] for e in listed if e.get("language_id")}
    return {"all_seeds": np.fromiter(seeds, dtype=np.int64, count=len(seeds)),
            "all_language_ids": np.fromiter(map(lid_key, lids), dtype=np.int64, count=len(lids))}
