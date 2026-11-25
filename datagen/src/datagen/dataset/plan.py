"""Planning: the corpus index, hold-out splits (seeds, projects, program groups), linked
components and dedup, and the task list of identity + virtual-template lanes."""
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


def _holdout(spec: str, universe: list, kind: str, rng: np.random.Generator) -> tuple[list, dict[str, Any]]:
    """Resolve FRAC|FILE into the held-out members of ``universe`` (sorted)."""
    path = Path(spec)
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        try:
            items = json.loads(text)
            if not isinstance(items, list):
                raise ValueError
        except ValueError:
            items = text.split()
        if kind == "seed":
            try:
                items = [int(x) for x in items]
            except (TypeError, ValueError):
                raise UsageError(f"{spec}: held-out seeds must be integers") from None
        else:
            items = [str(x) for x in items]
        held = sorted(set(items) & set(universe))
        return held, {"source": "file", "file": str(spec), "listed": sorted(set(items)),
                      "absent_from_input": sorted(set(items) - set(universe))}
    try:
        frac = float(spec)
    except ValueError:
        raise UsageError(f"held-out {kind}s {spec!r} is neither a fraction nor a file") from None
    if not 0 <= frac <= 1:
        raise UsageError(f"held-out {kind} fraction {frac} is outside [0, 1]")
    n = len(universe)
    count = int(round(frac * n))
    if frac > 0 and count == 0 and n >= 2:
        count = 1
    if n >= 2:
        count = min(count, n - 1)  # keep at least one seen member
    order = list(rng.permutation(n)) if n else []
    held = sorted(universe[i] for i in order[:count])
    return held, {"source": "fraction", "fraction": frac}


def design_level(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value[:1] in "Ll" and value[1:].isdigit():
        return int(value[1:])
    raise UsageError(f"unrecognized ladder level {value!r}")


VIRTUAL_SEED_BASE = 2_140_000_000  # corpus mode: virtual template seed of pass p (never scrambled)
CORPUS_LANES = ((0, False), (1, False), (1, True), (2, False), (2, True), (3, False), (3, True),
                (4, False), (4, True))  # (scrambler level, randomize), as scramble_corpus.py writes them


def _read_sidecar(path: str) -> tuple[str, dict[str, Any]]:
    bin_path = Path(path)
    stem = bin_path.stem
    data = bin_path.read_bytes()
    doc = json.loads(bin_path.with_name(f"{stem}.ranges.json").read_text(encoding="utf-8"))
    meta = doc.get("corpus")
    if meta is None:
        meta = {"randomize_ok": doc.get("relocation_format") == "ad-relocations/2"}
    keep = {k: meta[k] for k in ("group", "project", "program", "tier", "lane", "isa", "opt", "profile",
                                 "compiler", "related", "program_related", "randomize_ok", "excluded_ranges",
                                 "regions") if k in meta}
    keep["sources"] = [{"sha256": s["sha256"], "role": s.get("role")} for s in meta.get("sources") or []]
    return stem, {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data), "corpus": keep}


def corpus_index(corpus: Path, passes: int, skip_nolibc_twins: bool, jobs: int) -> dict[str, Any]:
    """The in-memory template index: the identity lane plus, per pass, one virtual template per
    scrambler lane holding every image (randomized lanes: randomize_ok images; plain lanes and
    identity drop nolibc twins). Virtual templates only key window positions and quotas."""
    if not corpus.is_dir():
        raise UsageError(f"--corpus {corpus} is not a directory")
    bins = sorted(str(p) for p in corpus.iterdir() if p.suffix == ".bin" and p.is_file())
    if not bins:
        raise UsageError(f"no .bin images in {corpus}")
    if jobs > 1:
        with multiprocessing.get_context("fork").Pool(min(jobs, 8)) as pool:
            rows = pool.map(_read_sidecar, bins, chunksize=64)
    else:
        rows = [_read_sidecar(b) for b in bins]
    images = dict(rows)
    stems = sorted(images)
    hosted = {}
    for stem in stems:
        c = images[stem]["corpus"]
        if c.get("lane") == "ordinary" and c.get("group"):
            hosted.setdefault((c.get("group"), c.get("isa"), c.get("opt"), c.get("profile")), stem)
    twins = [s for s in stems if images[s]["corpus"].get("lane") == "nolibc" and
             (images[s]["corpus"].get("group"), images[s]["corpus"].get("isa"), images[s]["corpus"].get("opt"),
              images[s]["corpus"].get("profile")) in hosted]
    plain = [s for s in stems if s not in set(twins)] if skip_nolibc_twins else stems
    rand = [s for s in stems if images[s]["corpus"].get("randomize_ok") is True]
    encodings = [{"dir": IDENTITY_DIR, "seed": None, "scrambler_level": None, "randomize": False,
                  "level": "L0", "language_id": None, "images": plain}]
    for p_ in range(1, passes):  # the identity lane gets --passes placements too (L0 capacity)
        encodings.append({**encodings[0], "dir": f"p{p_}-{IDENTITY_DIR}"})
    for p_ in range(passes):
        for level, randomize in CORPUS_LANES:
            encodings.append({"dir": f"p{p_}-l{level}{'-r' if randomize else ''}", "seed": VIRTUAL_SEED_BASE + p_,
                              "scrambler_level": level, "randomize": randomize,
                              "level": f"L{max(level, 1)}", "language_id": None,
                              "images": rand if randomize else plain})
    h = hashlib.sha256()
    for digest in sorted(images[s]["sha256"] for s in stems):
        h.update(digest.encode("ascii") + b"\n")
    return {"format": INDEX_FORMAT, "corpus_sha256": h.hexdigest(), "images": images, "encodings": encodings,
            "virtual": True, "nolibc_twins_skipped": len(twins) if skip_nolibc_twins else 0}


def plan(index: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Image and encoding tables, split assignment and one task per (encoding, image)."""
    stems = sorted(index["images"])
    images = []
    for image_id, stem in enumerate(stems):
        corpus = index["images"][stem].get("corpus") or {}
        group = corpus.get("group") or stem
        images.append({
            "image_id": image_id, "stem": stem, "group": group,
            "sha256": index["images"][stem].get("sha256"), "size": index["images"][stem].get("size"),
            "excluded_ranges": [list(r) for r in corpus.get("excluded_ranges") or []],
            "regions": corpus.get("regions") or [],
            "project": corpus.get("project") or group.split("/", 1)[0],
            "program": corpus.get("program") or group.split("/", 1)[-1],
            "tier": corpus.get("tier"), "lane": corpus.get("lane"),
            "compiler": corpus.get("compiler") or "gcc", "profile": corpus.get("profile") or "gcc-base",
            "related": sorted(set(corpus.get("related") or [])),
            "program_related": (sorted(set(corpus["program_related"] or []))
                                if "program_related" in corpus else None),
            "sources": corpus.get("sources") or [],
        })
    by_stem = {img["stem"]: img for img in images}
    encodings = []
    for row in sorted(index["encodings"], key=lambda e: e["dir"]):
        identity = row["seed"] is None
        encodings.append({
            "encoding_id": len(encodings), "dir": row["dir"], "identity": identity,
            "seed": -1 if identity else int(row["seed"]),
            "scrambler_level": -1 if identity else int(row["scrambler_level"]),
            "randomize": bool(row.get("randomize", False)),
            "level": design_level(row["level"]), "language_id": row.get("language_id"),
            "images": sorted(row["images"]),
        })
    seeds = sorted({e["seed"] for e in encodings if not e["identity"]})
    held_seeds, seed_info = _holdout(args.heldout_seeds, seeds, "seed", _stream(args.split_seed, "seeds"))
    held_seed_set = set(held_seeds)
    groups = _plan_groups(images, args)
    held_group_set, quarantined = set(groups["held_all"]), groups["quarantined"]
    excluded_groups = set(groups["excluded"])
    dedup = _plan_dedup(images, groups, args)

    tasks = []
    skipped_quarantine = 0
    skipped_selection = {"not_emitted": 0}
    if excluded_groups:
        skipped_selection["excluded_group"] = 0
    for enc in encodings:
        for stem in enc["images"]:
            img = by_stem[stem]
            if img["group"] in quarantined:
                skipped_quarantine += 1
                continue
            if img["group"] in excluded_groups:
                skipped_selection["excluded_group"] += 1
                continue
            if (not enc["identity"] and enc["seed"] in held_seed_set) or img["group"] in held_group_set:
                skipped_selection["not_emitted"] += 1  # held-out windows belong to the eval set
                continue
            tasks.append({"encoding": enc, "image": img, "split": None})
    tasks.sort(key=lambda t: (t["image"]["image_id"], t["encoding"]["encoding_id"]))  # packed jobs share a source
    splits = {
        "seeds": {"heldout": held_seeds, "seen": [s for s in seeds if s not in held_seed_set], **seed_info},
        "projects": groups["projects"],
        "groups": groups["groups"],
        "quarantined": [{"group": g, "reasons": quarantined[g]} for g in sorted(quarantined)],
        **({"excluded_groups": groups["excluded"], "exclude_groups": groups["exclude_info"]}
           if groups["exclude_info"] is not None else {}),
        "seen_frac": args.seen_frac,
        "identity_lane": ("Seed null (L0, real RV32IMC) is not an encoding hold-out: its windows go to "
                          "train/seen, or heldout_programs when the image's group is held out."),
        "rule": ("heldout_both = held-out seed and group; heldout_encodings = held-out seed; "
                 "heldout_programs = held-out group; otherwise train, except a seen_frac share of "
                 "windows drawn per window into seen. A held-out seed is held out at every "
                 "scrambler level and randomize setting. A group is held out when drawn or listed by "
                 "--heldout-programs (with its linked component) or when its project is held out. "
                 "Quarantined groups get no windows."),
        "streams": "seeds: default_rng([split_seed, 0]); projects: [split_seed, 1]; groups: [split_seed, 2]",
        "train_seeds": None,
        "emit": ["seen", "train"],
    }
    holdout_sets = {"seeds": held_seeds, "projects": groups["projects"]["heldout"],
                    "groups": groups["held_all"], "quarantined_groups": sorted(quarantined)}
    if args.heldout_programs_tier_list is not None:
        holdout_sets["heldout_programs_tiers"] = list(args.heldout_programs_tier_list)
    side = [t["encoding"] for t in tasks]
    train_side = {"seeds": sorted({e["seed"] for e in side}),
                  "language_ids": sorted({e["language_id"] for e in side if e["language_id"] is not None})}
    return {"images": images, "encodings": encodings, "tasks": tasks, "splits": splits,
            "skipped_quarantine": skipped_quarantine,
            "skipped_selection": skipped_selection, "dedup": dedup, "holdout_sets": holdout_sets,
            "holdout_fingerprint": holdout_fingerprint(holdout_sets), "train_side": train_side}


def holdout_fingerprint(sets: dict[str, list]) -> str:
    """sha256 of the canonical JSON of the hold-out sets (seeds, projects, groups, quarantine)."""
    return hashlib.sha256(json.dumps(sets, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


IDENTITY_SEED = -1


def load_encoding_table(directory: Path, document: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """The ``encodings.npz`` columns of a fresh-encodings dataset; None for an inline ``encodings`` list."""
    spec = document.get("encodings")
    if not isinstance(spec, dict):
        return None
    with np.load(Path(directory) / spec["file"], allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def dataset_encoding_sets(directory: Path, document: dict[str, Any]) -> dict[str, set]:
    """Seeds and language_ids of a dataset (inline ``encodings`` or ``encodings.npz``): its train
    side, every encoding it lists, and the language_ids of its identity encodings."""
    table = load_encoding_table(directory, document)
    listed = list(document.get("skipped_encodings") or [])
    if table is None:
        listed += document.get("encodings", [])
        train_seeds = set(document["train_side"]["seeds"])
        train_lids = set(document["train_side"]["language_ids"])
        identity = {e.get("language_id") for e in document.get("encodings", [])
                    if e.get("identity") and e.get("language_id") is not None}
    else:
        listed += document.get("template_encodings", [])
        prefix = document["encodings"]["language_id_prefix"]
        train_seeds = set(table["seed"].tolist())  # every row of a fresh dataset is train side
        train_lids = {prefix + lid.decode("ascii") for lid in table["language_id"].tolist() if lid}
        identity = set()
    return {"train_seeds": train_seeds, "train_language_ids": train_lids,
            "all_seeds": train_seeds | {int(e["seed"]) for e in listed if e.get("seed") is not None},
            "all_language_ids": train_lids | {e["language_id"] for e in listed if e.get("language_id")},
            "identity_language_ids": identity}


SPLIT_STREAMS = {"seeds": 0, "projects": 1, "groups": 2}
DEDUP_ROLES = ("common", "nolibc")  # sources linked into every program of a project


def _stream(split_seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng([split_seed, SPLIT_STREAMS[name]])


def _components(groups: list[str], link_sets: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Connected components of ``groups`` linked by a shared tag of ``link_sets`` (sorted tuples, sorted)."""
    parent = {g: g for g in groups}

    def find(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    first: dict[str, str] = {}
    for g in groups:
        for t in sorted(link_sets[g]):
            if t in first:
                a, b = find(first[t]), find(g)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[t] = g
    members: dict[str, list[str]] = {}
    for g in groups:
        members.setdefault(find(g), []).append(g)
    return sorted(tuple(sorted(m)) for m in members.values())


def _plan_groups(images: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Project and group hold-outs, linkage components and quarantine."""
    groups = sorted({img["group"] for img in images})
    group_project: dict[str, str] = {}
    tags: dict[str, set[str]] = {g: set() for g in groups}
    projects: dict[str, dict[str, Any]] = {}
    explicit: dict[str, set[str]] = {}  # group -> program_related tags, when every image has the key
    fallback: set[str] = set()
    group_tiers: dict[str, set[str]] = {g: set() for g in groups}
    for img in images:
        group_tiers[img["group"]].add(img["tier"] or UNTIERED)
        group_project.setdefault(img["group"], img["project"])
        tags[img["group"]].update(img["related"])
        if img.get("program_related") is None:
            fallback.add(img["group"])
        else:
            explicit.setdefault(img["group"], set()).update(img["program_related"])
        info = projects.setdefault(img["project"], {"tiers": set(), "groups": set(), "tags": set()})
        info["tiers"].add(img["tier"])
        info["groups"].add(img["group"])
        info["tags"].update(img["related"])
    purposeful = sorted(p for p, info in projects.items() if "purposeful" in info["tiers"])

    # Projects.
    held_projects, project_info = _holdout(args.heldout_projects, purposeful, "project",
                                           _stream(args.split_seed, "projects"))
    if project_info["source"] == "file":
        unknown = [p for p in project_info["listed"] if p not in projects]
        other = [p for p in project_info["listed"] if p in projects and p not in purposeful]
        if unknown or other:
            raise UsageError(f"{args.heldout_projects}: " + "; ".join(
                part for part in (f"unknown projects {unknown}" if unknown else "",
                                  f"projects not in the purposeful tier {other}" if other else "") if part))
        held_projects = list(project_info.pop("listed"))
        project_info.pop("absent_from_input")
    held_project_set = set(held_projects)
    project_groups = sorted(g for g in groups if group_project[g] in held_project_set)

    # Quarantine candidates: T(H) = {H} | related tags of H's images.
    reach = {h: {h} | projects[h]["tags"] for h in held_projects}
    candidates: dict[str, list[dict[str, Any]]] = {}
    for g in groups:
        if group_project[g] in held_project_set:
            continue
        reasons = []
        for h in held_projects:
            shared = sorted(tags[g] & reach[h])
            named = group_project[g] in reach[h]
            if shared or named:
                reasons.append({"heldout_project": h, "shared_tags": shared, "project_name_match": named})
        if reasons:
            candidates[g] = reasons

    # Linkage. A group whose images carry program_related (program-level tags only) links by
    # those. Otherwise (older trees) the related list merges project and program tags, so a tag
    # on every group of a project with two or more groups is taken as project level and links
    # nothing.
    project_level = set()
    for info in projects.values():
        gs = sorted(info["groups"])
        if len(gs) >= 2:
            project_level |= set.intersection(*(tags[g] for g in gs))
    explicit_groups = sorted(g for g in explicit if g not in fallback)
    link_sets = {g: (explicit[g] if g in explicit and g not in fallback else tags[g] - project_level)
                 for g in groups}
    link_tags = set().union(*link_sets.values()) if link_sets else set()
    components = _components(groups, link_sets)
    component_of = {g: c for c in components for g in c}

    rng = _stream(args.split_seed, "groups")
    if Path(args.heldout_programs).is_file():
        listed, group_info = _holdout(args.heldout_programs, groups, "group", rng)
        held_groups = sorted({m for g in listed for m in component_of[g]})
        group_info["expanded_by_linkage"] = sorted(set(held_groups) - set(listed))
    else:
        blocked = set(project_groups) | set(candidates)
        eligible = [c for c in components if not set(c) & blocked]
        tier_list = getattr(args, "heldout_programs_tier_list", None)
        if tier_list is not None:
            allowed = set(tier_list)
            eligible = [c for c in eligible if all(group_tiers[g] <= allowed for g in c)]
        heads, group_info = _holdout(args.heldout_programs, [c[0] for c in eligible], "group", rng)
        held_groups = sorted({m for h in heads for m in component_of[h]})
        group_info["eligible_components"] = len(eligible)
        if tier_list is not None:
            group_info["tiers"] = list(tier_list)
    held_all = set(held_groups) | set(project_groups)
    quarantined = {g: r for g, r in candidates.items() if g not in held_all}
    excluded: list[str] = []
    exclude_info = None
    if getattr(args, "exclude_groups", None) is not None:
        path = Path(args.exclude_groups)
        if not path.is_file():
            raise UsageError(f"--exclude-groups {path}: not a file")
        listed = sorted({ln.split("#", 1)[0].strip() for ln in path.read_text(encoding="utf-8").splitlines()} - {""})
        unknown = [g for g in listed if g not in group_project]
        if unknown:
            raise UsageError(f"--exclude-groups {path}: {len(unknown)} unknown groups, first {unknown[:5]}")
        listed_set = set(listed)
        open_ = sorted({g for x in listed for g in component_of[x] if g not in listed_set})
        if open_:
            raise UsageError(f"--exclude-groups {path}: not closed under linkage, {len(open_)} linked groups "
                             f"missing, first {open_[:5]}")
        excluded = [g for g in listed if g not in held_all and g not in quarantined]
        exclude_info = {"file": str(path), "listed": len(listed), "excluded": len(excluded),
                        "ignored_held_or_quarantined": len(listed) - len(excluded),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    excluded_set = set(excluded)
    return {
        "held_all": sorted(held_all), "quarantined": quarantined, "excluded": excluded,
        "exclude_info": exclude_info,
        "projects": {"heldout": held_projects, "seen": [p for p in purposeful if p not in held_project_set],
                     "purposeful": purposeful,
                     "other": sorted(p for p in projects if p not in set(purposeful)),
                     "heldout_groups": project_groups, **project_info,
                     "reach": {h: sorted(reach[h]) for h in held_projects}},
        "groups": {"heldout": held_groups,
                   "seen": [g for g in groups if g not in held_all and g not in quarantined
                            and g not in excluded_set], **group_info,
                   "linked_components": [list(c) for c in components if len(c) > 1],
                   "link_tags": sorted(link_tags), "project_level_tags": sorted(project_level),
                   "program_related_groups": len(explicit_groups),
                   "fallback_groups": len(groups) - len(explicit_groups),
                   "linkage_rule": ("groups link through shared program_related tags (program-level "
                                    "tags); a group whose images lack that key links through its "
                                    "related tags unless the tag is on every group of a project with "
                                    "two or more groups (taken as a project-level tag); "
                                    "--heldout-programs holds out whole linked components")},
    }


def _plan_dedup(images: list[dict[str, Any]], groups: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Attach per-image plan-time exclusions (``plan_excluded``: reason -> source intervals)."""
    held_projects = set(groups["projects"]["heldout"])
    purposeful = set(groups["projects"]["purposeful"])
    held_all, quarantined = set(groups["held_all"]), groups["quarantined"]
    excluded = set(groups.get("excluded", ()))
    sha_projects: dict[str, set[str]] = {}
    shared_groups: dict[tuple[str, str], set[str]] = {}
    for img in images:
        for src in img["sources"]:
            sha_projects.setdefault(src["sha256"], set()).add(img["project"])
            if src.get("role") in DEDUP_ROLES:
                shared_groups.setdefault((img["project"], src["sha256"]), set()).add(img["group"])
    owner = {}
    for sha, owners in sha_projects.items():
        if len(owners) > 1:
            owner[sha] = (sorted(owners & held_projects) or sorted(owners & purposeful) or sorted(owners))[0]
    keeper = {}
    for key, gs in shared_groups.items():
        ordered = sorted(gs)
        keep = ([g for g in ordered if g not in held_all and g not in quarantined and g not in excluded]
                or [g for g in ordered if g not in held_all and g not in quarantined]
                or [g for g in ordered if g not in quarantined] or ordered)
        keeper[key] = keep[0]
    excluded_origins = set(args.exclude_origin)
    per_project: dict[str, dict[str, int]] = {}
    for img in images:
        by_object: dict[str, list[tuple[int, int]]] = {}
        for r in img["regions"]:
            by_object.setdefault(r.get("object"), []).append((int(r["start"]), int(r["end"])))
        plan_excluded: dict[str, list[tuple[int, int]]] = {}
        for src in img["sources"]:
            sha = src["sha256"]
            if sha in owner and owner[sha] != img["project"]:
                reason = "dedup_cross_project"
            elif src.get("role") in DEDUP_ROLES and keeper[img["project"], sha] != img["group"]:
                reason = "dedup_common"
            else:
                continue
            plan_excluded.setdefault(reason, []).extend(by_object.get(src.get("object"), []))
        img["plan_excluded"] = {k: sorted(v) for k, v in sorted(plan_excluded.items()) if v}
        if img["group"] in quarantined or img["group"] in excluded:
            continue
        stats = per_project.setdefault(img["project"], {"region_bytes": 0, "eligible_region_bytes": 0,
                                                         "dedup_cross_project": 0, "dedup_common": 0})
        for r in img["regions"]:
            size = int(r["end"]) - int(r["start"])
            stats["region_bytes"] += size
            if r.get("origin") not in excluded_origins:
                stats["eligible_region_bytes"] += size
        for reason, intervals in img["plan_excluded"].items():
            stats[reason] += sum(b - a for a, b in merge_intervals(intervals))
    totals = {k: sum(v[k] for v in per_project.values()) for k in
              ("region_bytes", "eligible_region_bytes", "dedup_cross_project", "dedup_common")}
    return {
        "owners": {sha: owner[sha] for sha in sorted(owner)},
        "shared_keepers": [{"project": p, "sha256": sha, "group": g} for (p, sha), g in sorted(keeper.items())],
        "bytes_by_project": dict(sorted(per_project.items())), "bytes_total": totals,
        "notes": ("Source-image bytes, summed over images (every ISA, opt level and lane) of groups that "
                  "are not quarantined. dedup_cross_project: regions of a source file (sha256) found in "
                  "several projects, excluded outside its owner (a held-out project if any has it, else "
                  "a purposeful one, else the first in sorted order). dedup_common: regions of common/"
                  "nolibc sources outside the one group per project that keeps them (the first group, "
                  "sorted, that is neither held out nor quarantined). eligible_region_bytes: regions "
                  "whose origin is not excluded. A window is skipped when more than ORIGIN_MAX_SHARE of "
                  "its code rows lie in excluded-origin or deduplicated regions; never deduplicated "
                  "across opt levels, ISAs, compilers or profiles of one program."),
    }
