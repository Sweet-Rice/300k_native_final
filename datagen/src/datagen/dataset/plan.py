"""Planning: corpus index, hold-outs (seeds, projects, linked program groups, quarantine), dedup
of shared sources, one task per (encoding, image) and window quotas (tiers by --tier-weights,
projects by eligible bytes under --project-cap, then levels, profiles and tasks; capped by capacity)."""
from __future__ import annotations

import hashlib
import json
import multiprocessing
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from datagen.corpus.labels import merge_intervals

from .cli import INDEX_FORMAT, UNTIERED, UsageError

VIRTUAL_SEED_BASE = 2_140_000_000  # virtual template seed of pass p (never scrambled)
CORPUS_LANES = ((0, False), (1, False), (1, True), (2, False), (2, True), (3, False), (3, True),
                (4, False), (4, True))  # (scrambler level, randomize)
DEDUP_ROLES = ("common", "nolibc")
IMAGE_KEYS = ("group", "project", "program", "tier", "lane", "compiler", "profile", "isa", "opt", "randomize_ok")
BYTE_KEYS = ("region_bytes", "eligible_region_bytes", "dedup_cross_project", "dedup_common")


def _read_image(path: str) -> dict[str, Any]:
    data = Path(path).read_bytes()
    meta = json.loads(Path(path).with_suffix(".ranges.json").read_text(encoding="utf-8"))["corpus"]
    return {**{k: meta[k] for k in IMAGE_KEYS}, "stem": Path(path).stem, "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data), "excluded_ranges": [list(r) for r in meta["excluded_ranges"]],
            "regions": meta["regions"], "related": sorted(set(meta["related"])),
            "program_related": sorted(set(meta["program_related"] or [])),
            "sources": [{"sha256": s["sha256"], "role": s["role"]} for s in meta["sources"]]}


def corpus_index(corpus: Path, passes: int, jobs: int) -> dict[str, Any]:
    """Images by stem; encodings by dir: per pass the identity lane and one virtual template per
    scrambler lane. Plain lanes drop nolibc twins of hosted images; randomized lanes hold the
    randomize_ok images."""
    bins = sorted(str(p) for p in corpus.glob("*.bin")) if corpus.is_dir() else []
    if not bins:
        raise UsageError(f"--corpus {corpus}: no .bin images")
    with multiprocessing.get_context("fork").Pool(min(jobs, 8)) as pool:
        images = sorted(pool.map(_read_image, bins, chunksize=64), key=lambda img: img["stem"])
    for i, img in enumerate(images):
        img["image_id"] = i
    twin = lambda img: (img["group"], img["isa"], img["opt"], img["profile"])  # noqa: E731
    hosted = {twin(img) for img in images if img["lane"] == "ordinary"}
    twins = {img["stem"] for img in images if img["lane"] == "nolibc" and twin(img) in hosted}
    plain = [img["stem"] for img in images if img["stem"] not in twins]
    rand = [img["stem"] for img in images if img["randomize_ok"] is True]
    lanes = [(f"p{p}-identity" if p else "identity", -1, -1, False, plain) for p in range(passes)]
    lanes += [(f"p{p}-l{lv}{'-r' if r else ''}", VIRTUAL_SEED_BASE + p, lv, r, rand if r else plain)
              for p in range(passes) for lv, r in CORPUS_LANES]
    encodings = [{"encoding_id": i, "dir": d, "identity": seed < 0, "seed": seed, "scrambler_level": lv,
                  "randomize": r, "level": max(lv, 1) if seed >= 0 else 0, "language_id": None, "images": stems}
                 for i, (d, seed, lv, r, stems) in enumerate(sorted(lanes))]
    h = hashlib.sha256(b"".join(d.encode("ascii") + b"\n" for d in sorted(img["sha256"] for img in images)))
    return {"format": INDEX_FORMAT, "corpus_sha256": h.hexdigest(), "images": images,
            "encodings": encodings, "nolibc_twins_skipped": len(twins)}


def _read_list(spec: str, cast=str) -> list:
    if not Path(spec).is_file():
        raise UsageError(f"hold-out list {spec} is not a file")
    try:
        return sorted({cast(x) for x in Path(spec).read_text(encoding="utf-8").split()})
    except (TypeError, ValueError):
        raise UsageError(f"{spec}: held-out values must be {cast.__name__}") from None


def _from_file(spec: str, universe: list, cast=str) -> tuple[list, dict[str, Any]]:
    listed = _read_list(spec, cast)
    return sorted(set(listed) & set(universe)), {"source": "file", "file": str(spec), "listed": listed,
                                                 "absent_from_input": sorted(set(listed) - set(universe))}


def _components(groups: list[str], links: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Connected components of groups linked by a shared tag (union-find)."""
    parent = {g: g for g in groups}

    def find(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    first: dict[str, str] = {}
    for g in groups:
        for t in sorted(links[g]):
            a, b = find(first.setdefault(t, g)), find(g)
            parent[max(a, b)] = min(a, b)
    members: dict[str, list[str]] = {}
    for g in groups:
        members.setdefault(find(g), []).append(g)
    return sorted(tuple(sorted(m)) for m in members.values())


def _held_groups(args, groups, components, blocked, tiers) -> tuple[list[str], dict[str, Any]]:
    """--heldout-programs: a FILE of groups or a FRAC of eligible linked components."""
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
    n = len(eligible)  # draw frac of them: at least one if frac > 0, never all of two or more
    count = min(max(round(frac * n), 1 if frac > 0 else 0), n - 1) if n >= 2 else round(frac * n)
    order = list(np.random.default_rng([args.split_seed, 2]).permutation(n)) if n else []
    heads = sorted(eligible[i][0] for i in order[:count])
    info = {"source": "fraction", "fraction": frac, "eligible_components": n}
    if allowed is not None:
        info["tiers"] = list(allowed)
    return sorted({m for h in heads for m in component_of[h]}), info


def _plan_groups(images: list[dict[str, Any]], args) -> dict[str, Any]:
    """Project and group hold-outs, linked components and quarantine."""
    project, tags, links, tiers, projects = {}, {}, {}, {}, {}
    for img in images:
        g = img["group"]
        project.setdefault(g, img["project"])
        tags.setdefault(g, set()).update(img["related"])
        links.setdefault(g, set()).update(img["program_related"])
        tiers.setdefault(g, set()).add(img["tier"] or UNTIERED)
        info = projects.setdefault(img["project"], {"tiers": set(), "tags": set()})
        info["tiers"].add(img["tier"])
        info["tags"].update(img["related"])
    groups = sorted(project)
    purposeful = sorted(p for p, info in projects.items() if "purposeful" in info["tiers"])
    held_projects = _read_list(args.heldout_projects)
    unknown = [p for p in held_projects if p not in projects]
    other = [p for p in held_projects if p in projects and p not in purposeful]
    if unknown or other:
        raise UsageError(f"{args.heldout_projects}: " + "; ".join(
            s for s in (f"unknown projects {unknown}" if unknown else "",
                        f"projects not in the purposeful tier {other}" if other else "") if s))
    project_groups = sorted(g for g in groups if project[g] in held_projects)
    reach = {h: {h} | projects[h]["tags"] for h in held_projects}
    candidates = {}  # groups outside held-out projects sharing a tag with (or named after) one
    for g in groups:
        if project[g] in held_projects:
            continue
        reasons = [{"heldout_project": h, "shared_tags": sorted(tags[g] & reach[h]),
                    "project_name_match": project[g] in reach[h]} for h in held_projects]
        reasons = [r for r in reasons if r["shared_tags"] or r["project_name_match"]]
        if reasons:
            candidates[g] = reasons
    held_groups, group_info = _held_groups(args, groups, _components(groups, links),
                                           set(project_groups) | set(candidates), tiers)
    held_all = set(held_groups) | set(project_groups)
    quarantined = {g: r for g, r in candidates.items() if g not in held_all}
    return {"held_all": sorted(held_all), "quarantined": quarantined,
            "projects": {"heldout": held_projects, "seen": [p for p in purposeful if p not in held_projects],
                         "purposeful": purposeful, "other": sorted(p for p in projects if p not in purposeful),
                         "heldout_groups": project_groups, "source": "file", "file": str(args.heldout_projects)},
            "groups": {"heldout": held_groups, **group_info,
                       "seen": [g for g in groups if g not in held_all and g not in quarantined]}}


def _plan_dedup(images: list[dict[str, Any]], groups: dict[str, Any], args) -> dict[str, Any]:
    """Set each image's ``plan_excluded`` (reason -> source intervals); bytes per project."""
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
    keeper = {key: ([g for g in sorted(gs) if g not in held_all and g not in quarantined]
                    or [g for g in sorted(gs) if g not in quarantined] or sorted(gs))[0] for key, gs in shared.items()}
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
        if img["group"] in quarantined:
            continue
        stats = per_project.setdefault(img["project"], dict.fromkeys(BYTE_KEYS, 0))
        for r in img["regions"]:
            stats["region_bytes"] += int(r["end"]) - int(r["start"])
            if r.get("origin") not in args.exclude_origin:
                stats["eligible_region_bytes"] += int(r["end"]) - int(r["start"])
        for reason, intervals in img["plan_excluded"].items():
            stats[reason] += sum(b - a for a, b in merge_intervals(intervals))
    return {"bytes_by_project": dict(sorted(per_project.items())),
            "bytes_total": {k: sum(v[k] for v in per_project.values()) for k in BYTE_KEYS}}


def plan(index: dict[str, Any], args) -> dict[str, Any]:
    """Split assignment and one task per (encoding, image) not held out or quarantined."""
    images = index["images"]
    seeds = sorted({e["seed"] for e in index["encodings"] if not e["identity"]})
    held_seeds, seed_info = _from_file(args.heldout_seeds, seeds, int)
    groups = _plan_groups(images, args)
    quarantined, held_groups, held_set = groups["quarantined"], set(groups["held_all"]), set(held_seeds)
    dedup = _plan_dedup(images, groups, args)
    by_stem = {img["stem"]: img for img in images}
    tasks, n_quarantined, n_held = [], 0, 0
    for enc in index["encodings"]:
        for stem in enc["images"]:
            img = by_stem[stem]
            if img["group"] in quarantined:
                n_quarantined += 1
            elif not enc["identity"] and enc["seed"] in held_set:
                n_held += 1  # held-out template seeds: in no dataset
            elif args.emit == "eval":  # eval set: unseen encodings of every program, identity of held-out ones
                held = img["group"] in held_groups
                if enc["identity"] and not held:
                    n_held += 1  # the identity windows of training programs are training data
                else:
                    split = ("heldout_programs" if enc["identity"] else "heldout_both") if held else "heldout_encodings"
                    tasks.append({"encoding": enc, "image": img, "split": split})
            elif img["group"] in held_groups:
                n_held += 1  # held-out windows belong to the eval set
            else:
                tasks.append({"encoding": enc, "image": img})
    tasks.sort(key=lambda t: (t["image"]["image_id"], t["encoding"]["encoding_id"]))
    splits = {"seeds": {"heldout": held_seeds, "seen": [s for s in seeds if s not in held_seeds], **seed_info},
              "projects": groups["projects"], "groups": groups["groups"],
              "quarantined": [{"group": g, "reasons": quarantined[g]} for g in sorted(quarantined)],
              "seen_frac": args.seen_frac}
    holdout_sets = {"seeds": held_seeds, "projects": groups["projects"]["heldout"],
                    "groups": groups["held_all"], "quarantined_groups": sorted(quarantined)}
    if args.heldout_programs_tier_list is not None:
        holdout_sets["heldout_programs_tiers"] = list(args.heldout_programs_tier_list)
    fingerprint = hashlib.sha256(json.dumps(holdout_sets, sort_keys=True, separators=(",", ":")).encode())
    return {"images": images, "encodings": index["encodings"], "tasks": tasks, "splits": splits,
            "skipped_quarantine": n_quarantined, "skipped_selection": {"not_emitted": n_held},
            "dedup": dedup, "holdout_sets": holdout_sets, "holdout_fingerprint": fingerprint.hexdigest()}


def lid_key(lid: str) -> int:
    """A language_id as a signed 64-bit key; a collision can only refuse an encoding."""
    return int.from_bytes(hashlib.blake2b(lid.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


def encoding_keys(directory: Path) -> dict[str, np.ndarray]:
    """Every seed and language_id (as lid_key) a dataset lists: its train side plus its listed
    encodings (inline ``encodings`` or ``encodings.npz``)."""
    path = Path(directory) / "dataset.json"
    if not path.is_file():
        raise UsageError(f"--disjoint-encodings-from {directory}: {path} not found")
    doc = json.loads(path.read_text(encoding="utf-8"))
    listed = list(doc.get("skipped_encodings") or [])
    if isinstance(doc["encodings"], dict):  # encodings.npz: every row is train side
        with np.load(Path(directory) / doc["encodings"]["file"], allow_pickle=False) as z:
            seed_col, lid_col = z["seed"], z["language_id"]
        prefix = doc["encodings"]["language_id_prefix"]
        seeds, lids = set(seed_col.tolist()), {prefix + lid.decode("ascii") for lid in lid_col.tolist() if lid}
        listed += doc.get("template_encodings", [])
    else:
        seeds, lids = set(doc["train_side"]["seeds"]), set(doc["train_side"]["language_ids"])
        listed += doc["encodings"]
    seeds |= {int(e["seed"]) for e in listed if e.get("seed") is not None}
    lids |= {e["language_id"] for e in listed if e.get("language_id")}
    return {"all_seeds": np.fromiter(seeds, dtype=np.int64, count=len(seeds)),
            "all_language_ids": np.fromiter(map(lid_key, lids), dtype=np.int64, count=len(lids))}


def _lr(total: int, weights: dict) -> dict:
    """Split ``total`` in proportion to ``weights`` exactly; remainders to the largest fractions,
    ties to the smallest key."""
    keys = sorted(weights)
    w = {k: Fraction(weights[k]) for k in keys}
    wsum = sum(w.values())
    if total <= 0 or wsum <= 0:
        return {k: 0 for k in keys}
    exact = {k: total * w[k] / wsum for k in keys}
    out = {k: int(exact[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (-(exact[k] - out[k]), k))[:total - sum(out.values())]:
        out[k] += 1
    return out


def _fill(total: int, weights: dict, limits: dict) -> dict:
    """Proportional shares under per-key limits; keys at their limit are fixed, the rest re-shared."""
    alloc = {k: 0 for k in weights}
    active = {k for k in weights if Fraction(weights[k]) > 0 and limits[k] > 0}
    while total > 0 and active:
        share = _lr(total, {k: weights[k] for k in active})
        over = sorted(k for k in active if share[k] >= limits[k])
        if not over:
            alloc.update({k: share[k] for k in active})
            break
        for k in over:
            alloc[k] = limits[k]
            total -= limits[k]
            active.discard(k)
    return alloc


def _bytes(ts):
    return sum(t["eligible_bytes"] for t in ts)


def _cap(ts):
    return sum(t["capacity"] for t in ts if t["eligible_bytes"] > 0)


def _lcap(profiles):
    return sum(_cap(ts) for ts in profiles.values() if _bytes(ts) > 0)


def allocate(units: list[dict[str, Any]], args) -> dict[str, Any]:
    """Quotas of the train-side tasks (``units``: key, tier, project, level, profile, eligible_bytes,
    capacity) for --target-windows."""
    tree: dict[str, Any] = {}
    for u in sorted(units, key=lambda u: u["key"]):
        tree.setdefault(u["tier"], {}).setdefault(u["project"], {}).setdefault(u["level"], {}) \
            .setdefault(u["profile"], []).append(u)
    tiers, given, level_w = sorted(tree), args.tier_weight_map, args.level_weight_map
    warnings = []
    if sorted(set(given) - set(tiers)):
        warnings.append(f"--tier-weights names tiers with no train-side tasks: {sorted(set(given) - set(tiers))}")
    if [t for t in tiers if t not in given]:
        warnings.append(f"tiers {[t for t in tiers if t not in given]} are not named in --tier-weights "
                        "and get no windows")
    if tiers and not any(given.get(t, 0.0) for t in tiers):
        warnings.append("no tier named in --tier-weights has train-side tasks")
    unnamed = sorted({lv for t in tree.values() for p in t.values() for lv in p} - set(level_w))
    if unnamed:
        warnings.append(f"levels {unnamed} are not named in --level-weights and get no windows")
    tier_w = {t: given.get(t, 0.0) for t in tiers}
    shortfall = {"total": 0, "by_tier": {}, "by_project": {}, "by_level": {}}
    asked, unavailable, task_quota = [], {}, {}
    for tier, q in _lr(args.target_windows, tier_w).items():
        projects = tree[tier]
        pbytes = {p: sum(_bytes(ts) for lv in projects[p].values() for ts in lv.values()) for p in projects}
        pcap = {p: sum(_lcap(ps) for lv, ps in projects[p].items() if level_w.get(lv, 0.0) > 0) for p in projects}
        members = sum(1 for p in projects if pbytes[p] > 0)
        relaxed = members > 0 and args.project_cap * members < 1
        cap = int(np.floor(Fraction(1.0 / members if relaxed else args.project_cap) * q)) if q else 0
        if members and cap * members < q:  # smallest cap that can still place the quota
            cap = -(-q // members)
        if relaxed:
            warnings.append(f"tier {tier}: --project-cap {args.project_cap} is infeasible with {members} "
                            f"projects; relaxed to 1/{members}")
        nominal = _fill(q, pbytes, {p: cap for p in projects})
        placed = _fill(q, pbytes, {p: min(cap, pcap[p]) for p in projects})
        for project in sorted(projects):
            levels = projects[project]
            lw = {lv: level_w.get(lv, 0.0) for lv in levels}
            lnom = _fill(nominal[project], lw, {lv: nominal[project] for lv in levels})
            lplaced = _fill(placed[project], lw, {lv: _lcap(levels[lv]) for lv in levels})
            for lv in sorted(levels):
                profiles = levels[lv]
                cplaced = _fill(lplaced[lv], {p: _bytes(ts) for p, ts in profiles.items()},
                                {p: _cap(ts) for p, ts in profiles.items()})
                for profile, ts in profiles.items():
                    task_quota.update(_fill(cplaced[profile], {t["key"]: t["eligible_bytes"] for t in ts},
                                            {t["key"]: t["capacity"] for t in ts}))
                if lnom[lv] > lplaced[lv]:
                    shortfall["by_level"].setdefault(tier, {}).setdefault(project, {})[lv] = lnom[lv] - lplaced[lv]
            if nominal[project] > 0:
                asked.append(f"{tier}/{project}")
                for lv, w in level_w.items():
                    if w > 0 and not (lv in levels and _lcap(levels[lv])):
                        unavailable.setdefault(lv, []).append(f"{tier}/{project}")
            if nominal[project] > placed[project]:
                shortfall["by_project"].setdefault(tier, {})[project] = nominal[project] - placed[project]
        if q > sum(placed.values()):
            shortfall["by_tier"][tier] = q - sum(placed.values())
    shortfall["total"] = sum(shortfall["by_tier"].values())
    for u in units:
        task_quota.setdefault(u["key"], 0)
    wsum = sum(Fraction(w) for w in level_w.values())
    for lv in sorted(unavailable):
        where = unavailable[lv]
        what = f"level {lv} (weight {level_w[lv]:g}, {float(Fraction(level_w[lv]) / wsum):.1%} of the level weights)"
        if len(where) == len(asked):
            warnings.append(f"{what} has no available train-side tasks; its weight was redistributed "
                            "to the other levels of every project")
        else:
            shown = where[:8] + (["..."] if len(where) > 8 else [])
            warnings.append(f"{what} has no available tasks in {len(where)} of {len(asked)} projects "
                            f"{shown}; its weight there was redistributed to the project's other levels")
    return {"task_quota": task_quota, "shortfall": shortfall, "warnings": warnings,
            "weights": {"tier": {t: float(tier_w[t]) for t in tiers}, "level": level_w,
                        "project_cap": args.project_cap}}
