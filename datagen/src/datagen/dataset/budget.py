"""Window quotas: --target-windows split tier -> project -> level -> profile -> task
(largest remainder, water-filling, project cap)."""
from __future__ import annotations

import argparse
from fractions import Fraction
from typing import Any

import numpy as np

NOTES = (
    "Tier quotas split --target-windows by tier weight (largest remainder, ties to the "
    "smaller name). In a tier, projects share by eligible code bytes, each at most "
    "project_cap_windows (water-filling); in a project, levels share by level weight; in "
    "a level, profiles by profile weight x eligible bytes; in a (level, profile) cell, "
    "tasks by eligible bytes. No task is asked for more than its capacity (windows "
    "sample_disjoint realises); unfilled quota moves to other tasks of the cell, then "
    "cells of the project, then projects of the tier (under the cap); the rest is "
    "shortfall. Tier weights and the project cap are hard; level weights are soft: a "
    "level that cannot fill its share (or has no tasks in a project) passes the rest "
    "to the project's other levels in proportion to their weights, so achieved level "
    "shares can differ from the requested ones (level_shares). quota = share before "
    "capacity limits, placed = after. shortfall.by_tier sums to total; by_project and "
    "by_level are deficits against quota (partly or wholly covered elsewhere in the "
    "project or tier).")
LEVEL_SHARE_NOTES = (
    "Share of the placed train+seen windows per ladder level. requested: the "
    "normalised --level-weights (or, without them, the level's share of the "
    "per-project quotas before capacity limits); achieved: placed / total placed; "
    "deviation = achieved - requested. quota: windows asked of the level before "
    "capacity limits (a level without tasks in a project is asked nothing there); "
    "placed: after soft redistribution between the levels of a project.")


def _largest_remainder(total: int, weights: dict[Any, Any]) -> dict[Any, int]:
    """Split ``total`` in proportion to ``weights`` (exact); remainders to the largest fractions,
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


def _waterfill(total: int, weights: dict[Any, Any], limits: dict[Any, int]) -> dict[Any, int]:
    """Proportional shares of ``total`` under per-key limits; a key at its limit is fixed and the
    rest is shared again. Keys with weight or limit 0 get 0."""
    alloc = {k: 0 for k in weights}
    active = {k for k in weights if Fraction(weights[k]) > 0 and limits[k] > 0}
    while total > 0 and active:
        share = _largest_remainder(total, {k: weights[k] for k in active})
        over = sorted(k for k in active if share[k] >= limits[k])
        if not over:
            alloc.update({k: share[k] for k in active})
            break
        for k in over:
            alloc[k] = limits[k]
            total -= limits[k]
            active.discard(k)
    return alloc


def _cap_windows(frac: float, quota: int, members: int) -> tuple[int, float, bool]:
    """Project cap within a tier: (cap windows, cap share, relaxed?)."""
    relaxed = members > 0 and frac * members < 1
    share = 1.0 / members if relaxed else frac
    cap = int(np.floor(Fraction(share) * quota)) if quota else 0
    if members and cap * members < quota:  # smallest cap that can still place the quota
        cap = -(-quota // members)
    return cap, share, relaxed


def _cell_bytes(tasks):
    return sum(t["eligible_bytes"] for t in tasks)


def _cell_cap(tasks):
    return sum(t["capacity"] for t in tasks if t["eligible_bytes"] > 0)


def _level_cap(profiles):
    return sum(_cell_cap(ts) for ts in profiles.values() if _cell_bytes(ts) > 0)


def _project_windows(levels, quota: int, placed: int, level_w, out: dict) -> dict[str, Any]:
    """Split one project's windows over its levels, profiles and tasks (``out``: task quotas)."""
    lw = {lv: level_w.get(lv, 0.0) for lv in levels}
    lcap = {lv: _level_cap(levels[lv]) for lv in levels}
    lnom = _waterfill(quota, lw, {lv: quota for lv in levels})
    lplaced = _waterfill(placed, lw, lcap)
    rows = {}
    for lv in sorted(levels):
        profiles = levels[lv]
        cplaced = _waterfill(lplaced[lv], {p: _cell_bytes(ts) for p, ts in profiles.items()},
                             {p: _cell_cap(ts) for p, ts in profiles.items()})
        for profile, tasks in profiles.items():
            out.update(_waterfill(cplaced[profile], {t["key"]: t["eligible_bytes"] for t in tasks},
                                  {t["key"]: t["capacity"] for t in tasks}))
        rows[lv] = {"quota": lnom[lv], "placed": lplaced[lv], "capacity": lcap[lv],
                    "profiles": {p: cplaced[p] for p in sorted(profiles)}}
    return rows


def _tier_windows(tier, projects, q, args, out, acc) -> dict[str, Any]:
    """One tier: projects share ``q`` by eligible bytes under the project cap."""
    pbytes = {p: sum(_cell_bytes(ts) for lv in projects[p].values() for ts in lv.values()) for p in projects}
    pcap = {p: sum(_level_cap(ps) for lv, ps in projects[p].items() if args.level_weight_map.get(lv, 0.0) > 0)
            for p in projects}
    members = sum(1 for p in projects if pbytes[p] > 0)
    cap, share, relaxed = _cap_windows(args.project_cap, q, members)
    if relaxed:
        acc["warnings"].append(f"tier {tier}: --project-cap {args.project_cap} is infeasible with {members} "
                               f"projects; relaxed to 1/{members}")
    nominal = _waterfill(q, pbytes, {p: cap for p in projects})
    placed = _waterfill(q, pbytes, {p: min(cap, pcap[p]) for p in projects})
    tq = {"weight": float(args.tier_weight_map.get(tier, 0.0)), "quota": q, "placed": sum(placed.values()),
          "eligible_bytes": sum(pbytes.values()), "project_cap": share, "project_cap_windows": cap,
          "project_cap_relaxed": relaxed, "projects": {}}
    for project in sorted(projects):
        levels = projects[project]
        rows = _project_windows(levels, nominal[project], placed[project], args.level_weight_map, out)
        if nominal[project] > 0:
            acc["asked"].append(f"{tier}/{project}")
            for lv, w in args.level_weight_map.items():
                if w > 0 and not rows.get(lv, {}).get("capacity"):
                    acc["unavailable"].setdefault(lv, []).append(f"{tier}/{project}")
        for lv, row in rows.items():
            for name, key in (("quota", "level_quota"), ("placed", "level_placed")):
                acc[key].setdefault(tier, {})[lv] = acc[key].get(tier, {}).get(lv, 0) + row[name]
            if row["quota"] > row["placed"]:
                acc["shortfall"]["by_level"].setdefault(tier, {}).setdefault(project, {})[lv] = \
                    row["quota"] - row["placed"]
        if nominal[project] > placed[project]:
            acc["shortfall"]["by_project"].setdefault(tier, {})[project] = nominal[project] - placed[project]
        tq["projects"][project] = {"quota": nominal[project], "placed": placed[project], "capacity": pcap[project],
                                   "eligible_bytes": pbytes[project], "levels": rows}
    if q > tq["placed"]:
        acc["shortfall"]["by_tier"][tier] = q - tq["placed"]
    return tq


def _weight_warnings(tree, args) -> list[str]:
    tiers, given = sorted(tree), args.tier_weight_map
    warnings = []
    if sorted(set(given) - set(tiers)):
        warnings.append(f"--tier-weights names tiers with no train-side tasks: {sorted(set(given) - set(tiers))}")
    if [t for t in tiers if t not in given]:
        warnings.append(f"tiers {[t for t in tiers if t not in given]} are not named in --tier-weights "
                        "and get no windows")
    if tiers and not any(given.get(t, 0.0) for t in tiers):
        warnings.append("no tier named in --tier-weights has train-side tasks")
    unnamed = sorted({lv for t in tree.values() for p in t.values() for lv in p} - set(args.level_weight_map))
    if unnamed:
        warnings.append(f"levels {unnamed} are not named in --level-weights and get no windows")
    return warnings


def _unavailable_warnings(acc, level_w) -> None:
    wsum = sum(Fraction(w) for w in level_w.values())
    asked = acc["asked"]
    for lv in sorted(acc["unavailable"]):
        where = acc["unavailable"][lv]
        what = f"level {lv} (weight {level_w[lv]:g}, {float(Fraction(level_w[lv]) / wsum):.1%} of the level weights)"
        if len(where) == len(asked):
            acc["warnings"].append(f"{what} has no available train-side tasks; its weight was redistributed "
                                   "to the other levels of every project")
        else:
            shown = where[:8] + (["..."] if len(where) > 8 else [])
            acc["warnings"].append(f"{what} has no available tasks in {len(where)} of {len(asked)} projects "
                                   f"{shown}; its weight there was redistributed to the project's other levels")


def allocate(units: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Quotas of the train-side tasks (``units``: key, tier, project, level, profile, eligible_bytes,
    capacity) for --target-windows; see NOTES."""
    tree: dict[str, Any] = {}
    for u in sorted(units, key=lambda u: u["key"]):
        tree.setdefault(u["tier"], {}).setdefault(u["project"], {}).setdefault(u["level"], {}) \
            .setdefault(u["profile"], []).append(u)
    tiers = sorted(tree)
    tier_w = {t: args.tier_weight_map.get(t, 0.0) for t in tiers}
    acc: dict[str, Any] = {"warnings": _weight_warnings(tree, args), "asked": [], "unavailable": {},
                           "level_quota": {}, "level_placed": {},
                           "shortfall": {"total": 0, "by_tier": {}, "by_project": {}, "by_level": {}}}
    tier_quota = _largest_remainder(args.target_windows, tier_w)
    task_quota: dict[Any, int] = {}
    quotas = {t: _tier_windows(t, tree[t], tier_quota[t], args, task_quota, acc) for t in tiers}
    acc["shortfall"]["total"] = sum(acc["shortfall"]["by_tier"].values())
    for u in units:
        task_quota.setdefault(u["key"], 0)
    _unavailable_warnings(acc, args.level_weight_map)
    return {"task_quota": task_quota, "quotas": quotas, "shortfall": acc["shortfall"], "warnings": acc["warnings"],
            "level_shares": _level_shares(acc["level_quota"], acc["level_placed"], args.level_weight_map),
            "weights": {"tier": {t: float(tier_w[t]) for t in tiers}, "tier_source": "--tier-weights",
                        "level": args.level_weight_map, "level_source": "--level-weights",
                        "profile": {}, "profile_default": 1.0, "project_cap": args.project_cap},
            "notes": NOTES}


def _share_table(quota: dict[str, int], placed: dict[str, int], level_w: dict[str, float]) -> dict[str, Any]:
    levels = sorted(set(quota) | set(placed) | {lv for lv, w in level_w.items() if w > 0})
    req_w = {lv: Fraction(level_w.get(lv, 0.0)) for lv in levels}
    req_sum, total = sum(req_w.values()), sum(placed.values())
    rows = {}
    for lv in levels:
        requested = round(float(req_w[lv] / req_sum), 6) if req_sum else None
        achieved = round(placed.get(lv, 0) / total, 6) if total else None
        # deviation from the unrounded values, as before
        dev = (None if requested is None or achieved is None
               else round(placed.get(lv, 0) / total - float(req_w[lv] / req_sum), 6))
        rows[lv] = {"requested": requested, "achieved": achieved, "deviation": dev,
                    "quota": quota.get(lv, 0), "placed": placed.get(lv, 0)}
    return {"placed": total, "levels": rows}


def _level_shares(level_quota, level_placed, level_w) -> dict[str, Any]:
    """Requested versus achieved share of the placed windows per level, overall and per tier."""
    overall_q: dict[str, int] = {}
    overall_p: dict[str, int] = {}
    for tier in level_quota:
        for lv, n in level_quota[tier].items():
            overall_q[lv] = overall_q.get(lv, 0) + n
        for lv, n in level_placed[tier].items():
            overall_p[lv] = overall_p.get(lv, 0) + n
    return {"overall": _share_table(overall_q, overall_p, level_w),
            "by_tier": {t: _share_table(level_quota[t], level_placed[t], level_w) for t in sorted(level_quota)},
            "notes": LEVEL_SHARE_NOTES}
