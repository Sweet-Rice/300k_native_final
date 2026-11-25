"""Budgeted sampling: splitting ``--target-windows`` tier -> project -> level -> profile -> task
(largest remainder, water-filling, project cap)."""
from __future__ import annotations

import argparse
from fractions import Fraction
from typing import Any

import numpy as np


def _largest_remainder(total: int, weights: dict[Any, Any]) -> dict[Any, int]:
    """Split ``total`` in proportion to ``weights`` (exact rationals); remainders go to the largest
    fractional parts, ties to the smallest key."""
    keys = sorted(weights)
    w = {k: Fraction(weights[k]) for k in keys}
    wsum = sum(w.values())
    if total <= 0 or wsum <= 0:
        return {k: 0 for k in keys}
    exact = {k: total * w[k] / wsum for k in keys}
    out = {k: int(exact[k]) for k in keys}  # floor (non-negative)
    for k in sorted(keys, key=lambda k: (-(exact[k] - out[k]), k))[:total - sum(out.values())]:
        out[k] += 1
    return out


def _waterfill(total: int, weights: dict[Any, Any], limits: dict[Any, int]) -> dict[Any, int]:
    """Proportional integer shares of ``total`` with per-key limits; a key at its limit is fixed
    there and the rest is shared again among the others. Keys with weight or limit 0 get 0."""
    alloc = {k: 0 for k in weights}
    active = {k for k in weights if Fraction(weights[k]) > 0 and limits[k] > 0}
    remaining = total
    while remaining > 0 and active:
        share = _largest_remainder(remaining, {k: weights[k] for k in active})
        over = sorted(k for k in active if share[k] >= limits[k])
        if not over:
            for k in active:
                alloc[k] = share[k]
            break
        for k in over:
            alloc[k] = limits[k]
            remaining -= limits[k]
            active.discard(k)
    return alloc


def _cap_windows(frac: float, quota: int, members: int) -> tuple[int, float, bool]:
    """Integer project cap within a tier: (cap windows, cap share used, relaxed?)."""
    relaxed = members > 0 and frac * members < 1
    share = 1.0 / members if relaxed else frac
    cap = int(np.floor(Fraction(share) * quota)) if quota else 0
    if members and cap * members < quota:  # rounding: smallest cap that can still place the quota
        cap = -(-quota // members)
    return cap, share, relaxed


def allocate(units: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Quotas of the train-side tasks for ``--target-windows`` (``units``: one per task with key,
    tier, project, level, profile, eligible_bytes and capacity); see ``notes`` in the result."""
    target = args.target_windows
    warnings: list[str] = []
    profile_w = args.profile_weight_map or {}
    live = [u for u in units if profile_w.get(u["profile"], 1.0) > 0]
    excluded_profiles = sorted({u["profile"] for u in units} - {u["profile"] for u in live})
    level_w_given = args.level_weight_map
    tree: dict[str, dict[str, dict[str, dict[str, list[dict[str, Any]]]]]] = {}
    for u in sorted(live, key=lambda u: u["key"]):
        tree.setdefault(u["tier"], {}).setdefault(u["project"], {}).setdefault(u["level"], {}) \
            .setdefault(u["profile"], []).append(u)

    def level_weight(levels: dict[str, Any], level: str):
        if level_w_given is not None:
            return level_w_given.get(level, 0.0)
        return sum(len(tasks) for tasks in levels[level].values())

    def profile_weight(profile: str, tasks: list[dict[str, Any]]):
        return Fraction(profile_w.get(profile, 1.0)) * sum(t["eligible_bytes"] for t in tasks)

    # Capacity a node can place: tasks reachable through positive weights only.
    def cell_cap(tasks):
        return sum(t["capacity"] for t in tasks if t["eligible_bytes"] > 0)

    def level_cap(profiles):
        return sum(cell_cap(ts) for p, ts in profiles.items() if profile_weight(p, ts) > 0)

    def project_cap(levels):
        return sum(level_cap(ps) for lv, ps in levels.items() if level_weight(levels, lv) > 0)

    tiers = sorted(tree)
    tier_bytes = {t: sum(u["eligible_bytes"] for p in tree[t].values() for lv in p.values()
                         for ts in lv.values() for u in ts) for t in tiers}
    if args.tier_weight_map is not None:
        tier_w = {t: args.tier_weight_map.get(t, 0.0) for t in tiers}
        absent = sorted(set(args.tier_weight_map) - set(tiers))
        if absent:
            warnings.append(f"--tier-weights names tiers with no train-side tasks: {absent}")
        unnamed = sorted(t for t in tiers if t not in args.tier_weight_map)
        if unnamed:
            warnings.append(f"tiers {unnamed} are not named in --tier-weights and get no windows")
        if tiers and not any(tier_w.values()):
            warnings.append("no tier named in --tier-weights has train-side tasks")
    else:
        tier_w = dict(tier_bytes)
    if level_w_given is not None:
        present = {lv for t in tree.values() for p in t.values() for lv in p}
        unnamed = sorted(present - set(level_w_given))
        if unnamed:
            warnings.append(f"levels {unnamed} are not named in --level-weights and get no windows")
    tier_quota = _largest_remainder(target, tier_w)

    quotas: dict[str, Any] = {}
    shortfall = {"total": 0, "by_tier": {}, "by_project": {}, "by_level": {}}
    task_quota: dict[Any, int] = {}
    level_quota: dict[str, dict[str, int]] = {}   # tier -> level -> windows before capacity limits
    level_placed: dict[str, dict[str, int]] = {}  # tier -> level -> windows placed
    asked: list[str] = []                          # "tier/project" with a positive project quota
    unavailable: dict[str, list[str]] = {}         # weighted level -> "tier/project" without capacity
    for tier in tiers:
        projects = tree[tier]
        q = tier_quota[tier]
        pbytes = {p: sum(u["eligible_bytes"] for lv in projects[p].values() for ts in lv.values() for u in ts)
                  for p in projects}
        pcap = {p: project_cap(projects[p]) for p in projects}
        members = sum(1 for p in projects if pbytes[p] > 0)
        cap, share, relaxed = _cap_windows(args.project_cap, q, members)
        if relaxed:
            warnings.append(f"tier {tier}: --project-cap {args.project_cap} is infeasible with {members} "
                            f"projects; relaxed to 1/{members}")
        nominal = _waterfill(q, pbytes, {p: cap for p in projects})
        placed = _waterfill(q, pbytes, {p: min(cap, pcap[p]) for p in projects})
        tq = {"weight": float(tier_w[tier]), "quota": q, "placed": sum(placed.values()),
              "eligible_bytes": tier_bytes[tier], "project_cap": share, "project_cap_windows": cap,
              "project_cap_relaxed": relaxed, "projects": {}}
        for project in sorted(projects):
            levels = projects[project]
            lw = {lv: level_weight(levels, lv) for lv in levels}
            lcap = {lv: level_cap(levels[lv]) for lv in levels}
            lnom = _waterfill(nominal[project], lw, {lv: nominal[project] for lv in levels})
            lplaced = _waterfill(placed[project], lw, lcap)
            pq = {"quota": nominal[project], "placed": placed[project], "capacity": pcap[project],
                  "eligible_bytes": pbytes[project], "levels": {}}
            if nominal[project] > 0:
                asked.append(f"{tier}/{project}")
                for lv, w in (level_w_given or {}).items():
                    if w > 0 and not lcap.get(lv):  # weight redistributed to the project's other levels
                        unavailable.setdefault(lv, []).append(f"{tier}/{project}")
            for lv in sorted(levels):
                level_quota.setdefault(tier, {})[lv] = level_quota.get(tier, {}).get(lv, 0) + lnom[lv]
                level_placed.setdefault(tier, {})[lv] = level_placed.get(tier, {}).get(lv, 0) + lplaced[lv]
                profiles = levels[lv]
                pw = {p: profile_weight(p, ts) for p, ts in profiles.items()}
                cplaced = _waterfill(lplaced[lv], pw, {p: cell_cap(ts) for p, ts in profiles.items()})
                for profile, tasks in profiles.items():
                    tw = {t["key"]: t["eligible_bytes"] for t in tasks}
                    task_quota.update(_waterfill(cplaced[profile], tw, {t["key"]: t["capacity"] for t in tasks}))
                pq["levels"][lv] = {"quota": lnom[lv], "placed": lplaced[lv], "capacity": lcap[lv],
                                    "profiles": {p: cplaced[p] for p in sorted(profiles)}}
                gap = lnom[lv] - lplaced[lv]
                if gap > 0:
                    shortfall["by_level"].setdefault(tier, {}).setdefault(project, {})[lv] = gap
            gap = nominal[project] - placed[project]
            if gap > 0:
                shortfall["by_project"].setdefault(tier, {})[project] = gap
            tq["projects"][project] = pq
        quotas[tier] = tq
        if q - tq["placed"] > 0:
            shortfall["by_tier"][tier] = q - tq["placed"]
    shortfall["total"] = sum(shortfall["by_tier"].values())
    for u in units:
        task_quota.setdefault(u["key"], 0)
    if excluded_profiles:
        warnings.append(f"profiles {excluded_profiles} have weight 0 and get no windows")
    wsum = sum(Fraction(w) for w in (level_w_given or {}).values())
    for lv in sorted(unavailable):
        w = level_w_given[lv]
        where = unavailable[lv]
        what = (f"level {lv} (weight {w:g}, {float(Fraction(w) / wsum):.1%} of the level weights)")
        if len(where) == len(asked):
            warnings.append(f"{what} has no available train-side tasks; its weight was redistributed "
                            "to the other levels of every project")
        else:
            shown = where[:8] + (["..."] if len(where) > 8 else [])
            warnings.append(f"{what} has no available tasks in {len(where)} of {len(asked)} projects "
                            f"{shown}; its weight there was redistributed to the project's other levels")
    level_shares = _level_shares(level_quota, level_placed, level_w_given)
    return {"task_quota": task_quota, "quotas": quotas, "shortfall": shortfall, "warnings": warnings,
            "level_shares": level_shares,
            "weights": {"tier": {t: float(tier_w[t]) for t in tiers},
                        "tier_source": "--tier-weights" if args.tier_weight_map is not None else "eligible_bytes",
                        "level": level_w_given, "level_source": ("--level-weights" if level_w_given is not None
                                                                 else "tasks per level in each project"),
                        "profile": profile_w, "profile_default": 1.0, "project_cap": args.project_cap},
            "notes": (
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
                "project or tier).")}


def _level_shares(level_quota: dict[str, dict[str, int]], level_placed: dict[str, dict[str, int]],
                  level_w: dict[str, float] | None) -> dict[str, Any]:
    """Requested (normalised --level-weights, else quota share) versus achieved share of the
    placed windows per ladder level, overall and per tier."""
    def table(quota: dict[str, int], placed: dict[str, int]) -> dict[str, Any]:
        levels = sorted(set(quota) | set(placed) | {lv for lv, w in (level_w or {}).items() if w > 0})
        req_w = ({lv: Fraction(level_w.get(lv, 0.0)) for lv in levels} if level_w is not None
                 else {lv: Fraction(quota.get(lv, 0)) for lv in levels})
        req_sum, total = sum(req_w.values()), sum(placed.values())
        rows = {}
        for lv in levels:
            requested = float(req_w[lv] / req_sum) if req_sum else None
            achieved = placed.get(lv, 0) / total if total else None
            rows[lv] = {"requested": None if requested is None else round(requested, 6),
                        "achieved": None if achieved is None else round(achieved, 6),
                        "deviation": (None if requested is None or achieved is None
                                      else round(achieved - requested, 6)),
                        "quota": quota.get(lv, 0), "placed": placed.get(lv, 0)}
        return {"placed": total, "levels": rows}

    overall_q: dict[str, int] = {}
    overall_p: dict[str, int] = {}
    for tier in level_quota:
        for lv, n in level_quota[tier].items():
            overall_q[lv] = overall_q.get(lv, 0) + n
        for lv, n in level_placed[tier].items():
            overall_p[lv] = overall_p.get(lv, 0) + n
    return {"overall": table(overall_q, overall_p),
            "by_tier": {t: table(level_quota[t], level_placed[t]) for t in sorted(level_quota)},
            "notes": ("Share of the placed train+seen windows per ladder level. requested: the "
                      "normalised --level-weights (or, without them, the level's share of the "
                      "per-project quotas before capacity limits); achieved: placed / total placed; "
                      "deviation = achieved - requested. quota: windows asked of the level before "
                      "capacity limits (a level without tasks in a project is asked nothing there); "
                      "placed: after soft redistribution between the levels of a project.")}
