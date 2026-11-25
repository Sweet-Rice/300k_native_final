#!/usr/bin/env python3
"""Run the B0 bit-statistics baseline over the fixed monitoring windows and score it.

For each split in ``--splits`` and each level, B0 (``harness.vit.baseline``) predicts the windows
chosen by ``harness.vit.data.monitor_sets`` (``--per-level`` per level, ``--seed``; L0 of a split
without L0 comes from ``heldout_programs``) and ``harness.vit.metrics`` scores them. Writes a JSON
results file at ``--out`` and a markdown table next to it (same name, ``.md``), and prints the
table. Instruction-level metrics use oracle (true) starts and lengths.

``--tune`` instead runs the hyperparameter search on a sample of the ``train`` split only:
coordinate descent over ``GRID`` from ``DEFAULT_PARAMS``, objective = mean over levels of
(field-type macro-F1 + field F1 + exact-format rate) / 3; then ``cluster_split_gain`` alone over
``CLUSTER_GRID``, objective = mean clustering ARI over levels. It writes the log to ``--out`` and prints
the best parameters, which are then copied into ``harness.vit.baseline.DEFAULT_PARAMS`` by hand.

The dataset directory is ``--data`` or ``$AD_TRAIN_DATA``. Runs on CPU with ``--jobs`` processes.

Exit status: 0 on success, 2 on bad arguments or inputs.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from harness.vit.baseline import DEFAULT_PARAMS, B0Params, predict_batch
from harness.vit.data import (
    DATA_ENV, LEVELS, SPLITS, WindowSet, load_split, monitor_indices, monitor_sets, resolve_data_dir,
)
from harness.vit.metrics import MetricAccumulator, render_markdown, score_batch

TEST_SPLITS = ("seen", "heldout_encodings", "heldout_programs", "heldout_both")
RESULTS_FORMAT = "ad-b0-results/1"

# Coordinate-descent grid for --tune (values tried per parameter, the default included).
GRID: dict[str, tuple[Any, ...]] = {
    "split_score": ("mi_sum", "gain_ratio"),
    "split_gain": (1.0, 2.0, 4.0, 6.0, 8.0, 16.0),
    "min_split": (2, 4, 8),
    "min_stats": (2, 4, 8),
    "fixed_entropy": (0.0, 0.1, 0.25, 0.4, 0.6),
    "field_nmi": (0.35, 0.5, 0.7, 0.9, 1.01),
    "adjacent_nmi": (0.0, 0.05, 0.1, 0.2, 1.01),
    "fixed_runs": (False, True),
    "reg_min_width": (2, 3, 4),
    "reg_max_width": (5, 6, 7, 8, 12),
    "reg_min_entropy": (0.1, 0.2, 0.35, 0.5),
}


CLUSTER_GRID: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class UsageError(Exception):
    """Invalid arguments or inputs (exit code 2)."""


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="eval_b0.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, metavar="DIR", help=f"dataset directory (default ${DATA_ENV})")
    p.add_argument("--out", type=Path, required=True, metavar="JSON",
                   help="results JSON (the markdown table goes next to it as .md)")
    p.add_argument("--splits", nargs="+", default=list(TEST_SPLITS), choices=SPLITS)
    p.add_argument("--per-level", type=int, default=2000, help="monitoring windows per level")
    p.add_argument("--seed", type=int, default=0, help="monitoring-window seed")
    p.add_argument("--jobs", type=int, default=6, help="worker processes")
    p.add_argument("--batch-size", type=int, default=32, help="windows per worker task")
    p.add_argument("--tune", action="store_true", help="grid-search B0 on a train sample instead")
    p.add_argument("--tune-per-level", type=int, default=60, help="train windows per level for --tune")
    p.add_argument("--tune-seed", type=int, default=1234)
    p.add_argument("--tune-passes", type=int, default=2, help="coordinate-descent passes")
    args = p.parse_args(argv)
    if args.per_level < 1 or args.jobs < 1 or args.batch_size < 1 or args.tune_per_level < 1:
        raise UsageError("--per-level, --jobs, --batch-size and --tune-per-level must be positive")
    try:
        args.data = resolve_data_dir(args.data)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    return args


# --------------------------------------------------------------------------- workers

_SETS: dict[Any, WindowSet] = {}     # filled before the pool forks


def _score(task: tuple[Any, np.ndarray, dict[str, Any]]) -> tuple[Any, int, dict[str, Any]]:
    """Predict and score one batch of one level of ``_SETS[key]``; returns raw counts."""
    key, ix, params = task
    batch = _SETS[key].batch(ix)
    pred = predict_batch(batch, B0Params(**params))
    level = int(batch["level"][0])
    return key, level, score_batch(batch, pred["field_type"], pred["field"], None, pred["cluster"])


def _tasks(key: Any, windows: WindowSet, batch_size: int, params: B0Params):
    params_d = params.as_dict()
    for ix in windows.by_level():
        for lo in range(0, len(ix), batch_size):
            yield key, ix[lo:lo + batch_size], params_d


def _pool(jobs: int):
    return mp.get_context("fork").Pool(jobs)


# --------------------------------------------------------------------------- evaluation

def evaluate(args: argparse.Namespace) -> int:
    t_all = time.perf_counter()
    sources: dict[str, dict[str, str]] = {}
    for split in args.splits:
        t0 = time.perf_counter()
        sets = monitor_sets(args.data, split, seed=args.seed, per_level=args.per_level)
        sources[split] = {f"L{k}": ws.split for k, ws in sets.items()}
        for k, ws in sets.items():
            _SETS[(split, k)] = ws
        log(f"{split}: monitoring windows " + ", ".join(f"L{k} {len(ws)}" for k, ws in sets.items())
            + f" ({time.perf_counter() - t0:.1f} s)")
    tasks = []
    for (split, k), ws in _SETS.items():
        for lo in range(0, len(ws), args.batch_size):
            tasks.append(((split, k), np.arange(lo, min(lo + args.batch_size, len(ws))),
                          DEFAULT_PARAMS.as_dict()))
    accs = {split: MetricAccumulator() for split in args.splits}
    t0 = time.perf_counter()
    with _pool(args.jobs) as pool:
        for done, ((split, _), level, counts) in enumerate(
                pool.imap_unordered(_score, tasks, chunksize=1), 1):
            accs[split].add_counts(level, counts)
            if done % 100 == 0:
                log(f"  {done}/{len(tasks)} batches, {time.perf_counter() - t0:.0f} s")
    run_s = time.perf_counter() - t0
    windows = sum(len(ws) for ws in _SETS.values())

    results = {split: accs[split].result() for split in args.splits}
    doc = {
        "format": RESULTS_FORMAT,
        "baseline": "B0 bit statistics (harness.vit.baseline)",
        "data": str(args.data),
        "boundaries": "oracle: instruction-level metrics use the true starts and lengths",
        "params": DEFAULT_PARAMS.as_dict(),
        "params_chosen_on": "train split sample only (scripts/eval_b0.py --tune)",
        "monitor_seed": args.seed,
        "per_level": args.per_level,
        "sources": sources,
        "windows": windows,
        "runtime_s": round(run_s, 1),
        "jobs": args.jobs,
        "splits": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    md = render_report(doc)
    args.out.with_suffix(".md").write_text(md)
    print(md)
    log(f"{windows} windows in {run_s:.0f} s with {args.jobs} jobs "
        f"(total {time.perf_counter() - t_all:.0f} s); wrote {args.out} and "
        f"{args.out.with_suffix('.md')}")
    return 0


def render_report(doc: dict[str, Any]) -> str:
    lines = [
        "# B0 bit-statistics baseline",
        "",
        f"Data: `{doc['data']}`. Monitoring windows: up to {doc['per_level']} per level, seed "
        f"{doc['monitor_seed']} (`harness.vit.data.monitor_sets`). {doc['windows']} windows, "
        f"{doc['runtime_s']} s on CPU with {doc['jobs']} processes.",
        "",
        "**Oracle boundaries.** There is no segmentation decoder yet. B0 is given the true starts and "
        "lengths, and every instruction-level metric (field F1, exact-format rate, length accuracy, "
        "clustering ARI) is computed on the true instructions. Boundary F1 and shift consistency are "
        "not computed. Cut instructions count in the per-bit metrics only.",
        "",
        "**Length accuracy is n/a for B0**: it is given the true lengths. Note the length shortcut "
        "(model.md): the low bits of a start row predict length on about 85% of start rows, so a "
        "model's length accuracy overstates what a real ISA would give.",
        "",
        "**Not-code** is predicted for every row owned by no true instruction, so B0's not-code F1 "
        "is near 1 by construction (only head rows of cut instructions are wrong). The 3-class "
        "code-only macro-F1 column excludes that class.",
        "",
        "**Fields** are scored against `field_id` as stored: opcode, funct and fixed-mask bits carry "
        "separate ids, so an instruction usually has 2-5 fixed fields. The `fixed merged` columns "
        "score with all fixed bits of an instruction as one field on both sides.",
        "",
        "**Clusters** are the leaves of B0's decoding tree grown with `cluster_split_gain` "
        "(grouping by fixed-bit values); ARI is against `instr_class`, per window, averaged.",
        "",
        "Parameters (chosen on a `train` sample only, by `scripts/eval_b0.py --tune`, objective = "
        "mean over levels of (type macro-F1 + field F1 + exact-format rate) / 3; "
        "`cluster_split_gain` by mean ARI; logs in `b0-train-4seed-tuning*.json`): "
        + ", ".join(f"`{k}`={v}" for k, v in doc["params"].items()) + ".",
        "",
    ]
    for split, results in doc["splits"].items():
        notes = {lv: f"from {src}" for lv, src in doc["sources"][split].items() if src != split}
        lines.append(render_markdown(results, title=split, notes=notes))
    return "\n".join(lines)


# --------------------------------------------------------------------------- tuning

def _objective(result: dict[str, Any]) -> float:
    vals = []
    for r in result.values():
        vals.append((r["field_type"]["macro_f1"] + r["field"]["f1"]
                     + (r["exact_format"]["rate"] or 0.0)) / 3)
    return float(np.mean(vals))


def tune(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    full = load_split(args.data, "train")
    chosen = monitor_indices(full, seed=args.tune_seed, per_level=args.tune_per_level)
    sample = full.subset(np.concatenate([chosen[k] for k in range(LEVELS)]))
    del full
    _SETS["train"] = sample
    log(f"train sample: {len(sample)} windows, levels {sample.level_counts()} "
        f"({time.perf_counter() - t0:.1f} s)")
    cache: dict[str, dict[str, Any]] = {}

    def run(configs: list[B0Params], pool) -> list[float]:
        todo = [c for c in configs if json.dumps(c.as_dict(), sort_keys=True) not in cache]
        tasks, owner = [], []
        for i, c in enumerate(todo):
            for t in _tasks("train", sample, args.batch_size, c):
                tasks.append(t)
                owner.append(i)
        accs = [MetricAccumulator() for _ in todo]
        for i, (_, level, counts) in zip(owner, pool.imap(_score, tasks, chunksize=1)):
            accs[i].add_counts(level, counts)
        for c, acc in zip(todo, accs):
            res = acc.result()
            cache[json.dumps(c.as_dict(), sort_keys=True)] = {
                "params": c.as_dict(), "objective": _objective(res),
                "by_level": {lv: {"macro_f1": r["field_type"]["macro_f1"], "field_f1": r["field"]["f1"],
                                  "exact_format": r["exact_format"]["rate"],
                                  "ari": r["clustering"]["ari"]} for lv, r in res.items()}}
        return [cache[json.dumps(c.as_dict(), sort_keys=True)]["objective"] for c in configs]

    best = DEFAULT_PARAMS
    with _pool(args.jobs) as pool:
        best_score = run([best], pool)[0]
        log(f"start {best_score:.4f} {best.as_dict()}")
        for sweep in range(args.tune_passes):
            changed = False
            for name, values in GRID.items():
                configs = [replace(best, **{name: v}) for v in values]
                scores = run(configs, pool)
                i = int(np.argmax(scores))
                log(f"pass {sweep} {name}: " + ", ".join(f"{v}={s:.4f}" for v, s in zip(values, scores)))
                if scores[i] > best_score + 1e-9:
                    best, best_score, changed = configs[i], scores[i], True
            if not changed:
                break
        # The clustering threshold only changes clusters: a separate sweep, objective = mean ARI.
        configs = [replace(best, cluster_split_gain=v) for v in CLUSTER_GRID]
        run(configs, pool)
        aris = [float(np.mean([r["ari"] for r in
                               cache[json.dumps(c.as_dict(), sort_keys=True)]["by_level"].values()]))
                for c in configs]
        log("cluster_split_gain: " + ", ".join(f"{v}={a:.4f}" for v, a in zip(CLUSTER_GRID, aris)))
        best = configs[int(np.argmax(aris))]
    doc = {"format": "ad-b0-tuning/1", "data": str(args.data), "split": "train",
           "sample_windows": len(sample), "per_level": args.tune_per_level, "seed": args.tune_seed,
           "objective": "mean over levels of (field-type macro-F1 + field F1 + exact-format rate) / 3",
           "grid": {k: list(v) for k, v in GRID.items()}, "cluster_grid": list(CLUSTER_GRID),
           "cluster_objective": "mean over levels of the clustering ARI (cluster_split_gain only)",
           "start": DEFAULT_PARAMS.as_dict(), "best": best.as_dict(),
           "best_objective": best_score, "evaluated": sorted(cache.values(), key=lambda r: -r["objective"]),
           "runtime_s": round(time.perf_counter() - t0, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"best": best.as_dict(), "objective": best_score,
                      "by_level": cache[json.dumps(best.as_dict(), sort_keys=True)]["by_level"]}, indent=1))
    log(f"{len(cache)} configurations in {doc['runtime_s']} s; wrote {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except UsageError as exc:
        log(f"error: {exc}")
        return 2
    try:
        return tune(args) if args.tune else evaluate(args)
    except ValueError as exc:
        log(f"error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
