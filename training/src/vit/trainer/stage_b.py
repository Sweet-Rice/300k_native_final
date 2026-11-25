"""Stage B: supervised fine-tuning of encoder and heads on one or more datasets, with optional
datasets joining mid-run through --data-feed (see training/README.md)."""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from vit.data import LEVELS, STAGE_B_KEYS, MultiSplit, monitor_windows, open_compact_split
from vit.model import ViTConfig, ViTEncoder
from vit.train import (
    TERMS, StageBMonitor, batch_to, checkpoint_path, evaluate_stage_b_monitor, load_encoder_weights,
    model_from_config, save_atomic, stage_b_train_step,
)

from . import loop
from .checkpoint import (
    CKPT_FORMAT_B, MODEL_FORMAT, load_resume, optimizer_record, restore_progress, save_step,
)
from .config import UsageError, describe_curriculum, describe_schedule, jsonable
from .schedule import level_shares, make_sampler, step_lr

DEFAULT_CACHE_ROOT = Path("runs/cache")   # label caches built by this run: DEFAULT_CACHE_ROOT/<dataset name>

def _rss_gib() -> dict[str, float]:
    """Resident set size now and at its peak (VmRSS, VmHWM), GiB. Includes the pages of the
    memory-mapped label cache this process has touched (file-backed, so the kernel can drop
    them)."""
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    out["rss" if line.startswith("VmRSS") else "rss_peak"] = int(line.split()[1]) / 2**20
    except OSError:
        pass
    return out


def _f(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _eval_line(res: dict[str, Any]) -> str:
    lo, su = res["losses"]["all"], res["summary"]["all"]
    alt = [f"{th}: {_f(v['all']['exact_format'])}" for th, v in res["by_threshold"].items()
           if float(th) != res["threshold"]]
    levels = "  ".join(f"{k} {_f(v['exact_format'])}" for k, v in res["summary"].items() if k != "all")
    return (f"loss {lo['total']:.4f} (type {lo['type']:.4f} group {lo['group']:.4f} start "
            f"{lo['start']:.4f} len {lo['len']:.4f} supcon {lo['supcon']:.4f}); oracle boundaries: "
            f"type macro-F1 {_f(su['type_macro_f1'])}, field F1 {_f(su['field_f1'])}, exact-format "
            f"{_f(su['exact_format'])}" + (f" (threshold {', '.join(alt)})" if alt else "")
            + f", length acc {_f(su['length_acc'])}, ARI {_f(su['ari'])}; exact-format per level "
            f"{levels}")


def fresh_stage_b_model(args: argparse.Namespace, rows: int,
                        model_overrides: dict[str, Any] | None = None) -> tuple[ViTEncoder, str]:
    """The model a fresh Stage B run starts from, and a description of it: every parameter
    initialized from ``--seed`` (no masked-patch head, dropout 0), then the embedding and encoder
    replaced by ``--encoder``'s weights if given. Heads keep their fresh initialization."""
    torch.manual_seed(args.seed)
    cfg = ViTConfig(**{"rows": rows, "dropout": 0.0, "masked_patch_head": False,
                       **(model_overrides or {})})
    model = ViTEncoder(cfg)
    if args.init_model is not None:
        blob = torch.load(args.init_model, map_location="cpu", weights_only=False)
        if blob.get("format") != MODEL_FORMAT or blob.get("stage") != "B":
            raise UsageError(f"--init-model: {args.init_model} is not a Stage B model.pt")
        try:
            model.load_state_dict(blob["state"])
        except RuntimeError as exc:
            raise UsageError(f"--init-model: {exc}") from None
        return model, (f"full weights from {args.init_model} (stage B, step {blob.get('step', '?')}); "
                       "optimizer and schedule fresh")
    if args.encoder is None:
        return model, f"random init (no pretraining), seed {args.seed}"
    try:
        enc = load_encoder_weights(model, args.encoder)
    except (ValueError, KeyError) as exc:
        raise UsageError(f"--encoder: {exc}") from None
    return model, (f"encoder weights from {args.encoder} (stage {enc.get('stage', '?')}, step "
                   f"{enc.get('step', '?')}); heads fresh (seed {args.seed})")


def _dataset_meta(path: Path) -> dict[str, Any]:
    return json.loads((Path(path) / "dataset.json").read_text())


def check_dataset(path: Path, meta: dict[str, Any], ref: dict[str, Any] | None,
                  eval_meta: dict[str, Any] | None) -> None:
    """Refuse (ValueError) a training dataset that cannot join the others: record format, window
    bytes or max_chunks differ from ``ref`` (the first dataset's dataset.json), or its hold-out
    groups/projects do not cover ``eval_meta``'s (the --eval-data set; launch_ext100k.sh's check)."""
    if ref is not None:
        for what, get in (("format", lambda m: m.get("format")),
                          ("record_format", lambda m: m.get("record_format")),
                          ("window_bytes", lambda m: m.get("parameters", {}).get("window_bytes")),
                          ("max_chunks", lambda m: m.get("parameters", {}).get("max_chunks"))):
            if get(meta) != get(ref):
                raise ValueError(f"dataset {path}: {what} {get(meta)} differs from the first "
                                 f"dataset's {get(ref)}")
    if eval_meta is not None:
        for kind in ("groups", "projects"):
            mine = set(meta.get("holdout_sets", {}).get(kind, []))
            theirs = set(eval_meta.get("holdout_sets", {}).get(kind, []))
            if theirs - mine:
                raise ValueError(f"dataset {path}: does not hold out {len(theirs - mine)} of the "
                                 f"eval data's held-out {kind} ({sorted(theirs - mine)[:5]}...); "
                                 "it would train on evaluation programs")
    if not int(meta.get("counts", {}).get("train", {}).get("windows", 0)):
        raise ValueError(f"dataset {path}: no train windows")


def open_train_part(path: Path, args: argparse.Namespace) -> Any:
    """The train split of one dataset as a CompactSplit: ``--cache`` for the single --data
    dataset if given, else a matching cache under ``--cache-root``/<name> (read-only), else built
    or reused under runs/cache/<name>. (A --data-feed dataset never uses ``--cache``: that cache
    belongs to --data, and opening another dataset from it is refused.)"""
    progress = lambda m: print(m, flush=True)  # noqa: E731
    if args.cache is not None and Path(path).resolve() == args.data.resolve():
        return open_compact_split(path, "train", args.cache, args.shards,
                                  workers=args.cache_workers, progress=progress)
    name = Path(path).resolve().name
    tag = "train" if args.shards is None else f"train-shards-{','.join(map(str, args.shards))}"
    if args.cache_root is not None and (args.cache_root / name / tag / "cache.json").is_file():
        try:
            return open_compact_split(path, "train", args.cache_root / name, args.shards,
                                      workers=args.cache_workers, progress=progress)
        except ValueError as exc:
            print(f"note: not using {args.cache_root / name}: {exc}", flush=True)
    return open_compact_split(path, "train", DEFAULT_CACHE_ROOT / name, args.shards,
                              workers=args.cache_workers, progress=progress)


def union_monitor_windows(paths: Sequence[Path], split: str, per_level: int) -> dict[int, Any]:
    """``monitor_windows`` of ``split`` over several datasets: ``per_level`` windows per level
    shared among them by their window counts in ``split`` (largest remainder); one dataset gives
    exactly ``monitor_windows``."""
    if len(paths) == 1:
        return monitor_windows(paths[0], split, STAGE_B_KEYS, seed=0, per_level=per_level)
    sizes = np.array([int(_dataset_meta(p)["counts"].get(split, {}).get("windows", 0)) for p in paths],
                     dtype=np.float64)
    if sizes.sum() <= 0:
        return {}
    raw = per_level * sizes / sizes.sum()
    take = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - take), kind="stable")[:per_level - take.sum()]:
        take[i] += 1
    out: dict[int, Any] = {}
    for p, n in zip(paths, take):
        if n <= 0:
            continue
        for k, ws in monitor_windows(p, split, STAGE_B_KEYS, seed=0, per_level=int(n)).items():
            if k not in out:
                out[k] = ws
            else:
                old = out[k]
                out[k] = type(ws)(old.split, old.meta,
                                  {a: np.concatenate([old.arrays[a], ws.arrays[a]]) for a in old.arrays},
                                  np.concatenate([old.source, ws.source]))
    return dict(sorted(out.items()))


def _describe_part(d: dict[str, Any]) -> str:
    return (f"{d['path']}: {d['windows']:,} windows, per level "
            + ", ".join(f"L{k} {n:,}" for k, n in enumerate(d["by_level"])) + f" (cache {d['cache']})")


def read_feed(path: Path | None) -> list[Path]:
    """Dataset dirs listed in the --data-feed file (blank lines and '#' comments skipped)."""
    if path is None or not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(Path(line))
    return out



def run_stage_b(args: argparse.Namespace, model_overrides: dict[str, Any] | None = None) -> int:
    """Stage B fine-tuning. ``model_overrides`` (tests only) changes ViTConfig fields of a fresh
    run; a resumed run takes its config from the checkpoint. Returns the exit status."""
    torch.set_num_threads(args.threads)
    device = args.device
    resume_path, ckpt = load_resume(args, "B")
    # Datasets: (path, joined_at_step). A checkpoint's list is replayed exactly; its step-0 datasets
    # must be --data's.
    joins: list[tuple[Path, int]] = [(d, 0) for d in args.datasets]
    if ckpt is not None and ckpt.get("datasets"):
        saved_joins = [(Path(d["path"]), int(d["joined_at_step"])) for d in ckpt["datasets"]]
        initial = [str(p.resolve()) for p, j in saved_joins if j == 0]
        if initial != [str(d.resolve()) for d in args.datasets]:
            raise UsageError(f"{resume_path} started on --data {initial}; pass the same datasets "
                             f"(given {[str(d) for d in args.datasets]})")
        joins = saved_joins
    micro = args.batch // args.accum
    eval_batch = args.eval_batch or micro

    t0 = time.perf_counter()
    eval_meta = _dataset_meta(args.eval_data) if args.eval_data is not None else None
    ref_meta = _dataset_meta(args.datasets[0])
    train = MultiSplit()
    in_use: list[dict[str, Any]] = []   # {"path", "joined_at_step", "windows", "by_level", "cache"}

    def add_dataset(path: Path, at: int) -> np.ndarray:
        """Open, check and append one dataset's train split; returns its levels (its offset is
        len(train) before the call)."""
        check_dataset(path, _dataset_meta(path), ref_meta, eval_meta)
        part = open_train_part(path, args)
        if train.parts and part.arrays["bytes"].shape[1:] != train.arrays["bytes"].shape[1:]:
            raise ValueError(f"dataset {path}: windows of {part.arrays['bytes'].shape[1]} bytes, "
                             f"the run's {train.arrays['bytes'].shape[1]}")
        train.add(part)
        in_use.append({"path": str(path), "joined_at_step": int(at), "windows": len(part),
                       "by_level": part.level_counts(), "cache": str(part.path)})
        return part.level

    resume_step = int(ckpt["step"]) if ckpt is not None else 0
    initial = [(p, j) for p, j in joins if j == 0]
    later = [(p, j) for p, j in joins if j > 0]
    try:
        for p, j in initial:
            add_dataset(p, j)
        t_train = time.perf_counter() - t0
        monitors = [StageBMonitor(args.monitor_split, union_monitor_windows(
            [p for p, _ in initial], args.monitor_split, args.monitor_per_level))]
        for split in (args.eval_splits if args.eval_data else ()):
            monitors.append(StageBMonitor(split, monitor_windows(
                args.eval_data, split, STAGE_B_KEYS, seed=0, per_level=args.monitor_per_level)))
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    for mon in monitors:
        if not mon.sets:
            raise UsageError(f"monitor split {mon.name!r} has no windows")
    best_set = monitors[-1].name if args.eval_data else args.monitor_split
    rows = train.arrays["bytes"].shape[1] // 2
    warnings_seen: list[str] = []   # sampler warnings, also written to the log once it is open

    def sampler_warn(m: str) -> None:
        loop.log(f"warning: {m}")
        warnings_seen.append(m)

    sampler = make_sampler(train.level, args, warn=sampler_warn)

    # Datasets that joined a resumed run before its checkpoint: rejoin at their recorded steps.
    try:
        for p, j in later:
            if j > resume_step:
                raise UsageError(f"checkpoint lists {p} joining at step {j}, after its step {resume_step}")
            offset = len(train)
            sampler.join(j, add_dataset(p, j), offset)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    counts = train.level_counts()
    print(f"datasets ({len(in_use)}):")
    for d in in_use:
        print(f"  joined at step {d['joined_at_step']}: {_describe_part(d)}")
    print(f"data feed: {args.data_feed if args.data_feed is not None else 'none'}"
          + (" (re-read at every checkpoint)" if args.data_feed is not None else ""))
    print(f"train: {len(train):,} windows, per level " + ", ".join(f"L{k} {n:,}" for k, n in enumerate(counts))
          + f"; labels memory-mapped ({train.nbytes() / 2**30:.2f} GiB, opened in "
          f"{t_train:.1f} s)")
    for mon in monitors:
        print(f"monitor {mon.name!r}: windows per level {mon.windows()}, from {mon.sources()}")
    print(f"monitor sets loaded in {time.perf_counter() - t0 - t_train:.1f} s; best checkpoint by "
          f"exact-format rate on {best_set!r}"
          + ("" if args.eval_data else " (no --eval-data given, so the training dataset's split)"),
          flush=True)

    if ckpt is None:
        model, init = fresh_stage_b_model(args, rows, model_overrides)
        config = dataclasses.asdict(model.cfg)
    else:
        config = dict(ckpt["config"])
        model = model_from_config(config)
        model.load_state_dict(ckpt["model"])
        init = ckpt["init"]
    if config["rows"] != rows:
        raise UsageError(f"windows have {rows} rows, the model {config['rows']}")
    model.to(device).train()
    loop.set_speed(model, args)
    optimizer = loop.build_optimizer(model, args)
    step, best, best_step, elapsed_before = 0, -math.inf, None, 0.0
    if ckpt is not None:
        step, best, best_step, elapsed_before = restore_progress(ckpt, optimizer, "best_exact_format")
        ckpt = None
    lines = [f"model: {init}",
             f"steps {args.steps}, batch {args.batch} = {args.accum} x {micro}, peak lr {args.lr:g}, "
             f"{describe_schedule(args)}; {describe_curriculum(args)}; out {args.out}"]
    if args.lr_range_test is not None:
        lines.append(f"lr range test: every rate rises exponentially from {args.lr_range_test:g} x its peak "
                     f"to its peak over {args.steps} steps (warmup and cosine not used)")
    loop.print_header(args, model, *lines)
    if step:
        print(f"resumed from {resume_path} at step {step}; best exact-format rate so far "
              f"{best:.4f} (step {best_step})", flush=True)

    run = loop.RunLog(args, elapsed_before)

    def checkpoint(path: Path) -> None:
        save_atomic({
            "format": CKPT_FORMAT_B, "step": step, "config": config, "args": jsonable(args),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "sampler": {"seed": args.seed, "next_step": step, "mode": args.sampling},
            "datasets": [{"path": d["path"], "joined_at_step": d["joined_at_step"]} for d in in_use],
            "best_exact_format": best, "best_step": best_step, "best_set": best_set,
            "elapsed": run.elapsed(), "init": init, **optimizer_record(args),
        }, path)

    def evaluate() -> None:
        nonlocal best, best_step
        for mon in monitors:
            t = time.perf_counter()
            res = evaluate_stage_b_monitor(model, mon, device=device, batch_size=eval_batch,
                                           precision=args.precision,
                                           thresholds=args.eval_thresholds,
                                           workers=args.eval_workers)
            res.update(event="eval", step=step, seconds=time.perf_counter() - t, elapsed=run.elapsed())
            run.record(res)
            print(f"eval [{mon.name}] step {step}: {_eval_line(res)}  ({res['seconds']:.0f} s)",
                  flush=True)
            rate = res["summary"]["all"]["exact_format"]
            if mon.name == best_set and step > 0 and rate is not None and rate > best:
                best, best_step = rate, step
                checkpoint(args.out / "best.pt")
                print(f"new best exact-format rate on {best_set!r} {best:.4f}: "
                      f"{args.out / 'best.pt'}", flush=True)

    def load_batch(s: int) -> dict[str, torch.Tensor]:
        """The training batch of 0-based step s: depends only on (seed, s)."""
        ix = sampler.indices(s, args.batch, level_shares(args, s))
        batch = train.batch(ix)
        if device.type == "cuda":
            batch = {k: v.pin_memory() for k, v in batch.items()}
        return batch

    run.record({"event": "resume" if step else "start", "step": step, "args": jsonable(args),
                "config": config, "init": init, "best_set": best_set,
                "monitors": {m.name: {"windows": m.windows(), "sources": m.sources()} for m in monitors},
                "train_windows": len(train), "train_by_level": counts, "cache": str(train.path),
                "datasets": in_use, "data_feed": None if args.data_feed is None else str(args.data_feed)})
    refused: set[str] = set()   # feed datasets that failed to join (reported once per process)

    def poll_feed() -> bool:
        """Join every ready dataset of --data-feed not in use yet, at step ``step`` (the next one).
        True if any joined."""
        used = {str(Path(d["path"]).resolve()) for d in in_use} | refused
        joined = False
        for p in read_feed(args.data_feed):
            if str(p.resolve()) in used or not (p / "dataset.json").is_file():
                continue
            try:   # the builder writes dataset.json last but not atomically: retry a partial one later
                _dataset_meta(p)
            except (json.JSONDecodeError, OSError) as exc:
                loop.log(f"note: data feed: {p}/dataset.json not readable yet ({exc}); retrying at the next checkpoint")
                continue
            t = time.perf_counter()
            offset = len(train)
            try:
                lv = add_dataset(p, step)
            except (ValueError, OSError) as exc:
                loop.log(f"warning: data feed: not joining {p}: {exc}")
                run.record({"event": "warning", "step": step, "message": f"not joining {p}: {exc}"})
                refused.add(str(p.resolve()))
                continue
            sampler.join(step, lv, offset)
            used.add(str(p.resolve()))
            joined = True
            d = in_use[-1]
            run.record({"event": "join", "step": step, **d, "train_windows": len(train),
                        "train_by_level": train.level_counts(), "seconds": time.perf_counter() - t})
            print(f"join at step {step}: {_describe_part(d)}; train now {len(train):,} windows, per "
                  "level " + ", ".join(f"L{k} {n:,}" for k, n in enumerate(train.level_counts()))
                  + f" ({time.perf_counter() - t:.1f} s)", flush=True)
        return joined

    stop_at = args.stop_at or args.steps
    status = loop.EXIT_OK
    loader = concurrent.futures.ThreadPoolExecutor(1)   # loads the next batch during this step
    try:
        with loop.Stopper() as stopper:
            if step == 0 and args.eval_at_start:
                evaluate()
            stats = loop.Interval((*TERMS, "grad_norm"), "total", device)
            levels_seen = np.zeros(LEVELS, dtype=np.int64)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            pending = loader.submit(load_batch, step) if step < stop_at else None
            while step < stop_at:
                cpu = pending.result()
                pending = loader.submit(load_batch, step + 1) if step + 1 < stop_at else None
                levels_seen += np.bincount(cpu["level"].numpy(), minlength=LEVELS)
                batch = batch_to(cpu, device)
                lr = step_lr(args, step)
                shares = level_shares(args, step)
                res = stage_b_train_step(model, optimizer, batch, lr=lr, accum=args.accum,
                                         precision=args.precision)
                step += 1
                stats.add(res, step)
                due_log, due_eval, due_ckpt = loop.due(args, step, stop_at, stopper)
                if (due_log or due_eval or due_ckpt) and int(stats.first_bad) >= 0:
                    return loop.nonfinite(args, run, step, int(stats.first_bad))
                if due_log:
                    vals = stats.means()   # host sync
                    pps = stats.per_second(args.batch * rows * config["cols"])
                    lr_adam, lr_extra, lr_text = loop.lr_fields(lr)
                    rec = {"event": "train", "step": step, **{k: vals[k] for k in TERMS},
                           "lr": lr_adam, "grad_norm": vals["grad_norm"],
                           "grad_norm_max": float(stats.gmax), "steps_averaged": stats.n,
                           "shares": list(shares), "windows_by_level": levels_seen.tolist(),
                           "patches_per_sec": pps, "elapsed": run.elapsed(), **_rss_gib()}
                    if device.type == "cuda":
                        rec["gpu_peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                    rec.update(lr_extra)
                    run.record(rec)
                    print(f"step {step:6d}/{args.steps}  " + "  ".join(f"{k} {rec[k]:.4f}" for k in TERMS)
                          + f"  lr {lr_adam:.2e}{lr_text}  gnorm {rec['grad_norm']:.3f} "
                          f"(max {rec['grad_norm_max']:.3f})  {pps:,.0f} patches/s  "
                          f"{loop.clock(rec['elapsed'])}", flush=True)
                    stats.reset()
                    levels_seen[:] = 0
                t_pause = time.perf_counter()
                if due_eval:
                    evaluate()
                if due_ckpt and args.data_feed is not None and step < stop_at and not stopper.requested:
                    # The batch of step `step` may already be loaded from the old pool: wait for
                    # it, join, and load it again from the grown pool.
                    if pending is not None:
                        pending.result()
                    if poll_feed() and pending is not None:
                        pending = loader.submit(load_batch, step)
                while warnings_seen:
                    run.record({"event": "warning", "step": step, "message": warnings_seen.pop(0)})
                if due_ckpt:
                    save_step(args, step, checkpoint, run.record)
                stats.paused += time.perf_counter() - t_pause
                if stopper.requested:
                    status = loop.stopped(args, run, step, stopper.requested)
                    break
    finally:
        loader.shutdown(wait=True, cancel_futures=True)
        run.close()
    if status or loop.reached_stop_at(args, step):
        return status
    model_path = args.out / "model.pt"
    save_atomic({"format": MODEL_FORMAT, "stage": "B", "step": step, "config": config,
                 "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                 "init": init, "best_exact_format": best, "best_step": best_step,
                 "best_set": best_set}, model_path)
    print(f"done: {step} steps in {loop.clock(run.elapsed())}; final checkpoint "
          f"{checkpoint_path(args.out, step)}, weights for inference {model_path}, best "
          f"exact-format rate on {best_set!r} {best:.4f} at step {best_step} "
          f"({args.out / 'best.pt'})", flush=True)
    return loop.EXIT_OK
