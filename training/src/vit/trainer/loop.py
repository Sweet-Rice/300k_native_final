"""The training loop for both stages (they differ in data, objective, eval and final file).
Exit: 0 done, 2 usage, 3 stopped by a signal after a checkpoint, 4 non-finite."""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from vit.data.batches import stage_a_inputs
from vit.data.compact import STAGE_B_KEYS, MultiSplit, open_compact_split
from vit.data.loading import check_dataset, load_split, monitor_windows, read_meta, union_monitor_windows
from vit.data.sampling import LevelSampler
from vit.losses import TERMS, span_mask, stage_a_loss, stage_b_losses, supcon_instr_row
from vit.model import STAGE_A_HEADS, STAGE_B_HEADS, ViTConfig, ViTEncoder
from vit.optim import (CLIP_NORM, load_optimizer_state, lr_factor, make_optimizers, optimizer_state,
                       set_lr)

from . import checkpoint as ck
from .config import MUON_ARGS, UsageError, describe_device, jsonable, parse_args, stamp_run
from .evaluate import autocast, evaluate_stage_a, evaluate_stage_b, seed_of, stage_a_monitor

EXIT_OK, EXIT_USAGE, EXIT_STOPPED, EXIT_NONFINITE = 0, 2, 3, 4


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def _rss_gib() -> dict[str, float]:
    with open("/proc/self/status") as f:
        kb = dict(line.split()[:2] for line in f if line.startswith(("VmRSS:", "VmHWM:")))
    return {"rss": int(kb["VmRSS:"]) / 2**20, "rss_peak": int(kb["VmHWM:"]) / 2**20}


def _per_level(levels) -> str:
    return ", ".join(f"L{k} {n:,}" for k, n in enumerate(np.bincount(levels.astype(np.int64), minlength=5)))


@dataclasses.dataclass
class Objective:
    forward: Callable      # (model, batch) -> outputs, run under autocast
    loss: Callable         # (outputs, batch) -> terms; terms[key] is minimised
    key: str
    terms: tuple[str, ...]


STAGE_A = Objective(lambda m, b: m(b["bits"], b["mask"], heads=STAGE_A_HEADS),
                    lambda o, b: stage_a_loss(o["masked_patch"], b["patch_value"], b["mask"]),
                    "loss", ("loss", "acc"))
STAGE_B = Objective(lambda m, b: m(b["bits"], heads=STAGE_B_HEADS, instr_row=supcon_instr_row(b)),
                    stage_b_losses, "total", TERMS)


def train_step(model, opts: list, batch: dict, factor: float, obj: Objective) -> dict[str, torch.Tensor]:
    """One optimizer step; returns detached device scalars (no host sync of its own)."""
    set_lr(opts, factor)
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    with autocast(batch["bits"].device):
        out = obj.forward(model, batch)
    terms = obj.loss(out, batch)
    terms[obj.key].backward()
    params = [p for opt in opts for g in opt.param_groups for p in g["params"] if p.grad is not None]
    res = {k: terms[k].detach() for k in obj.terms}
    res["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, CLIP_NORM).detach()
    for opt in opts:
        opt.step()
        opt.zero_grad(set_to_none=True)
    return res


def catch_stop(stop: list) -> None:
    """SIGINT/SIGTERM: finish the step, checkpoint, exit 3. A second signal exits at once."""
    def handle(signum: int, frame: Any) -> None:
        stop.append(signal.Signals(signum).name)
        print(f"\n{stop[0]} received: finishing this step, then writing a checkpoint", flush=True)
        signal.signal(signum, signal.SIG_DFL)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, handle)


class Interval:
    """Device-side sums over the steps since the last log line."""

    def __init__(self, keys, loss_key: str, device: torch.device) -> None:
        self.sums = {k: torch.zeros((), device=device) for k in keys}
        self.gmax, self.loss_key = torch.zeros((), device=device), loss_key
        self.first_bad = torch.full((), -1, dtype=torch.long, device=device)
        self.reset()

    def add(self, res: dict, step: int) -> None:
        for k in self.sums:
            self.sums[k] += res[k]
        self.gmax = torch.maximum(self.gmax, res["grad_norm"])
        bad = ~(torch.isfinite(res[self.loss_key]) & torch.isfinite(res["grad_norm"]))
        self.first_bad = torch.where(bad & (self.first_bad < 0), step, self.first_bad)
        self.n += 1

    def reset(self) -> None:
        for v in self.sums.values():
            v.zero_()
        self.gmax.zero_()
        self.n, self.t0, self.paused = 0, time.perf_counter(), 0.0


def load_stage_a(args, ckpt) -> tuple[Any, Callable, dict]:
    """Train bytes in RAM; batches carry a span mask fixed by (seed, step)."""
    train = load_split(args.data, "train", ["bytes"])
    data = train.arrays["bytes"]
    rows = data.shape[1] // 2
    cols = ckpt["config"]["cols"] if ckpt else 4

    def batch(ix: np.ndarray, step: int) -> dict:
        b = stage_a_inputs(torch.from_numpy(data[ix]))
        gen = torch.Generator().manual_seed(seed_of(args.seed, step, 0x4D41534B))
        b["mask"] = span_mask(len(ix), rows, cols, gen)
        return b
    monitor = stage_a_monitor(monitor_windows(args.data, args.monitor_split, ["bytes"]), cols)
    print(f"train: {len(data):,} windows ({data.nbytes / 2**30:.2f} GiB of bytes), per level "
          + _per_level(train.level))
    print(f"monitor: split {args.monitor_split!r}, windows per level "
          f"{ {f'L{k}': len(v[0]) for k, v in monitor.items()} } (fixed masks)", flush=True)
    return train.level, batch, {"seen": monitor}


def load_stage_b(args, ckpt) -> tuple[Any, Callable, dict]:
    """Train labels memory-mapped from caches under --cache-root; monitors seen plus eval splits."""
    if ckpt is not None:
        saved = ckpt.get("datasets") or []
        if any(int(d["joined_at_step"]) for d in saved):
            raise UsageError("checkpoint has datasets that joined mid-run (--data-feed); it cannot resume")
        if saved and [str(Path(d["path"]).resolve()) for d in saved] != [str(d.resolve()) for d in args.datasets]:
            raise UsageError(f"checkpoint started on --data {[d['path'] for d in saved]}; pass the same datasets")
    t0 = time.perf_counter()
    eval_meta = read_meta(args.eval_data) if args.eval_data else None
    ref = read_meta(args.datasets[0])
    train = MultiSplit()
    print(f"datasets ({len(args.datasets)}):")
    for d in args.datasets:
        check_dataset(d, read_meta(d), ref, eval_meta)
        part = open_compact_split(d, "train", args.cache_root / d.resolve().name, workers=8,
                                  progress=lambda m: print(m, flush=True))
        train.add(part)
        print(f"  {d}: {len(part):,} windows, per level {_per_level(part.level)} (cache {part.path})")
    print(f"train: {len(train):,} windows, per level " + _per_level(train.level)
          + f"; labels memory-mapped ({train.nbytes() / 2**30:.2f} GiB, opened in {time.perf_counter() - t0:.1f} s)")
    monitors = {args.monitor_split: union_monitor_windows(args.datasets, args.monitor_split, STAGE_B_KEYS)}
    for split in args.eval_splits if args.eval_data else ():
        monitors[split] = monitor_windows(args.eval_data, split, STAGE_B_KEYS)
    for name, sets in monitors.items():
        if not sets:
            raise UsageError(f"monitor split {name!r} has no windows")
        print(f"monitor {name!r}: windows per level { {f'L{k}': len(v) for k, v in sets.items()} }", flush=True)

    def batch(ix: np.ndarray, step: int) -> dict:
        b = train.batch(ix)
        if args.device.type == "cuda":
            b = {k: v.pin_memory() for k, v in b.items()}
        return b
    return train.level, batch, monitors


def fresh_model(args, rows: int) -> tuple[ViTEncoder, str]:
    torch.manual_seed(args.seed)
    model = ViTEncoder(ViTConfig(rows=rows, dropout=0.0, masked_patch_head=args.stage == "A"))
    if args.init_model is not None:
        loaded, blob = ck.load_model(args.init_model)
        model.load_state_dict(loaded.state_dict())
        return model, f"full weights from {args.init_model} (step {blob.get('step', '?')}); optimizer and schedule fresh"
    if args.encoder is not None:
        enc = ck.load_encoder_weights(model, args.encoder)
        return model, (f"encoder weights from {args.encoder} (stage {enc.get('stage', '?')}, step "
                       f"{enc.get('step', '?')}); heads fresh (seed {args.seed})")
    return model, f"random init, seed {args.seed}"


def run(args: argparse.Namespace) -> int:
    torch.set_num_threads(args.threads)
    device, stage_b = args.device, args.stage == "B"
    obj = STAGE_B if stage_b else STAGE_A
    resume_path, ckpt = ck.load_resume(args)
    try:
        levels, make_batch, monitors = (load_stage_b if stage_b else load_stage_a)(args, ckpt)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    best_set = list(monitors)[-1]
    rows = read_meta(args.data)["record_format"]["bytes"]["shape"][0] // 2
    if ckpt is None:
        model, init = fresh_model(args, rows)
    else:
        model, init = ViTEncoder(ViTConfig(**ckpt["config"])), ckpt.get("init")
        model.load_state_dict(ckpt["model"])
    if model.cfg.rows != rows:
        raise UsageError(f"windows have {rows} rows, the model {model.cfg.rows}")
    config = dataclasses.asdict(model.cfg)
    model.to(device).train()
    if args.compile:
        model.compile_encoder()
    opts = make_optimizers(model, args.lr, args.muon_lr, args.muon_momentum, args.muon_wd)
    step, elapsed_before = 0, 0.0
    best, best_step = (-math.inf if stage_b else math.inf), None
    if ckpt is not None:
        load_optimizer_state(opts, ckpt["optimizer"])
        torch.set_rng_state(ckpt["torch_rng"])
        step, best_step, elapsed_before = int(ckpt["step"]), ckpt["best_step"], float(ckpt["elapsed"])
        best = float(ckpt["best_exact_format" if stage_b else "best_monitor_loss"])
        ckpt = None
    sampler = LevelSampler(levels, args.seed, args.batch, args.mix, warn=lambda m: log(f"warning: {m}"))
    try:
        sampler.indices(min(step, args.steps - 1))
    except ValueError as exc:
        raise UsageError(f"--shares: {exc}") from None
    print(f"{describe_device(device)}; {sum(p.numel() for p in model.parameters()):,} parameters; model: {init}")
    print(f"Muon (peak {args.muon_lr:g}, momentum {args.muon_momentum:g}, wd {args.muon_wd:g}) + AdamW "
          f"(peak {args.lr:g}); schedule {args.schedule}, warmup {args.warmup}, decay {args.decay_steps}, "
          f"final {args.final_ratio:g}; shares {args.shares}; steps {args.steps}, batch {args.batch}; "
          f"{'compiled' if args.compile else 'not compiled'}; out {args.out}", flush=True)
    if step:
        print(f"resumed from {resume_path} at step {step}; best so far {best:.4f} (step {best_step})", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    log_file = open(args.out / "log.jsonl", "a")
    t_start = time.perf_counter()
    elapsed = lambda: elapsed_before + time.perf_counter() - t_start  # noqa: E731

    def record(rec: dict) -> None:
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()

    def save(path: Path) -> None:
        best_fields = ({"best_exact_format": best, "best_set": best_set, "init": init,
                        "datasets": [{"path": str(d), "joined_at_step": 0} for d in args.datasets]}
                       if stage_b else {"best_monitor_loss": best})
        ck.save_atomic({"format": ck.CKPT_FORMAT[args.stage], "step": step, "config": config,
                        "args": jsonable(args), "model": model.state_dict(), "optimizer": optimizer_state(opts),
                        "torch_rng": torch.get_rng_state(), "sampler": {"seed": args.seed, "next_step": step, "mode": "shuffle"},
                        "best_step": best_step, "elapsed": elapsed(), "optimizer_kind": "muon",
                        "muon": {k: getattr(args, k) for k in MUON_ARGS}, **best_fields}, path)

    def evaluate() -> None:
        nonlocal best, best_step
        model.eval()
        for name, sets in monitors.items():
            t = time.perf_counter()
            if stage_b:
                rec, line = evaluate_stage_b(model, sets, device, args.batch, args.eval_workers)
                score = rec["summary"]["all"]["exact_format"]
                better = score is not None and score > best
            else:
                rec, line = evaluate_stage_a(model, sets, device, args.batch)
                score = rec["loss"]
                better = score < best
            secs = time.perf_counter() - t
            record({"event": "eval", "set": name, "step": step, **rec, "seconds": secs, "elapsed": elapsed()})
            print(f"eval [{name}] step {step}: {line}  ({secs:.0f} s)", flush=True)
            if name == best_set and step > 0 and better:
                best, best_step = score, step
                save(args.out / "best.pt")
                what = f"exact-format rate on {best_set!r}" if stage_b else "monitor loss"
                print(f"new best {what} {best:.4f}: {args.out / 'best.pt'}", flush=True)
        model.train()

    record({"event": "resume" if step else "start", "step": step, "args": jsonable(args), "config": config,
            "init": init, "best_set": best_set, "train_windows": len(levels),
            "train_by_level": np.bincount(levels.astype(np.int64), minlength=5).tolist()})
    sched = argparse.Namespace(name=args.schedule, warmup=args.warmup, total=args.steps,
                               final_ratio=args.final_ratio, decay=args.decay_steps)
    loader = concurrent.futures.ThreadPoolExecutor(1)    # loads the next batch during this step
    load = lambda s: make_batch(sampler.indices(s), s)  # noqa: E731
    status = EXIT_OK
    try:
        stop: list[str] = []
        catch_stop(stop)
        if step == 0 and args.eval_at_start:
            evaluate()
        stats = Interval((*obj.terms, "grad_norm"), obj.key, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        pending = loader.submit(load, step) if step < args.steps else None
        while step < args.steps:
            batch = pending.result()
            pending = loader.submit(load, step + 1) if step + 1 < args.steps else None
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            factor = lr_factor(step, sched)
            res = train_step(model, opts, batch, factor, obj)
            step += 1
            stats.add(res, step)
            last = step == args.steps or bool(stop)
            due_log = step % args.log_every == 0 or last
            due_eval = step % args.eval_every == 0 or step == args.steps
            due_ckpt = step % args.ckpt_every == 0 or last
            if (due_log or due_eval or due_ckpt) and int(stats.first_bad) >= 0:
                kept = ck.list_checkpoints(args.out)
                msg = (f"loss or gradient norm not finite at step {int(stats.first_bad)} (detected at step "
                       f"{step}); stopping without a checkpoint. Last good checkpoint: {kept[-1][1] if kept else 'none'}")
                record({"event": "error", "step": step, "first_bad_step": int(stats.first_bad), "message": msg})
                log(f"error: {msg}")
                return EXIT_NONFINITE
            if due_log:
                vals = {k: float(v) / stats.n for k, v in stats.sums.items()}
                pps = stats.n * args.batch * rows * config["cols"] / (time.perf_counter() - stats.t0 - stats.paused)
                rec = {"event": "train", "step": step, **vals, "lr": args.lr * factor,
                       "lr_muon": args.muon_lr * factor, "grad_norm_max": float(stats.gmax),
                       "steps_averaged": stats.n, "patches_per_sec": pps, "elapsed": elapsed(), **_rss_gib()}
                if device.type == "cuda":
                    rec["gpu_peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                record(rec)
                terms = ("  ".join(f"{k} {rec[k]:.4f}" for k in TERMS) if stage_b else
                         f"loss {rec['loss']:.4f}  acc {100 * rec['acc']:.1f}%")
                print(f"step {step:6d}/{args.steps}  {terms}  lr {rec['lr']:.2e}  lr_muon {rec['lr_muon']:.2e}  "
                      f"gnorm {rec['grad_norm']:.3f} (max {rec['grad_norm_max']:.3f})  {pps:,.0f} patches/s  "
                      f"{clock(rec['elapsed'])}", flush=True)
                stats.reset()
            t_pause = time.perf_counter()
            if due_eval:
                evaluate()
            if due_ckpt:
                path = ck.checkpoint_path(args.out, step)
                save(path)
                removed = ck.prune_checkpoints(args.out, args.keep)
                record({"event": "checkpoint", "step": step, "path": str(path), "removed": [p.name for p in removed]})
                print(f"checkpoint {path}", flush=True)
            stats.paused += time.perf_counter() - t_pause
            if stop:
                record({"event": "stop", "step": step, "reason": stop[0]})
                print(f"stopped by {stop[0]} at step {step}; resume with --resume auto --out {args.out}", flush=True)
                status = EXIT_STOPPED
                break
    finally:
        loader.shutdown(wait=True, cancel_futures=True)
        log_file.close()
    if status:
        return status
    final = args.out / ("model.pt" if stage_b else "encoder.pt")
    ck.save_atomic({"format": ck.MODEL_FORMAT, "stage": "B", "step": step, "config": config,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "init": init, "best_exact_format": best, "best_step": best_step, "best_set": best_set}
                   if stage_b else
                   {"format": ck.ENCODER_FORMAT, "stage": "A", "step": step, "config": dict(config, masked_patch_head=False),
                    "state": ck.encoder_state(model), "best_monitor_loss": best, "best_step": best_step}, final)
    print(f"done: {step} steps in {clock(elapsed())}; final checkpoint {ck.checkpoint_path(args.out, step)}, "
          f"weights {final}, best {best:.4f} at step {best_step} ({args.out / 'best.pt'})", flush=True)
    return EXIT_OK


def main(argv=None) -> int:
    try:
        argv = list(sys.argv[1:] if argv is None else argv)
        args = parse_args(argv)
        log(f"provenance: {stamp_run(args, argv)}")
        return run(args)
    except UsageError as exc:
        log(f"error: {exc}")
        return EXIT_USAGE
