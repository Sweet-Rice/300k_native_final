"""Stage A: masked-patch pretraining of the encoder (see training/README.md)."""
from __future__ import annotations

import argparse
import dataclasses
import math
import time
from typing import Any

import torch

from vit.data import STAGE_A_KEYS, load_split, monitor_windows
from vit.model import ViTConfig, ViTEncoder
from vit.train import (
    build_monitor, checkpoint_path, encoder_state, evaluate_stage_a, model_from_config, save_atomic,
    stage_a_mask, stage_a_train_step,
)

from . import loop
from .checkpoint import (
    CKPT_FORMAT_A, ENCODER_FORMAT, load_resume, optimizer_record, restore_progress, save_step,
)
from .config import UsageError, describe_curriculum, describe_schedule, jsonable
from .schedule import level_shares, make_sampler, step_lr

DEFAULT_COLS = 4   # patch columns of a fresh model (ViTConfig default)


def _eval_line(res: dict[str, Any]) -> str:
    def pct(x: float | None) -> str:
        return "-" if x is None else f"{100 * x:.1f}"
    levels = "  ".join(f"{k} {v['loss']:.3f}/{pct(v['acc'])}" for k, v in res["by_level"].items())
    types = " ".join(f"{k} {pct(v)}" for k, v in res["acc_by_type"].items() if v is not None)
    return (f"loss {res['loss']:.4f} acc {pct(res['acc'])}%  per level loss/acc% {levels}  "
            f"bit acc% by type: {types}")


def run_stage_a(args: argparse.Namespace, model_overrides: dict[str, Any] | None = None) -> int:
    """Stage A pretraining. ``model_overrides`` (tests only) changes ViTConfig fields of a fresh
    run; a resumed run takes its config from the checkpoint. Returns the exit status."""
    torch.set_num_threads(args.threads)
    device = args.device
    resume_path, ckpt = load_resume(args, "A")
    micro = args.batch // args.accum
    eval_batch = args.eval_batch or micro

    t0 = time.perf_counter()
    try:
        train = load_split(args.data, "train", args.shards, keys=STAGE_A_KEYS)
        sets = monitor_windows(args.data, args.monitor_split, ("bytes", "field_type"),
                               seed=0, per_level=args.monitor_per_level)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    train_bytes = train.arrays["bytes"]
    rows = train_bytes.shape[1] // 2
    sampler = make_sampler(train.level, args)
    counts = train.level_counts()
    del train
    if not sets:
        raise UsageError(f"split {args.monitor_split!r} has no windows to monitor with")
    cols = (model_overrides or {}).get("cols", DEFAULT_COLS) if ckpt is None else ckpt["config"]["cols"]
    monitor = build_monitor(sets, cols=cols, seed=0)
    del sets
    print(f"train: {len(train_bytes):,} windows ({train_bytes.nbytes / 2**30:.2f} GiB of bytes), "
          "per level " + ", ".join(f"L{k} {n:,}" for k, n in enumerate(counts))
          + f"; sampling {describe_curriculum(args)}, within a level: {args.sampling}")
    print(f"monitor: split {monitor.split!r}, windows per level {monitor.windows()} "
          f"(fixed masks); loaded in {time.perf_counter() - t0:.1f} s", flush=True)

    if ckpt is None:
        torch.manual_seed(args.seed)
        cfg = ViTConfig(**{"rows": rows, "dropout": 0.0, "masked_patch_head": True,
                           **(model_overrides or {})})
        model = ViTEncoder(cfg)
        config = dataclasses.asdict(cfg)
    else:
        config = dict(ckpt["config"])
        model = model_from_config(config)
        model.load_state_dict(ckpt["model"])
    if config["rows"] != rows:
        raise UsageError(f"windows have {rows} rows, the model {config['rows']}")
    model.to(device).train()
    loop.set_speed(model, args)
    optimizer = loop.build_optimizer(model, args)
    step, best, best_step, elapsed_before = 0, math.inf, None, 0.0
    if ckpt is not None:
        step, best, best_step, elapsed_before = restore_progress(ckpt, optimizer, "best_monitor_loss")
        ckpt = None
    loop.print_header(args, model, f"steps {args.steps}, batch {args.batch} = {args.accum} x {micro}, "
                      f"peak lr {args.lr:g}, {describe_schedule(args)}; out {args.out}")
    if step:
        print(f"resumed from {resume_path} at step {step}; best monitor loss so far "
              f"{best:.4f} (step {best_step})", flush=True)

    run = loop.RunLog(args, elapsed_before)

    def checkpoint(path) -> None:
        save_atomic({
            "format": CKPT_FORMAT_A, "step": step, "config": config, "args": jsonable(args),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "sampler": {"seed": args.seed, "next_step": step, "mode": args.sampling},
            "best_monitor_loss": best, "best_step": best_step, "elapsed": run.elapsed(),
            **optimizer_record(args),
        }, path)

    def evaluate() -> None:
        nonlocal best, best_step
        t = time.perf_counter()
        res = evaluate_stage_a(model, monitor, device=device, batch_size=eval_batch,
                               precision=args.precision)
        res.update(event="eval", step=step, seconds=time.perf_counter() - t, elapsed=run.elapsed())
        run.record(res)
        print(f"eval [{monitor.split}] step {step}: {_eval_line(res)}  ({res['seconds']:.0f} s)",
              flush=True)
        if step > 0 and res["loss"] < best:
            best, best_step = res["loss"], step
            checkpoint(args.out / "best.pt")
            print(f"new best monitor loss {best:.4f}: {args.out / 'best.pt'}", flush=True)

    run.record({"event": "resume" if step else "start", "step": step, "args": jsonable(args),
                "config": config, "monitor_split": monitor.split, "monitor_windows": monitor.windows(),
                "train_windows": len(train_bytes), "train_by_level": counts})
    stop_at = args.stop_at or args.steps
    status = loop.EXIT_OK
    try:
        with loop.Stopper() as stopper:
            if step == 0 and args.eval_at_start:
                evaluate()
            stats = loop.Interval(("loss", "acc", "grad_norm"), "loss", device)
            while step < stop_at:
                ix = sampler.indices(step, args.batch, level_shares(args, step))
                raw = torch.from_numpy(train_bytes[ix]).to(device, non_blocking=True)
                mask = stage_a_mask(args.batch, rows, cols, args.seed, step).to(device, non_blocking=True)
                lr = step_lr(args, step)
                res = stage_a_train_step(model, optimizer, raw, mask, lr=lr, accum=args.accum,
                                         precision=args.precision)
                step += 1
                stats.add(res, step)
                due_log, due_eval, due_ckpt = loop.due(args, step, stop_at, stopper)
                if (due_log or due_eval or due_ckpt) and int(stats.first_bad) >= 0:
                    return loop.nonfinite(args, run, step, int(stats.first_bad))
                if due_log:
                    vals = stats.means()   # host sync
                    pps = stats.per_second(args.batch * rows * cols)
                    lr_adam, lr_extra, lr_text = loop.lr_fields(lr)
                    rec = {"event": "train", "step": step, "loss": vals["loss"], "acc": vals["acc"],
                           "lr": lr_adam, "grad_norm": vals["grad_norm"], "grad_norm_max": float(stats.gmax),
                           "steps_averaged": stats.n, "patches_per_sec": pps, "elapsed": run.elapsed(),
                           **lr_extra}
                    run.record(rec)
                    print(f"step {step:6d}/{args.steps}  loss {rec['loss']:.4f}  acc {100 * rec['acc']:.1f}%  "
                          f"lr {lr_adam:.2e}{lr_text}  gnorm {rec['grad_norm']:.3f} (max {rec['grad_norm_max']:.3f})  "
                          f"{pps:,.0f} patches/s  {loop.clock(rec['elapsed'])}", flush=True)
                    stats.reset()
                t_pause = time.perf_counter()
                if due_eval:
                    evaluate()
                if due_ckpt:
                    save_step(args, step, checkpoint, run.record)
                stats.paused += time.perf_counter() - t_pause
                if stopper.requested:
                    status = loop.stopped(args, run, step, stopper.requested)
                    break
    finally:
        run.close()
    if status or loop.reached_stop_at(args, step):
        return status
    enc_cfg = dict(config, masked_patch_head=False)
    enc_path = args.out / "encoder.pt"
    save_atomic({"format": ENCODER_FORMAT, "stage": "A", "step": step, "config": enc_cfg,
                 "state": encoder_state(model), "best_monitor_loss": best, "best_step": best_step},
                enc_path)
    print(f"done: {step} steps in {loop.clock(run.elapsed())}; final checkpoint "
          f"{checkpoint_path(args.out, step)}, encoder weights {enc_path}, best monitor loss "
          f"{best:.4f} at step {best_step} ({args.out / 'best.pt'})", flush=True)
    return loop.EXIT_OK
