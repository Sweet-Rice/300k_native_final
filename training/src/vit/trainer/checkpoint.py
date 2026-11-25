"""Checkpoint formats and the resume rules shared by both stages.

A step checkpoint (``OUT/step-*.pt``, ``OUT/best.pt``) is a dict with "format" (CKPT_FORMAT_A /
CKPT_FORMAT_B), "step", "config", "args", "model", "optimizer", "torch_rng", "sampler",
"elapsed", the stage's best-so-far fields and, for Muon, "optimizer_kind" and "muon". The final
weights are ENCODER_FORMAT (Stage A ``encoder.pt``) and MODEL_FORMAT (Stage B ``model.pt``).
These formats are read by earlier runs' checkpoints: do not change them.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import torch

from vit.train import EXACT_THRESHOLDS, checkpoint_path, list_checkpoints, prune_checkpoints

from .config import MUON_ARGS, UsageError, jsonable, muon_settings, option

CKPT_FORMAT_A = "ad-vit-stage-a/1"
CKPT_FORMAT_B = "ad-vit-stage-b/1"
ENCODER_FORMAT = "ad-vit-encoder/1"
MODEL_FORMAT = "ad-vit-model/1"
# Arguments that fix the trajectory (batches, masks, schedule) or the monitor set: a resumed
# run must use the checkpoint's values.
RESUME_FIXED = ("seed", "batch", "steps", "lr", "warmup", "shards", "monitor_split",
                "monitor_per_level", "sampling", "schedule", "decay_steps", "shares", "curriculum")
RESUME_FIXED_B = RESUME_FIXED + ("encoder", "eval_data", "eval_splits", "eval_thresholds",
                                 "init_model")
# Values of RESUME_FIXED keys in checkpoints written before the key existed.
RESUME_DEFAULTS = {"sampling": "replace", "schedule": "cosine", "decay_steps": None,
                   "shares": None, "curriculum": None}
# Stage B checkpoints written before --eval-thresholds / --init-model existed used these.
RESUME_DEFAULTS_B = {**RESUME_DEFAULTS, "eval_thresholds": list(EXACT_THRESHOLDS), "init_model": None}


def resume_source(args: argparse.Namespace) -> Path | None:
    """The checkpoint to resume from, or None for a fresh run; refuses to overwrite a run."""
    existing = list_checkpoints(args.out)
    if args.resume is None:
        if existing:
            raise UsageError(f"{args.out} already holds checkpoints (latest {existing[-1][1].name}); "
                             "pass --resume auto to continue that run, or choose another --out")
        return None
    if args.resume == "auto":
        if not existing:
            print(f"--resume auto: no checkpoint in {args.out}, starting a fresh run", flush=True)
            return None
        return existing[-1][1]
    path = Path(args.resume)
    if not path.is_file():
        raise UsageError(f"--resume: {path} not found")
    return path


def check_resume_optimizer(ckpt: dict[str, Any], path: Path, args: argparse.Namespace) -> None:
    kind = ckpt.get("optimizer_kind", "adamw")
    if kind != args.optimizer:
        raise UsageError(f"{path} was trained with --optimizer {kind}, this run asks for "
                         f"--optimizer {args.optimizer}; pass --optimizer {kind} to resume it")
    if kind == "muon":
        saved, now = ckpt["muon"], muon_settings(args)
        differ = [f"{option(k)} {saved[k]} (given {now[k]})" for k in MUON_ARGS if saved[k] != now[k]]
        if differ:
            raise UsageError(f"{path} was trained with different Muon settings; pass the "
                             "checkpoint's values: " + ", ".join(differ))


def load_resume(args: argparse.Namespace, stage: str) -> tuple[Path | None, dict[str, Any] | None]:
    """(path, checkpoint) to resume from, or (None, None) for a fresh run. Refuses a checkpoint of
    the other stage, or one whose trajectory settings or optimizer differ from ``args``."""
    path = resume_source(args)
    if path is None:
        return None, None
    fmt, fixed, defaults = ((CKPT_FORMAT_A, RESUME_FIXED, RESUME_DEFAULTS) if stage == "A" else
                            (CKPT_FORMAT_B, RESUME_FIXED_B, RESUME_DEFAULTS_B))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format") != fmt:
        raise UsageError(f"{path}: not a Stage {stage} checkpoint")
    saved, now = {**defaults, **ckpt["args"]}, jsonable(args)
    differ = [f"{option(k)} {saved[k]} (given {now[k]})" for k in fixed if saved[k] != now[k]]
    if differ:
        raise UsageError(f"{path} was trained with different settings; pass the "
                         "checkpoint's values: " + ", ".join(differ))
    check_resume_optimizer(ckpt, path, args)
    if ckpt["args"]["data"] != str(args.data):
        print(f"note: checkpoint was trained on {ckpt['args']['data']}, now reading {args.data}")
    return path, ckpt


def restore_progress(ckpt: dict[str, Any], optimizer: torch.optim.Optimizer,
                     best_key: str) -> tuple[int, float, int | None, float]:
    """Load the optimizer and torch RNG state; returns (step, best, best_step, elapsed)."""
    optimizer.load_state_dict(ckpt["optimizer"])
    torch.set_rng_state(ckpt["torch_rng"])
    return int(ckpt["step"]), float(ckpt[best_key]), ckpt["best_step"], float(ckpt["elapsed"])


def optimizer_record(args: argparse.Namespace) -> dict[str, Any]:
    """Checkpoint fields naming the optimizer. AdamW writes none: a checkpoint without
    "optimizer_kind" is an AdamW checkpoint."""
    if args.optimizer == "adamw":
        return {}
    return {"optimizer_kind": args.optimizer, "muon": muon_settings(args)}


def save_step(args: argparse.Namespace, step: int, write: Callable[[Path], None],
              record: Callable[[dict[str, Any]], None]) -> None:
    """Write the step checkpoint, prune old ones to --keep, log and print it."""
    path = checkpoint_path(args.out, step)
    write(path)
    removed = prune_checkpoints(args.out, args.keep)
    record({"event": "checkpoint", "step": step, "path": str(path),
            "removed": [p.name for p in removed]})
    print(f"checkpoint {path}", flush=True)
