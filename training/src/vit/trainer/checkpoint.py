"""Checkpoint files, final weights and the resume rules. Format strings are read by older runs'
files: do not change them."""
from __future__ import annotations

import argparse
import dataclasses
import os
import re
from pathlib import Path
from typing import Any

import torch

from vit.model import ViTConfig, ViTEncoder

from .config import MUON_ARGS, UsageError, jsonable

CKPT_FORMAT = {"A": "ad-vit-stage-a/1", "B": "ad-vit-stage-b/1"}
ENCODER_FORMAT = "ad-vit-encoder/1"
MODEL_FORMAT = "ad-vit-model/1"
ENCODER_PREFIXES = ("embed.", "encoder.")
# Settings that fix the trajectory or the monitors; a resume must match the checkpoint. Values
# are the ones older checkpoints imply when they lack the key.
RESUME_FIXED = {"seed": None, "batch": None, "steps": None, "lr": None, "warmup": None,
                "schedule": "cosine", "decay_steps": None, "final_ratio": 0.1, "shares": None,
                "sampling": "replace", "monitor_split": "seen", "monitor_per_level": 2000}
RESUME_FIXED_B = {**RESUME_FIXED, "encoder": None, "eval_data": None, "eval_splits": None,
                  "eval_thresholds": [1.0, 1.5], "init_model": None}
_CKPT_RE = re.compile(r"^step-(\d{8})\.pt$")


def checkpoint_path(out: Path, step: int) -> Path:
    return Path(out) / f"step-{step:08d}.pt"


def list_checkpoints(out: Path) -> list[tuple[int, Path]]:
    out = Path(out)
    if not out.is_dir():
        return []
    return sorted((int(m.group(1)), out / m.group(0)) for m in map(_CKPT_RE.match, os.listdir(out)) if m)


def prune_checkpoints(out: Path, keep: int) -> list[Path]:
    """Delete all but the last keep step checkpoints (best.pt is not one)."""
    doomed = [p for _, p in list_checkpoints(out)[:-keep]]
    for p in doomed:
        p.unlink()
    return doomed


def save_atomic(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def encoder_state(model: ViTEncoder) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith(ENCODER_PREFIXES)}


def load_encoder_weights(model: ViTEncoder, path: Path) -> dict[str, Any]:
    """Load a Stage A encoder.pt into the embedding and encoder; returns its metadata."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dataclasses.asdict(model.cfg)
    for name, value in blob["config"].items():
        if name not in ("masked_patch_head", "dropout") and cfg.get(name) != value:
            raise ValueError(f"{path}: config {name}={value!r}, model has {cfg.get(name)!r}")
    want = {k for k in model.state_dict() if k.startswith(ENCODER_PREFIXES)}
    if want != set(blob["state"]):
        raise ValueError(f"{path}: encoder keys differ")
    model.load_state_dict(blob["state"], strict=False)
    return {k: v for k, v in blob.items() if k != "state"}


def load_model(path: Path) -> tuple[ViTEncoder, dict[str, Any]]:
    """A Stage B model from model.pt ("state") or a step checkpoint / best.pt ("model")."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = ViTEncoder(ViTConfig(**blob["config"]))
    model.load_state_dict(blob["state"] if "state" in blob else blob["model"])
    return model, blob


def resume_source(args: argparse.Namespace) -> Path | None:
    """The checkpoint to resume from, or None; refuses to overwrite a run."""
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
    if not Path(args.resume).is_file():
        raise UsageError(f"--resume: {args.resume} not found")
    return Path(args.resume)


def load_resume(args: argparse.Namespace) -> tuple[Path | None, dict[str, Any] | None]:
    """(path, checkpoint), or (None, None) for a fresh run. Refuses a checkpoint of the other
    stage or whose settings differ from args."""
    path = resume_source(args)
    if path is None:
        return None, None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format") != CKPT_FORMAT[args.stage]:
        raise UsageError(f"{path}: not a Stage {args.stage} checkpoint")
    if ckpt.get("optimizer_kind") != "muon":
        raise UsageError(f"{path}: not a Muon checkpoint; only its weights can be used (--init-model)")
    saved = dict(ckpt["args"])
    if saved.get("curriculum") is not None:     # older checkpoints kept staged shares here
        saved["shares"] = saved["curriculum"]
    fixed = RESUME_FIXED_B if args.stage == "B" else RESUME_FIXED
    now = jsonable(args)
    differ = [f"--{k.replace('_', '-')} {saved.get(k, d)} (given {now[k]})" for k, d in fixed.items()
              if saved.get(k, d) != now[k]]
    differ += [f"--{k.replace('_', '-')} {ckpt['muon'][k]} (given {now[k]})" for k in MUON_ARGS
               if ckpt["muon"][k] != now[k]]
    if differ:
        raise UsageError(f"{path} was trained with different settings; pass the checkpoint's "
                         "values: " + ", ".join(differ))
    return path, ckpt
