"""Command-line arguments of the trainer."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Sequence

import torch

from vit.data.loading import expand_segments, resolve_data_dir  # noqa: F401  (launcher imports it here)
from vit.data.sampling import parse_mix
from vit.optim import SCHEDULES

AOTRITON_ENV = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
MUON_ARGS = ("muon_lr", "muon_momentum", "muon_wd", "muon_lr_adjust", "muon_qkv")


class UsageError(Exception):
    """Invalid arguments or inputs (exit code 2)."""


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train_encoder.py", description="Train the ViT encoder.")
    p.add_argument("--stage", required=True, choices=("A", "B"),
                   help="A: masked-patch pretraining; B: supervised fields, lengths and classes")
    p.add_argument("--data", action="append", required=True, metavar="DIR[,DIR...]",
                   help="dataset dirs (or a folder of segments); Stage A takes one")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--lr", type=float, required=True, help="AdamW peak rate")
    p.add_argument("--muon-lr", type=float, required=True, help="Muon peak rate")
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, help="warmup steps (default: Stage A 1000, Stage B 500)")
    p.add_argument("--schedule", choices=sorted(SCHEDULES), default="cosine")
    p.add_argument("--decay-frac", type=float, default=0.1, help="wsd: share of steps in the final decay")
    p.add_argument("--decay-steps", type=int, help="wsd: decay length in steps (overrides --decay-frac)")
    p.add_argument("--final-ratio", type=float, default=0.1, help="rate at the last step / peak")
    p.add_argument("--shares", default="10,20,20,25,25", metavar="L0,..,L4 | STEP:L0,..,L4;...",
                   help="level shares, fixed or by absolute step, e.g. '0:50,50,0,0,0;2000:10,40,50,0,0'")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--compile", action="store_true", help="torch.compile the encoder for training steps")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-workers", type=int, default=8, help="processes scoring eval batches (0: none)")
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--keep", type=int, default=3, help="step checkpoints kept (plus best.pt)")
    p.add_argument("--eval-at-start", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", metavar="PATH|auto")
    p.add_argument("--encoder", type=Path, help="Stage A encoder.pt to start from (heads fresh)")
    p.add_argument("--init-model", type=Path, help="Stage B model.pt to start from (optimizer fresh)")
    p.add_argument("--eval-data", type=Path)
    p.add_argument("--eval-splits", nargs="+", default=["heldout_encodings"])
    p.add_argument("--cache-root", type=Path, default=Path("runs/cache"),
                   help="label caches, one per dataset: DIR/<dataset name>")
    # Accepted for old scripts; each has one value.
    p.add_argument("--optimizer", choices=("muon",), default="muon")
    p.add_argument("--sampling", choices=("shuffle",), default="shuffle")
    p.add_argument("--attention", choices=("sdpa",), default="sdpa")
    args = p.parse_args(argv)
    args.muon_lr_adjust, args.muon_qkv = "original", "split"
    if args.warmup is None:
        args.warmup = 1000 if args.stage == "A" else 500
    args.monitor_split, args.monitor_per_level, args.eval_thresholds = "seen", 2000, [1.0, 1.5]

    try:
        args.mix = parse_mix(args.shares)
    except ValueError as exc:
        raise UsageError(f"--shares: {exc}") from None
    for name in ("batch", "steps", "log_every", "eval_every", "ckpt_every", "keep", "threads"):
        if getattr(args, name) < 1:
            raise UsageError(f"--{name.replace('_', '-')} must be positive")
    if not 0 <= args.warmup <= args.steps:
        raise UsageError("--warmup must be between 0 and --steps")
    if args.schedule == "wsd":
        if args.decay_steps is None:
            args.decay_steps = max(1, int(args.steps * args.decay_frac + 1e-9))
        if not 1 <= args.decay_steps <= args.steps - max(args.warmup, 1):
            raise UsageError(f"wsd decay must be between 1 and {args.steps - max(args.warmup, 1)} steps")
    else:
        args.decay_steps = None
    for path in (args.encoder, args.init_model):
        if path is not None and not path.is_file():
            raise UsageError(f"{path} not found")
    if args.encoder is not None and args.init_model is not None:
        raise UsageError("--encoder and --init-model exclude each other")
    args.device = torch.device(args.device)
    if args.device.type == "cuda" and not torch.cuda.is_available():
        raise UsageError("--device cuda but no GPU is visible to torch")
    names = [Path(x.strip()) for item in args.data for x in item.split(",") if x.strip()]
    try:
        args.datasets = [resolve_data_dir(d) for d in expand_segments(names)]
        if args.eval_data is not None:
            args.eval_data = resolve_data_dir(args.eval_data)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    if len({d.resolve() for d in args.datasets}) != len(args.datasets):
        raise UsageError("--data names a dataset twice")
    if args.stage == "A" and len(args.datasets) > 1:
        raise UsageError("Stage A takes one --data dataset")
    args.data = args.datasets[0]
    return args


def jsonable(args: argparse.Namespace) -> dict[str, Any]:
    """The arguments as JSON values, for logs and checkpoints."""
    def conv(v: Any) -> Any:
        if isinstance(v, (Path, torch.device)):
            return str(v)
        return [conv(x) for x in v] if isinstance(v, (list, tuple)) else v
    return {k: conv(v) for k, v in vars(args).items() if k != "mix"}


def describe_device(device: torch.device) -> str:
    if device.type != "cuda":
        return f"device {device}, {torch.get_num_threads()} CPU threads"
    text = f"device {device} ({torch.cuda.get_device_name(device)})"
    if torch.version.hip:
        val = os.environ.get(AOTRITON_ENV)
        text += (f"; ROCm {torch.version.hip}; {AOTRITON_ENV}={val}" if val else
                 f"; ROCm {torch.version.hip}; {AOTRITON_ENV} is NOT set, so attention materializes "
                 "the score matrix")
    return text
