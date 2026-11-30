"""Trainer arguments and the provenance stamp each start or resume writes."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import torch

from vit.data.loading import expand_segments, resolve_data_dir
from vit.data.sampling import parse_mix
from vit.optim import SCHEDULES

AOTRITON_ENV = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
MUON_ARGS = ("muon_lr", "muon_momentum", "muon_wd", "muon_lr_adjust", "muon_qkv")
REPO = Path(__file__).resolve().parents[4]


class UsageError(Exception):
    """Invalid arguments or inputs (exit code 2)."""


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train_encoder.py", description="Train the ViT encoder (Stage A or B).")
    add = p.add_argument
    add("--stage", required=True, choices=("A", "B"))
    add("--data", action="append", required=True, help="dataset dirs (comma list or repeated; segment folders ok)")
    add("--out", type=Path, required=True)
    add("--steps", type=int, required=True)
    add("--lr", type=float, required=True, help="AdamW peak")
    add("--muon-lr", type=float, required=True, help="Muon peak")
    add("--muon-momentum", type=float, default=0.95)
    add("--muon-wd", type=float, default=0.1)
    add("--warmup", type=int, help="default: Stage A 1000, Stage B 500")
    add("--schedule", choices=sorted(SCHEDULES), default="cosine")
    add("--decay-frac", type=float, default=0.1, help="wsd: share of steps in the final decay")
    add("--decay-steps", type=int, help="wsd: decay steps (overrides --decay-frac)")
    add("--final-ratio", type=float, default=0.1, help="rate at the last step / peak")
    add("--shares", default="10,20,20,25,25", help="L0..L4 shares, or 'STEP:L0,..,L4;STEP:...' by absolute step")
    add("--batch", type=int, default=64)
    add("--seed", type=int, default=0)
    add("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add("--threads", type=int, default=8)
    add("--compile", action="store_true")
    add("--log-every", type=int, default=100)
    add("--eval-every", type=int, default=2000)
    add("--eval-workers", type=int, default=8, help="processes scoring eval batches (0: none)")
    add("--ckpt-every", type=int, default=2000)
    add("--keep", type=int, default=3, help="step checkpoints kept (plus best.pt)")
    add("--eval-at-start", action=argparse.BooleanOptionalAction, default=True)
    add("--resume", metavar="PATH|auto")
    add("--encoder", type=Path, help="Stage A encoder.pt to start from (heads fresh)")
    add("--init-model", type=Path, help="Stage B model.pt to start from (optimizer fresh)")
    add("--eval-data", type=Path)
    add("--eval-splits", nargs="+", default=["heldout_encodings"])
    add("--cache-root", type=Path, default=Path("runs/cache"), help="label caches: DIR/<dataset name>")
    add("--optimizer", choices=("muon",), default="muon")      # accepted for old scripts
    add("--sampling", choices=("shuffle",), default="shuffle")
    add("--attention", choices=("sdpa",), default="sdpa")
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
        text += f"; ROCm {torch.version.hip}; {AOTRITON_ENV}=" + (val or "unset: attention materializes the scores")
    return text


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def stamp_run(args: Any, argv: Sequence[str]) -> Path:
    """<out>/provenance/<UTC>.json (command, commit, dataset.json hashes, versions) and <UTC>.diff."""
    stamp_dir = Path(args.out) / "provenance"
    stamp_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    diff = _git("diff", "HEAD", "--binary")
    datasets = [Path(d) for d in args.datasets] + ([Path(args.eval_data)] if args.eval_data else [])
    record = {
        "time_utc": now, "argv": [sys.executable, *sys.argv[:1], *argv],
        "git": {"commit": _git("rev-parse", "HEAD").strip(),
                "uncommitted": _git("status", "--porcelain", "--untracked-files=no").splitlines(),
                "diff_file": f"{now}.diff" if diff else None},
        "datasets": {str(d): _sha256(d / "dataset.json") for d in datasets},
        "python": platform.python_version(), "torch": torch.__version__, "host": platform.node(),
    }
    (stamp_dir / f"{now}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if diff:
        (stamp_dir / f"{now}.diff").write_text(diff, encoding="utf-8")
    return stamp_dir / f"{now}.json"
