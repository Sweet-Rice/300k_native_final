"""Command-line arguments of the trainer: parsing, validation, defaults, and the one-line
descriptions printed in the startup header."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import torch

from vit.data import (
    DATA_ENV, LEVELS, MONITOR_PER_LEVEL, STAGE_A_SHARES, STAGE_B_CURRICULUM, STAGE_B_STEPS,
    parse_curriculum, resolve_data_dir,
)
from vit.model import ATTENTION
from vit.muon import LR_ADJUST
from vit.train import (
    EXACT_THRESHOLDS, FINAL_LR_RATIO, MUON_LR, MUON_LR_ADJUST, MUON_MOMENTUM, MUON_QKV,
    MUON_WEIGHT_DECAY, OPTIMIZERS, PRECISIONS, SCHEDULES, STAGE_A_LR, STAGE_A_STEPS,
    STAGE_A_WARMUP, STAGE_B_LR, STAGE_B_WARMUP,
)

DESCRIPTION = "Train the ViT encoder: Stage A (masked patch modeling) and Stage B (supervised fine-tuning)."
AOTRITON_ENV = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
MUON_ARGS = ("muon_lr", "muon_momentum", "muon_wd", "muon_lr_adjust", "muon_qkv")
# Defaults of (--steps, --lr, --warmup, --log-every) per stage.
STAGE_DEFAULTS = {"A": (STAGE_A_STEPS, STAGE_A_LR, STAGE_A_WARMUP, 100),
                  "B": (STAGE_B_STEPS, STAGE_B_LR, STAGE_B_WARMUP, 100)}
# Options that only Stage B accepts (argparse dest names).
STAGE_B_ONLY = ("encoder", "eval_data", "cache", "init_model", "cache_root", "data_feed")
POSITIVE_INTS = ("batch", "accum", "steps", "log_every", "threads", "eval_every", "ckpt_every",
                 "keep", "monitor_per_level", "cache_workers")


class UsageError(Exception):
    """Invalid arguments or inputs (exit code 2)."""


def option(dest: str) -> str:
    """The command-line spelling of an argparse dest name."""
    return "--" + dest.replace("_", "-")


def muon_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {k: getattr(args, k) for k in MUON_ARGS}


def describe_speed(args: argparse.Namespace) -> str:
    return f"attention {args.attention}, " + ("compiled" if args.compile else "not compiled")


def describe_optimizer(args: argparse.Namespace) -> str:
    if args.optimizer == "adamw":
        return f"AdamW, peak lr {args.lr:g}"
    return (f"Muon on block matrices (peak lr {args.muon_lr:g}, momentum {args.muon_momentum:g}, "
            f"wd {args.muon_wd:g}, adjust {args.muon_lr_adjust}, qkv {args.muon_qkv}) "
            f"+ AdamW on the rest (peak lr {args.lr:g})")


def describe_schedule(args: argparse.Namespace) -> str:
    """The learning-rate schedule as the run will follow it (for the startup header)."""
    final = f"{100 * FINAL_LR_RATIO:g}%"
    if getattr(args, "lr_range_test", None) is not None:
        return (f"lr range test from {args.lr_range_test:g} x peak to peak at the last step "
                "(no warmup, no decay)")
    if getattr(args, "schedule", "cosine") == "wsd":
        start = args.steps - args.decay_steps
        return (f"warmup {args.warmup}, wsd: flat at peak to step {start - 1}, cosine over the "
                f"last {args.decay_steps} steps ({start}-{args.steps - 1}) to {final} at the last step")
    return f"warmup {args.warmup}, cosine to {final} at the last step"


def _pct(shares: Sequence[float]) -> str:
    return "/".join(f"{100 * x:g}" for x in shares)


def describe_curriculum(args: argparse.Namespace) -> str:
    """The level shares the run samples with (for the startup header), L0..L4 in %."""
    if getattr(args, "shares", None) is not None:
        return f"fixed shares {_pct(_normalized_shares(args.shares))} (L0..L4 %, --shares)"
    if getattr(args, "curriculum", None) is not None:
        table = parse_curriculum(args.curriculum)
        ends = [first for first, _ in table[1:]] + [args.steps]
        return ("curriculum " + "; ".join(f"steps {a}-{min(e, args.steps)}: {_pct(sh)}"
                                          if a < args.steps else
                                          f"from step {a}: {_pct(sh)} (not reached)"
                                          for (a, sh), e in zip(table, ends))
                + " (L0..L4 %, --curriculum, absolute steps)")
    if getattr(args, "stage", "B") == "A":
        return f"fixed shares {_pct(STAGE_A_SHARES)} (L0..L4 %, Stage A default)"
    return ("curriculum " + "; ".join(f"steps {a * args.steps // STAGE_B_STEPS}-{e * args.steps // STAGE_B_STEPS}: "
                                      + _pct(sh) for a, e, sh in STAGE_B_CURRICULUM)
            + f" (L0..L4 %, default table scaled by {args.steps}/{STAGE_B_STEPS})")


def _normalized_shares(text: str) -> tuple[float, ...]:
    values = tuple(float(x) for x in text.split(","))
    total = sum(values)
    return tuple(v / total for v in values)



def expand_segments(dirs: list[Path]) -> list[Path]:
    """A dataset built in segments (``segments.json``, see datagen.dataset.segment) stands for
    its segment datasets, in order."""
    out: list[Path] = []
    for d in dirs:
        listing = Path(d) / "segments.json"
        if listing.is_file():
            names = json.loads(listing.read_text(encoding="utf-8"))["segments"]
            missing = [n for n in names if not (Path(d) / n / "dataset.json").is_file()]
            if missing:
                raise ValueError(f"dataset {d}: segments not built yet: {missing}")
            out.extend(Path(d) / n for n in names)
        else:
            out.append(d)
    return out


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train_encoder.py", description=DESCRIPTION)
    p.add_argument("--stage", required=True, choices=("A", "B"))
    p.add_argument("--data", action="append", metavar="DIR[,DIR...]",
                   help=f"dataset directory (default ${DATA_ENV}); Stage B takes several (repeat the "
                        "option or give a comma list): train and seen are their per-level union")
    p.add_argument("--shards", type=int, nargs="+", metavar="N",
                   help="load only these train shard numbers (default: all)")
    p.add_argument("--batch", type=int, default=64,
                   help="windows per optimizer step")
    p.add_argument("--accum", type=int, default=1,
                   help="split the batch into this many micro-batches and average their gradients")
    p.add_argument("--steps", type=int, help="optimizer steps (default: Stage A 20000)")
    p.add_argument("--lr", type=float, help="peak learning rate (default: Stage A 5e-4)")
    p.add_argument("--warmup", type=int, help="linear warmup steps (default: Stage A 1000)")
    p.add_argument("--schedule", choices=SCHEDULES, default="cosine",
                   help="cosine: warmup then a half cosine to 10%% of the peak at the last step "
                        "(default); wsd: warmup, flat at the peak, then a half cosine to 10%% of the "
                        "peak over the last --decay-steps steps. Every param group, every stage")
    p.add_argument("--decay-steps", type=int, metavar="N",
                   help="wsd only: length of the final decay (default 10%% of --steps)")
    p.add_argument("--lr-range-test", type=float, metavar="START_RATIO",
                   help="learning-rate range test instead of warmup + cosine: every group's rate rises "
                        "exponentially from START_RATIO x its peak at step 0 to its peak at the last "
                        "step (--warmup ignored; not with --schedule wsd). Pair with a small "
                        "--log-every and read loss against lr")
    p.add_argument("--precision", choices=PRECISIONS, default="bf16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=8, help="CPU threads (torch.set_num_threads)")
    p.add_argument("--seed", type=int, default=0,
                   help="seeds the model init and the batch draws (Stage A: also the masks)")
    p.add_argument("--log", type=Path, metavar="FILE",
                   help="JSON-lines log (Stage A default: OUT/log.jsonl, appended)")
    p.add_argument("--log-every", type=int, help="default: 100")
    o = p.add_argument_group("optimizer")
    o.add_argument("--optimizer", choices=OPTIMIZERS, default="adamw",
                   help="adamw (the docs' setting), or muon: Muon on the encoder blocks' attention "
                        "and MLP matrices, AdamW (at --lr) on everything else (default adamw)")
    o.add_argument("--muon-lr", type=float,
                   help=f"peak rate of the Muon group, same schedule shape as --lr (default "
                        f"{MUON_LR:g}, torch.optim.Muon's default: a placeholder that must be swept)")
    o.add_argument("--muon-momentum", type=float, help=f"Muon momentum (default {MUON_MOMENTUM})")
    o.add_argument("--muon-wd", type=float,
                   help=f"Muon decoupled weight decay, applied as lr x wd per step "
                        f"(default {MUON_WEIGHT_DECAY})")
    o.add_argument("--muon-lr-adjust", choices=LR_ADJUST,
                   help=f"Muon's per-matrix rate scaling (default {MUON_LR_ADJUST})")
    o.add_argument("--muon-qkv", choices=MUON_QKV,
                   help="split: orthogonalise query, key and value separately; stacked: the 3d x d "
                        "in-projection as one matrix (default split)")
    s = p.add_argument_group("speed (every stage; neither changes the model, its checkpoints or "
                             "the mathematics, so a resume may use other values than its run)")
    s.add_argument("--attention", choices=ATTENTION, default="mha",
                   help="mha: nn.TransformerEncoder's own forward; sdpa: a hand-written "
                        "pre-norm block over the same parameters with scaled_dot_product_attention "
                        "(default mha)")
    s.add_argument("--compile", action="store_true",
                   help="torch.compile the embedding and encoder blocks (dynamic=False) for "
                        "training steps; evaluation stays uncompiled")
    a = p.add_argument_group("Stage A and Stage B")
    a.add_argument("--out", type=Path, metavar="DIR",
                   help="checkpoint directory (default runs/stage-a, runs/stage-b)")
    a.add_argument("--resume", metavar="PATH|auto",
                   help="continue from a checkpoint; 'auto' = the latest step-*.pt in --out "
                        "(starts fresh if there is none)")
    a.add_argument("--eval-every", type=int, default=2000, help="monitor evaluation interval")
    a.add_argument("--ckpt-every", type=int, default=2000, help="checkpoint interval")
    a.add_argument("--keep", type=int, default=3, help="step checkpoints kept (plus best.pt)")
    a.add_argument("--monitor-split", default="seen",
                   help="split the monitor windows come from (default seen)")
    a.add_argument("--monitor-per-level", type=int, default=MONITOR_PER_LEVEL,
                   help=f"monitor windows per level (default {MONITOR_PER_LEVEL})")
    a.add_argument("--eval-batch", type=int,
                   help="windows per forward pass in evaluation (default: the micro-batch size)")
    a.add_argument("--eval-at-start", action=argparse.BooleanOptionalAction, default=True,
                   help="evaluate before the first step of a fresh run (chance reference)")
    a.add_argument("--sampling", choices=("replace", "shuffle"), default="replace",
                   help="windows within a level: 'replace' draws with replacement; 'shuffle' walks a "
                        "seeded permutation of the level and starts a new one when it runs out, so no "
                        "window repeats before its level is used up (levels are drawn the same either "
                        "way; stored in the checkpoint, a resume must pass the same value)")
    a.add_argument("--stop-at", type=int, metavar="STEP",
                   help="checkpoint and exit 0 after this many steps (the schedule still uses --steps)")
    a.add_argument("--shares", metavar="L0,L1,L2,L3,L4",
                   help="fixed level shares for every step (normalised), e.g. 10,10,10,35,35, "
                        "instead of the default (Stage A: 10/20/20/25/25 every step; Stage B: the "
                        "curriculum table scaled to --steps). Excludes --curriculum")
    a.add_argument("--curriculum", metavar="STEP:L0,..,L4;STEP:...",
                   help="level shares by ABSOLUTE step: entries 'STEP:L0,L1,L2,L3,L4' separated by "
                        "';', the first at step 0, steps increasing, shares in %% normalised per "
                        "entry; each entry holds until the next, the last until the end, e.g. "
                        "'0:50,50,0,0,0;2000:10,40,50,0,0;8000:10,20,30,40,0;14000:10,20,20,25,25;"
                        "20000:10,10,10,35,35'. Excludes --shares")
    b = p.add_argument_group("Stage B")
    b.add_argument("--encoder", type=Path, metavar="FILE",
                   help="Stage A encoder weights (encoder.pt) to start from; heads start fresh. "
                        "Without it the model starts from random init (the no-pretraining baseline)")
    b.add_argument("--init-model", type=Path, metavar="FILE",
                   help="full Stage B weights (model.pt of a finished run) to continue from: encoder "
                        "and heads are loaded, the optimizer and schedule start fresh. Excludes --encoder")
    b.add_argument("--eval-data", type=Path, metavar="DIR",
                   help="dataset holding the held-out splits to monitor (besides --monitor-split "
                        "of --data); the best checkpoint is chosen on the last of --eval-splits")
    b.add_argument("--eval-splits", nargs="+", default=["heldout_encodings"], metavar="SPLIT",
                   help="splits of --eval-data to monitor (default heldout_encodings)")
    b.add_argument("--cache", type=Path, metavar="DIR",
                   help="directory of the compact label cache (default runs/cache/<dataset name>)")
    b.add_argument("--cache-root", type=Path, metavar="DIR",
                   help="directory of existing label caches, one per dataset (DIR/<dataset name>), "
                        "used read-only when one matches; missing ones are built under "
                        "runs/cache/<dataset name>")
    b.add_argument("--data-feed", type=Path, metavar="FILE",
                   help="text file of extra dataset dirs, one per line, re-read at every checkpoint: "
                        "a listed dir whose dataset.json exists and that is not in use yet joins the "
                        "run at the next step (recorded in the checkpoint; a resume rejoins at the "
                        "same steps)")
    b.add_argument("--cache-workers", type=int, default=8,
                   help="processes that build the label cache the first time (default 8)")
    b.add_argument("--eval-thresholds", type=float, nargs="+", default=list(EXACT_THRESHOLDS),
                   metavar="T",
                   help="field-decoder distance thresholds; the first (default 1.0, metrics.py's) "
                        "gives the full metrics and picks best.pt, each other adds field F1 and "
                        "exact-format rate (default 1.0 1.5)")
    b.add_argument("--eval-workers", type=int, default=8,
                   help="processes that score evaluation batches (field decoding and metrics) "
                        "while the GPU runs the next ones; 0 scores in the main process (default 8)")
    args = p.parse_args(argv)
    for name, value in zip(("steps", "lr", "warmup", "log_every"), STAGE_DEFAULTS[args.stage]):
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.out is None:
        args.out = Path("runs/stage-b" if args.stage == "B" else "runs/stage-a")
    if args.stage != "B":
        given = [n for n in STAGE_B_ONLY if getattr(args, n) is not None]
        if given:
            raise UsageError(f"{option(given[0])} is a Stage B option")
    if args.encoder is not None and not args.encoder.is_file():
        raise UsageError(f"--encoder: {args.encoder} not found")
    elif args.init_model is not None and (args.encoder is not None or not args.init_model.is_file()):
        raise UsageError("--init-model: file not found, or given together with --encoder")
    if args.shares is not None and args.curriculum is not None:
        raise UsageError("--shares and --curriculum are mutually exclusive")
    if args.curriculum is not None:
        try:
            parse_curriculum(args.curriculum)
        except ValueError as exc:
            raise UsageError(f"--curriculum: {exc}") from None
    if args.shares is not None:
        try:
            values = tuple(float(x) for x in args.shares.split(","))
        except ValueError:
            values = ()
        if len(values) != LEVELS or not all(math.isfinite(v) for v in values) \
                or min(values) < 0 or sum(values) <= 0:
            raise UsageError(f"--shares: need {LEVELS} non-negative numbers with a positive sum")
    for name in POSITIVE_INTS:
        if getattr(args, name) < 1:
            raise UsageError(f"{option(name)} must be positive")
    if args.eval_workers < 0:
        raise UsageError("--eval-workers must not be negative")
    if args.eval_batch is not None and args.eval_batch < 1:
        raise UsageError("--eval-batch must be positive")
    if args.stop_at is not None and not 1 <= args.stop_at <= args.steps:
        raise UsageError("--stop-at must be between 1 and --steps")
    if args.warmup < 0 or args.warmup > args.steps:
        raise UsageError("--warmup must be between 0 and --steps")
    if args.lr_range_test is not None and not 0 < args.lr_range_test < 1:
        raise UsageError("--lr-range-test START_RATIO must be in (0, 1)")
    if args.schedule == "wsd":
        if args.lr_range_test is not None:
            raise UsageError("--lr-range-test and --schedule wsd are mutually exclusive")
        if args.decay_steps is None:
            args.decay_steps = max(1, args.steps // 10)
        if not 1 <= args.decay_steps <= args.steps - max(args.warmup, 1):
            raise UsageError(f"--decay-steps must be between 1 and --steps - --warmup "
                             f"({args.steps - max(args.warmup, 1)})")
    elif args.decay_steps is not None:
        raise UsageError("--decay-steps needs --schedule wsd")
    if args.batch % args.accum:
        raise UsageError(f"--batch {args.batch} is not divisible by --accum {args.accum}")
    given = [k for k in MUON_ARGS if getattr(args, k) is not None]
    if args.optimizer == "adamw" and given:
        raise UsageError(f"{option(given[0])} needs --optimizer muon")
    if args.optimizer == "muon":
        for name, value in zip(MUON_ARGS, (MUON_LR, MUON_MOMENTUM, MUON_WEIGHT_DECAY,
                                           MUON_LR_ADJUST, "split")):
            if getattr(args, name) is None:
                setattr(args, name, value)
        if not args.muon_lr > 0:
            raise UsageError("--muon-lr must be positive")
        if not 0 <= args.muon_momentum < 1:
            raise UsageError("--muon-momentum must be in [0, 1)")
        if args.muon_wd < 0:
            raise UsageError("--muon-wd must not be negative")
    try:
        args.device = torch.device(args.device)
    except RuntimeError as exc:
        raise UsageError(f"--device: {exc}") from None
    if args.device.type == "cuda" and not torch.cuda.is_available():
        raise UsageError("--device cuda but no GPU is visible to torch")
    names = [x.strip() for item in (args.data or []) for x in item.split(",") if x.strip()]
    if len(names) > 1 and args.stage != "B":
        raise UsageError("several --data datasets are a Stage B option")
    if len(names) > 1 and (args.cache is not None or args.shards is not None):
        raise UsageError("--cache and --shards take a single --data dataset (with several, use "
                         "--cache-root; caches go to runs/cache/<dataset name>)")
    try:
        # a folder of segments (segments.json) has no dataset.json itself: expand it first
        args.datasets = [resolve_data_dir(d) for d in expand_segments([Path(n) for n in names])] \
            or [resolve_data_dir(None)]
        if len({d.resolve() for d in args.datasets}) != len(args.datasets):
            raise ValueError("--data names a dataset twice")
        args.data = args.datasets[0]
        if args.eval_data is not None:
            args.eval_data = resolve_data_dir(args.eval_data)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    if args.stage == "B" and args.cache is None and len(args.datasets) == 1 and args.cache_root is None:
        args.cache = Path("runs/cache") / args.data.resolve().name
    return args


def describe_device(device: torch.device) -> str:
    if device.type != "cuda":
        return f"device {device}, {torch.get_num_threads()} CPU threads"
    name = torch.cuda.get_device_name(device)
    text = f"device {device} ({name})"
    if torch.version.hip:
        val = os.environ.get(AOTRITON_ENV)
        text += (f"; ROCm {torch.version.hip}; {AOTRITON_ENV}={val}" if val else
                 f"; ROCm {torch.version.hip}; {AOTRITON_ENV} is NOT set, so attention materializes "
                 "the score matrix")
    return text


def jsonable(args: argparse.Namespace) -> dict[str, Any]:
    """The arguments for logs and checkpoints. An AdamW run leaves out the optimizer arguments,
    so its records are the same as before Muon was added."""
    skip = ("optimizer", *MUON_ARGS) if args.optimizer == "adamw" else ()
    out = {}
    for k, v in vars(args).items():
        if k not in skip:
            out[k] = (str(v) if isinstance(v, (Path, torch.device))
                      else [str(x) for x in v] if isinstance(v, list) and v and isinstance(v[0], Path)
                      else v)
    return out


def optimizer_record(args: argparse.Namespace) -> dict[str, Any]:
    """Checkpoint fields naming the optimizer. AdamW writes none: a checkpoint without
    "optimizer_kind" is an AdamW checkpoint."""
    if args.optimizer == "adamw":
        return {}
    return {"optimizer_kind": args.optimizer, "muon": muon_settings(args)}
