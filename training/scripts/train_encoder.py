#!/usr/bin/env python3
"""Train the ViT encoder: Stage 0 (overfit one fixed batch), Stage A (masked patch modeling) and
Stage B (supervised fine-tuning).

Stage 0 (training.md "Stages"; architecture.md "Tests before training"): draw one fixed batch
from the ``train`` split and train on it for ``--steps`` steps with the Stage B loss total, all
parameters trainable, dropout 0, AdamW at the Stage B peak rate 3e-4. The batch is stratified by
level with the Stage B curriculum's final mix (10/20/20/25/25%), counts by largest remainder, at
least one window per level when the batch has 5 or more windows; windows within a level are drawn
without replacement with ``--seed``.

Warmup: the Stage B warmup (500 steps) would be the whole run, so Stage 0 defaults to 50 steps
(10% of the run), then cosine to 10% of the peak at the last step (``--warmup``).

Logs every ``--log-every`` steps (each loss term, total, learning rate, gradient norm, seconds
per step) to stdout and as JSON lines to ``--log``. At the end it evaluates the batch once more
without gradients and prints, per term, the first and last value, the floor for this batch, and
whether the term reached it: L_type, L_start, L_len have floor 0; L_SupCon's floor is about the
mean log |P(i)| over anchors; L_group's is the 0.001 mean |mu_f| regularizer at its minimum
(pull and push printed separately). See ``harness.vit.train`` for the bounds.

On a ROCm device, PyTorch's fused attention needs TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 in
the environment before torch starts; without it the attention scores are materialized. The
script reports whether it is set and does not set it.

Stage A (training.md "Stage A", "Optimizer settings", "Monitoring"): masked patch modeling on
the ``train`` split, of which only ``bytes`` and ``level`` are loaded (raw bytes stay in host
memory; bits are unpacked on the device). Each step draws ``--batch`` windows with the level
mix 10/20/20/25/25% (``LevelSampler``, with replacement; ``--shares`` or ``--curriculum``
change the mix, see ``level_shares``) and a 15% span mask; both depend only
on (``--seed``, step), so a resumed run follows the same trajectory. AdamW at peak 5e-4, 1,000
warmup steps, cosine to 10% at step 20,000, clip 1.0, dropout 0, bf16 autocast. Every
``--log-every`` steps (100) a "train" record: loss and masked accuracy averaged over the
training batches since the last record, learning rate, gradient norm before clipping (mean and
max), patches per second, elapsed training time. Every ``--eval-every`` steps (2,000), at the
last step and before the first step of a fresh run, an "eval" record on the monitor set: up to
``--monitor-per-level`` fixed windows per level of ``--monitor-split`` (default ``seen``, which
shares encodings and programs with train; use a held-out split when the dataset has one), each
with a fixed mask; loss and masked accuracy overall and per level, and per-bit accuracy per
field type and per level x field type. Checkpoints (``OUT/step-NNNNNNNN.pt``) every
``--ckpt-every`` steps (2,000), on stop and at the end; the last ``--keep`` (3) are kept, plus
``OUT/best.pt`` at the lowest monitor loss (the docs' "best by exact-format rate" needs Stage B
outputs, so Stage A uses the monitor loss). At the end ``OUT/encoder.pt`` holds the embedding
and encoder weights only (no heads) for Stage B (``harness.vit.train.load_encoder_weights``).
SIGINT or SIGTERM finishes the current step, checkpoints and exits 3; ``--resume auto``
continues. All files are written to a temporary name and renamed.

Optimizer (both stages): AdamW by default, as the docs specify. ``--optimizer muon`` trains the
encoder blocks' attention and MLP matrices with Muon (``harness.vit.muon``; query, key and value
orthogonalised separately unless ``--muon-qkv stacked``) and everything else with AdamW at
``--lr``. Both rates follow the same warmup and cosine from their own peaks (``--muon-lr`` for
Muon) and both are logged ("lr", "lr_muon"). The gradient clip stays one global norm. A Muon
checkpoint records "optimizer_kind" and the Muon settings, and a resume must pass the same
ones; a checkpoint without "optimizer_kind" is an AdamW checkpoint.

Speed (both stages): ``--attention flex --compile`` runs the encoder blocks as a hand-written
pre-norm block with a compiled flex_attention and compiles the embedding and blocks
(``harness.vit.model``); about 1.7x faster per step than the default on the RX 7800 XT. Neither
flag changes the parameters, the state dict or the mathematics (results differ by float
rounding only), so they are recorded in the start and resume records but a resume may change
them. ``--compile`` applies to training steps only; evaluation runs uncompiled (see
``ViTEncoder.compile_encoder``). With ``--attention flex`` the monitor evaluation pads its last
batch to ``--eval-batch`` windows, so flex_attention compiles one evaluation shape. flex needs
bf16 on the GPU, and ``--attention flex --compile`` needs a GPU.

Stage B (training.md "Stage B", "Optimizer settings", "Monitoring"; model.md "Decisions"):
``L_type + L_group + L_start + L_len + 0.5 L_SupCon`` with the cut-instruction rule, exactly as
Stage 0 computes it, on the ``train`` split. Starts from ``--encoder`` (a Stage A
``encoder.pt``: embedding and encoder weights) with fresh heads and a fresh optimizer; without
``--encoder`` from random init (the no-pretraining baseline B2); the log says which. All
labels are read from a compact, memory-mapped cache (``harness.vit.data.open_compact_split``,
built once under ``--cache``, default ``runs/cache/<dataset name>``; 12.2 GiB for 1.28M
windows instead of 37 GB), so RAM holds only what the batches touch. Each step draws
``--batch`` windows by level with the curriculum shares of its step (``curriculum_shares``:
the table's 20,000-step ranges, stretched when ``--steps`` differs), with replacement,
depending only on (``--seed``, step); a background thread prepares the next step's batch.
``--shares`` fixes the mix; ``--curriculum`` gives a table with absolute step boundaries.
AdamW group peak 3e-4, 500 warmup steps, cosine to 10% (``--schedule wsd``: flat at the peak,
then cosine over the last ``--decay-steps``), clip 1.0, bf16. Every ``--log-every``
steps a "train" record: each term averaged since the last record, learning rate(s), gradient
norm (mean and max), the curriculum shares and windows drawn per level, patches per second,
resident memory, GPU peak. Every ``--eval-every`` steps, at the last step and (unless
``--no-eval-at-start``) before the first, one "eval" record per monitor set: ``--monitor-split``
of ``--data`` (default ``seen``) and each of ``--eval-splits`` of ``--eval-data`` (default
``heldout_encodings``; a level the split lacks, L0 here, comes from that dataset's
``heldout_programs``), up to ``--monitor-per-level`` fixed windows per level; each loss term and
the metrics that need no segmentation decoder (field-type macro-F1, field F1, exact-format rate,
length accuracy, clustering ARI), computed with TRUE starts and lengths, overall and per level;
exact-format and field F1 also at field-decoder threshold 1.5. ``OUT/best.pt`` keeps the step
with the highest overall exact-format rate on the last eval split, or on ``--monitor-split``
when there is no ``--eval-data``. Checkpoints, ``--keep``, ``--stop-at``, signals and
``--resume auto`` as Stage A; a resume must keep the trajectory settings plus ``--encoder``,
``--eval-data`` and ``--eval-splits``. At the end ``OUT/model.pt`` holds the full weights for
inference. Accumulation: ``L_type`` and ``L_start`` are exact; ``L_len``, ``L_group`` and
``L_SupCon`` average micro-batch means (see ``harness.vit.train``).

The dataset directory is ``--data`` or ``$AD_TRAIN_DATA``.

Exit status, Stage 0: 0 when every term reached its floor, 1 when one did not. Stages A and B:
0 when the run finished (or reached ``--stop-at``), 1 when the loss or gradient norm became
non-finite, 3 when stopped by a signal. All: 2 on bad arguments or inputs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from harness.vit.data import (
    DATA_ENV, LEVELS, MONITOR_PER_LEVEL, STAGE_A_KEYS, STAGE_A_SHARES, STAGE_B_CURRICULUM,
    STAGE_B_KEYS, STAGE_B_STEPS, LevelSampler, ShuffleLevelSampler, curriculum_shares, load_split, monitor_windows,
    MultiSplit, open_compact_split, parse_curriculum, resolve_data_dir, table_shares,
)
from harness.vit.model import ATTENTION, ViTConfig, ViTEncoder
from harness.vit.muon import LR_ADJUST
from harness.vit.train import (
    FINAL_LR_RATIO, MUON_LR, MUON_LR_ADJUST, MUON_MOMENTUM, MUON_QKV, MUON_WEIGHT_DECAY, OPTIMIZERS,
    PRECISIONS, SCHEDULES,
    EXACT_THRESHOLDS, STAGE_A_LR, STAGE_A_STEPS, STAGE_A_WARMUP, STAGE_B_LR, STAGE_B_WARMUP, TERMS, StageBMonitor,
    batch_to, build_monitor, checkpoint_path, encoder_state, evaluate_stage_a, evaluate_stage_b,
    evaluate_stage_b_monitor, list_checkpoints, load_encoder_weights, lr_at, make_optimizer,
    model_from_config, prune_checkpoints, save_atomic, stage_a_mask, stage_a_train_step,
    stage_b_train_step, train_step,
)

AOTRITON_ENV = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
STAGE_B_PEAK_LR = 3e-4
LOGGED = ("type", "group", "start", "len", "supcon", "total")
MUON_ARGS = ("muon_lr", "muon_momentum", "muon_wd", "muon_lr_adjust", "muon_qkv")


class UsageError(Exception):
    """Invalid arguments or inputs (exit code 2)."""


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def build_optimizer(model: torch.nn.Module, args: argparse.Namespace):
    """AdamW, or Muon + AdamW, as the optimizer arguments say."""
    if args.optimizer == "adamw":
        return make_optimizer(model, args.lr)
    return make_optimizer(model, args.lr, kind="muon", muon_lr=args.muon_lr,
                          muon_momentum=args.muon_momentum, muon_weight_decay=args.muon_wd,
                          muon_lr_adjust=args.muon_lr_adjust, muon_qkv=args.muon_qkv)


def step_lr(args: argparse.Namespace, step: int) -> float | dict[str, float]:
    """The rate(s) of 0-based ``step``: AdamW's, or both groups' from their own peaks."""
    start = getattr(args, "lr_range_test", None)
    if start is not None:  # range test: start * peak at step 0 rising exponentially to peak at the last step
        factor = start ** (1.0 - step / max(args.steps - 1, 1)) if step < args.steps else 1.0
        sched = lambda peak: peak * factor  # noqa: E731
    else:
        sched = lambda peak: lr_at(step, peak, args.warmup, args.steps,  # noqa: E731
                                   schedule=getattr(args, "schedule", "cosine"),
                                   decay=getattr(args, "decay_steps", None))
    lr = sched(args.lr)
    if args.optimizer == "adamw":
        return lr
    return {"adamw": lr, "muon": sched(args.muon_lr)}


def muon_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {k: getattr(args, k) for k in MUON_ARGS}


def set_speed(model: ViTEncoder, args: argparse.Namespace) -> None:
    """Apply --attention and --compile to a model already on its device."""
    model.set_attention(args.attention)
    if args.compile:
        model.compile_encoder()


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


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train_encoder.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--stage", required=True, choices=("0", "A", "B"))
    p.add_argument("--data", action="append", metavar="DIR[,DIR...]",
                   help=f"dataset directory (default ${DATA_ENV}); Stage B takes several (repeat the "
                        "option or give a comma list): train and seen are their per-level union")
    p.add_argument("--shards", type=int, nargs="+", metavar="N",
                   help="load only these train shard numbers (default: all)")
    p.add_argument("--batch", type=int, default=64,
                   help="windows per optimizer step (Stage 0: in the fixed batch)")
    p.add_argument("--accum", type=int, default=1,
                   help="split the batch into this many micro-batches and average their gradients")
    p.add_argument("--steps", type=int, help="optimizer steps (default: Stage 0 500, Stage A 20000)")
    p.add_argument("--lr", type=float, help="peak learning rate (default: Stage 0 3e-4, Stage A 5e-4)")
    p.add_argument("--warmup", type=int, help="linear warmup steps (default: Stage 0 50, Stage A 1000)")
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
    p.add_argument("--log-every", type=int, help="default: Stage 0 25, Stage A 100")
    p.add_argument("--tol", type=float, default=0.02,
                   help="Stage 0: a term has reached its floor when last - floor <= this")
    o = p.add_argument_group("optimizer (Stage 0 and Stage A)")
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
                   help="mha: nn.TransformerEncoder's own forward; sdpa / flex: a hand-written "
                        "pre-norm block over the same parameters with scaled_dot_product_attention "
                        "/ compiled flex_attention (default mha)")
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
    defaults = {"0": (500, STAGE_B_PEAK_LR, 50, 25),
                "A": (STAGE_A_STEPS, STAGE_A_LR, STAGE_A_WARMUP, 100),
                "B": (STAGE_B_STEPS, STAGE_B_LR, STAGE_B_WARMUP, 100)}[args.stage]
    for name, value in zip(("steps", "lr", "warmup", "log_every"), defaults):
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.out is None:
        args.out = Path("runs/stage-b" if args.stage == "B" else "runs/stage-a")
    if args.stage != "B":
        given = [n for n in ("encoder", "eval_data", "cache", "init_model", "cache_root", "data_feed")
                 if getattr(args, n) is not None]
        if given:
            raise UsageError(f"--{given[0].replace('_', '-')} is a Stage B option")
    if args.stage == "0":
        given = [n for n in ("shares", "curriculum") if getattr(args, n) is not None]
        if given:
            raise UsageError(f"--{given[0]} is a Stage A / Stage B option (Stage 0 uses a fixed "
                             "batch with the final curriculum mix)")
    elif args.encoder is not None and not args.encoder.is_file():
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
    for name in ("batch", "accum", "steps", "log_every", "threads", "eval_every", "ckpt_every",
                 "keep", "monitor_per_level", "cache_workers"):
        if getattr(args, name) < 1:
            raise UsageError(f"--{name.replace('_', '-')} must be positive")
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
        raise UsageError(f"--{given[0].replace('_', '-')} needs --optimizer muon")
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
    if args.attention == "flex" and args.compile and args.device.type != "cuda":
        raise UsageError("--attention flex --compile needs a GPU (the compiled flex_attention "
                         "backward fails on the CPU in this torch)")
    if args.attention == "flex" and args.precision == "fp32" and args.device.type == "cuda":
        raise UsageError("--attention flex needs --precision bf16 on the GPU (the compiled "
                         "flex_attention backward fails to build in float32 with this triton)")
    names = [x.strip() for item in (args.data or []) for x in item.split(",") if x.strip()]
    if len(names) > 1 and args.stage != "B":
        raise UsageError("several --data datasets are a Stage B option")
    if len(names) > 1 and (args.cache is not None or args.shards is not None):
        raise UsageError("--cache and --shards take a single --data dataset (with several, use "
                         "--cache-root; caches go to runs/cache/<dataset name>)")
    try:
        args.datasets = [resolve_data_dir(Path(n)) for n in names] or [resolve_data_dir(None)]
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


def level_counts(batch: int, shares: Sequence[float]) -> list[int]:
    """Windows per level: largest remainder of shares * batch; every positive share gets >= 1
    when the batch is at least the number of such levels (taken from the largest count)."""
    p = np.asarray(shares, dtype=np.float64)
    p = p / p.sum()
    exact = p * batch
    counts = np.floor(exact).astype(int)
    for k in np.argsort(-(exact - counts), kind="stable")[: batch - counts.sum()]:
        counts[k] += 1
    positive = np.flatnonzero(p > 0)
    if batch >= len(positive):
        for k in positive:
            if counts[k] == 0:
                counts[np.argmax(counts)] -= 1
                counts[k] = 1
    return counts.tolist()


def fixed_batch_indices(levels: np.ndarray, batch: int, shares: Sequence[float], seed: int) -> np.ndarray:
    """Stratified draw: ``level_counts`` windows of each level, without replacement, sorted."""
    rng = np.random.default_rng([seed, 0x5747])
    out = []
    for k, n in enumerate(level_counts(batch, shares)):
        pool = np.flatnonzero(levels == k)
        if n > len(pool):
            raise UsageError(f"level L{k} needs {n} windows, the split has {len(pool)}")
        if n:
            out.append(rng.choice(pool, size=n, replace=False))
    return np.sort(np.concatenate(out))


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


def verdict(series: list[float], floor: float, tol: float) -> str:
    """Reached, or not reached and whether it is still falling over the last fifth of the run."""
    gap = series[-1] - floor
    if gap <= tol:
        return "reached"
    back = series[-max(2, len(series) // 5)]
    falling = back - series[-1] > 0.1 * max(back - floor, 1e-12)
    return "NOT reached, still falling" if falling else "NOT reached, stalled"


def run_stage0(args: argparse.Namespace) -> int:
    torch.set_num_threads(args.threads)
    shares = STAGE_B_CURRICULUM[-1][2]
    t0 = time.perf_counter()
    try:
        windows = load_split(args.data, "train", args.shards)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    ix = fixed_batch_indices(windows.level.astype(np.int64), args.batch, shares, args.seed)
    levels = np.bincount(windows.level[ix].astype(np.int64), minlength=LEVELS).tolist()
    batch_cpu = windows.batch(ix)
    sources = windows.source[ix].tolist()
    del windows
    print(f"train split loaded and batch drawn in {time.perf_counter() - t0:.1f} s; "
          f"{args.batch} windows, per level " + ", ".join(f"L{k} {n}" for k, n in enumerate(levels)))
    print(f"windows (index in train): {sources}")

    torch.manual_seed(args.seed)
    model = ViTEncoder(ViTConfig(dropout=0.0, masked_patch_head=False)).to(args.device)
    model.train()
    set_speed(model, args)
    optimizer = build_optimizer(model, args)
    batch = batch_to(batch_cpu, args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{describe_device(args.device)}; precision {args.precision}; {n_params:,} parameters")
    print(f"steps {args.steps}, batch {args.batch} = {args.accum} x {args.batch // args.accum}, "
          f"peak lr {args.lr:g}, {describe_schedule(args)}")
    if args.optimizer != "adamw":
        print(f"optimizer: {describe_optimizer(args)}")
    if args.attention != "mha" or args.compile:
        print(describe_speed(args))

    log_file = open(args.log, "w") if args.log else None
    history: dict[str, list[float]] = {k: [] for k in LOGGED}
    t_run = time.perf_counter()
    t_interval, steps_in_interval = time.perf_counter(), 0
    try:
        for step in range(args.steps):
            lr = step_lr(args, step)
            res = train_step(model, optimizer, batch, lr=lr, accum=args.accum, precision=args.precision)
            steps_in_interval += 1
            for k in LOGGED:
                history[k].append(res[k])
            if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.steps:
                now = time.perf_counter()
                sps = (now - t_interval) / steps_in_interval
                t_interval, steps_in_interval = now, 0
                rec = {"step": step + 1, **{k: res[k] for k in LOGGED}, "lr": res["lr"],
                       "grad_norm": res["grad_norm"], "skipped": res["skipped"], "sec_per_step": sps}
                muon_lr = ""
                if "lr_muon" in res:
                    rec["lr_muon"] = res["lr_muon"]
                    muon_lr = f"  lr_muon {res['lr_muon']:.2e}"
                print(f"step {step + 1:5d}  " + "  ".join(f"{k} {res[k]:.4f}" for k in LOGGED)
                      + f"  lr {res['lr']:.2e}{muon_lr}  gnorm {res['grad_norm']:.3f}  {sps:.2f} s/step"
                      + ("  SKIPPED (non-finite grad)" if res["skipped"] else ""), flush=True)
                if log_file:
                    log_file.write(json.dumps(rec) + "\n")
                    log_file.flush()
        train_s = time.perf_counter() - t_run
        final = evaluate_stage_b(model, batch, accum=args.accum, precision=args.precision)
        if log_file:
            log_file.write(json.dumps({"final": final, "train_seconds": train_s,
                                       "sec_per_step": train_s / args.steps}) + "\n")
    finally:
        if log_file:
            log_file.close()

    floors = {"type": 0.0, "start": 0.0, "len": 0.0,
              "group": final["group_floor"], "supcon": final["supcon_floor"]}
    floors["total"] = sum(floors[k] for k in ("type", "group", "start", "len")) + 0.5 * floors["supcon"]
    print(f"\ntrained {args.steps} steps in {train_s:.0f} s ({train_s / args.steps:.2f} s/step)")
    print("term     first      last       after      floor      gap        verdict")
    ok = True
    for k in LOGGED:
        series = history[k] + [final[k]]
        v = verdict(series, floors[k], args.tol)
        ok &= v == "reached"
        print(f"{k:7s}  {history[k][0]:9.4f}  {history[k][-1]:9.4f}  {final[k]:9.4f}  "
              f"{floors[k]:9.4f}  {final[k] - floors[k]:9.4f}  {v}")
    print("  first/last: training loss at steps 1 and %d; after: re-evaluated after the last update"
          % args.steps)
    print(f"L_group parts after training: pull {final['group_pull']:.5f}, push {final['group_push']:.5f}, "
          f"reg {final['group_reg']:.5f} (reg floor between {final['group_floor_lower']:.5f} "
          f"and {final['group_floor']:.5f})")
    print(f"L_SupCon floor: between {final['supcon_floor_lower']:.5f} (lower bound, negatives at -1) "
          f"and {final['supcon_floor']:.5f} (attained by a class simplex)")
    print("all terms reached their floor" if ok else "NOT every term reached its floor")
    return 0 if ok else 1


# --------------------------------------------------------------------------- Stage A

EXIT_NONFINITE = 1
EXIT_STOPPED = 3
CKPT_FORMAT = "ad-vit-stage-a/1"
ENCODER_FORMAT = "ad-vit-encoder/1"
# Arguments that fix the trajectory (batches, masks, schedule) or the monitor set: a resumed
# run must use the checkpoint's values.
RESUME_FIXED = ("seed", "batch", "steps", "lr", "warmup", "shards", "monitor_split",
                "monitor_per_level", "sampling", "schedule", "decay_steps", "shares", "curriculum")
# Values of RESUME_FIXED keys in checkpoints written before the key existed.
RESUME_DEFAULTS = {"sampling": "replace", "schedule": "cosine", "decay_steps": None,
                   "shares": None, "curriculum": None}


def level_shares(args: argparse.Namespace, step: int) -> tuple[float, ...]:
    """Level shares of 0-based ``step`` (Stage A and Stage B): ``--shares`` if given, else
    ``--curriculum`` (absolute steps), else the stage default (Stage A: ``STAGE_A_SHARES`` every
    step; Stage B: the built-in curriculum scaled to ``--steps``)."""
    if getattr(args, "shares", None) is not None:
        return tuple(float(x) for x in args.shares.split(","))
    curriculum = getattr(args, "curriculum", None)
    if curriculum is not None:
        return table_shares(parse_curriculum(curriculum), step)
    if getattr(args, "stage", "B") == "A":
        return STAGE_A_SHARES
    return curriculum_shares(step, args.steps)


def make_sampler(levels: Any, args: argparse.Namespace, shares_of: Any, warn: Any = None) -> LevelSampler:
    """The run's sampler: ``--sampling replace`` or ``shuffle`` (``shares_of``: step -> shares)."""
    if args.sampling == "shuffle":
        return ShuffleLevelSampler(levels, args.seed, args.batch, shares_of, warn=warn)
    return LevelSampler(levels, args.seed)


class Stopper:
    """SIGINT / SIGTERM set ``requested``; the loop finishes its step, checkpoints and exits.
    A second signal gets the default behaviour (immediate exit)."""

    def __init__(self) -> None:
        self.requested: str | None = None
        self.previous: dict[int, Any] = {}

    def __enter__(self) -> "Stopper":
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.previous[sig] = signal.signal(sig, self.handle)
        return self

    def handle(self, signum: int, frame: Any) -> None:
        self.requested = signal.Signals(signum).name
        print(f"\n{self.requested} received: finishing this step, then writing a checkpoint "
              "(send it again to exit at once, without a checkpoint)", flush=True)
        signal.signal(signum, signal.SIG_DFL)

    def __exit__(self, *exc: Any) -> None:
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)


def _jsonable(args: argparse.Namespace) -> dict[str, Any]:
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


def check_resume_optimizer(ckpt: dict[str, Any], path: Path, args: argparse.Namespace) -> None:
    kind = ckpt.get("optimizer_kind", "adamw")
    if kind != args.optimizer:
        raise UsageError(f"{path} was trained with --optimizer {kind}, this run asks for "
                         f"--optimizer {args.optimizer}; pass --optimizer {kind} to resume it")
    if kind == "muon":
        saved, now = ckpt["muon"], muon_settings(args)
        differ = [f"--{k.replace('_', '-')} {saved[k]} (given {now[k]})" for k in MUON_ARGS
                  if saved[k] != now[k]]
        if differ:
            raise UsageError(f"{path} was trained with different Muon settings; pass the "
                             "checkpoint's values: " + ", ".join(differ))


def _clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def _resume_source(args: argparse.Namespace) -> Path | None:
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


def _eval_line(res: dict[str, Any]) -> str:
    def pct(x: float | None) -> str:
        return "-" if x is None else f"{100 * x:.1f}"
    levels = "  ".join(f"{k} {v['loss']:.3f}/{pct(v['acc'])}" for k, v in res["by_level"].items())
    types = " ".join(f"{k} {pct(v)}" for k, v in res["acc_by_type"].items() if v is not None)
    return (f"loss {res['loss']:.4f} acc {pct(res['acc'])}%  per level loss/acc% {levels}  "
            f"bit acc% by type: {types}")


def run_stage_a(args: argparse.Namespace, model_overrides: dict[str, Any] | None = None) -> int:
    """Stage A pretraining; see the module docstring. ``model_overrides`` (tests only) changes
    ViTConfig fields of a fresh run; a resumed run takes its config from the checkpoint."""
    torch.set_num_threads(args.threads)
    device = args.device
    resume_path = _resume_source(args)
    ckpt = None
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ckpt.get("format") != CKPT_FORMAT:
            raise UsageError(f"{resume_path}: not a Stage A checkpoint")
        saved = dict(RESUME_DEFAULTS, **ckpt["args"])  # checkpoints from before these options
        differ = [f"--{k.replace('_', '-')} {saved[k]} (given {getattr(args, k)})"
                  for k in RESUME_FIXED if saved[k] != getattr(args, k)]
        if differ:
            raise UsageError(f"{resume_path} was trained with different settings; pass the "
                             "checkpoint's values: " + ", ".join(differ))
        check_resume_optimizer(ckpt, resume_path, args)
        if ckpt["args"]["data"] != str(args.data):
            print(f"note: checkpoint was trained on {ckpt['args']['data']}, now reading {args.data}")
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
    sampler = make_sampler(train.level, args, lambda s: level_shares(args, s))
    counts = train.level_counts()
    del train
    if not sets:
        raise UsageError(f"split {args.monitor_split!r} has no windows to monitor with")
    cols = (model_overrides or {}).get("cols", 4) if ckpt is None else ckpt["config"]["cols"]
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
    set_speed(model, args)
    optimizer = build_optimizer(model, args)
    step, best, best_step, elapsed_before = 0, math.inf, None, 0.0
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        step, elapsed_before = int(ckpt["step"]), float(ckpt["elapsed"])
        best, best_step = float(ckpt["best_monitor_loss"]), ckpt["best_step"]
        torch.set_rng_state(ckpt["torch_rng"])
        del ckpt
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{describe_device(device)}; precision {args.precision}; {n_params:,} parameters")
    print(f"steps {args.steps}, batch {args.batch} = {args.accum} x {micro}, peak lr {args.lr:g}, "
          f"{describe_schedule(args)}; out {args.out}")
    if args.optimizer != "adamw":
        print(f"optimizer: {describe_optimizer(args)}")
    if args.attention != "mha" or args.compile:
        print(describe_speed(args))
    if step:
        print(f"resumed from {resume_path} at step {step}; best monitor loss so far "
              f"{best:.4f} (step {best_step})", flush=True)

    log_path = args.log or args.out / "log.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "a")
    t_start = time.perf_counter()

    def elapsed() -> float:
        return elapsed_before + time.perf_counter() - t_start

    def record(rec: dict[str, Any]) -> None:
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()

    def checkpoint(path: Path) -> None:
        save_atomic({
            "format": CKPT_FORMAT, "step": step, "config": config, "args": _jsonable(args),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "sampler": {"seed": args.seed, "next_step": step, "mode": args.sampling},
            "best_monitor_loss": best, "best_step": best_step, "elapsed": elapsed(),
            **optimizer_record(args),
        }, path)

    def save_step() -> None:
        path = checkpoint_path(args.out, step)
        checkpoint(path)
        removed = prune_checkpoints(args.out, args.keep)
        record({"event": "checkpoint", "step": step, "path": str(path),
                "removed": [p.name for p in removed]})
        print(f"checkpoint {path}", flush=True)

    def evaluate() -> None:
        nonlocal best, best_step
        t = time.perf_counter()
        res = evaluate_stage_a(model, monitor, device=device, batch_size=eval_batch,
                               precision=args.precision,
                               pad=args.attention == "flex")
        res.update(event="eval", step=step, seconds=time.perf_counter() - t, elapsed=elapsed())
        record(res)
        print(f"eval [{monitor.split}] step {step}: {_eval_line(res)}  ({res['seconds']:.0f} s)",
              flush=True)
        if step > 0 and res["loss"] < best:
            best, best_step = res["loss"], step
            checkpoint(args.out / "best.pt")
            print(f"new best monitor loss {best:.4f}: {args.out / 'best.pt'}", flush=True)

    record({"event": "resume" if step else "start", "step": step, "args": _jsonable(args),
            "config": config, "monitor_split": monitor.split, "monitor_windows": monitor.windows(),
            "train_windows": len(train_bytes), "train_by_level": counts})
    stop_at = args.stop_at or args.steps
    status = 0
    try:
        with Stopper() as stopper:
            if step == 0 and args.eval_at_start:
                evaluate()
            # Interval sums stay on the device; they are read (one host sync) only at log steps.
            zero = torch.zeros((), device=device)
            sums = {"loss": zero.clone(), "acc": zero.clone(), "grad_norm": zero.clone()}
            gmax = zero.clone()
            first_bad = torch.full((), -1, dtype=torch.long, device=device)
            # Throughput counts training time only: evaluation and checkpoint time is subtracted.
            n_interval, t_interval, paused = 0, time.perf_counter(), 0.0
            while step < stop_at:
                ix = sampler.indices(step, args.batch, level_shares(args, step))
                raw = torch.from_numpy(train_bytes[ix]).to(device, non_blocking=True)
                mask = stage_a_mask(args.batch, rows, cols, args.seed, step).to(device, non_blocking=True)
                lr = step_lr(args, step)
                res = stage_a_train_step(model, optimizer, raw, mask, lr=lr, accum=args.accum,
                                         precision=args.precision)
                step += 1
                for k in sums:
                    sums[k] += res[k]
                gmax = torch.maximum(gmax, res["grad_norm"])
                bad = ~(torch.isfinite(res["loss"]) & torch.isfinite(res["grad_norm"]))
                first_bad = torch.where(bad & (first_bad < 0), step, first_bad)
                n_interval += 1

                due_log = step % args.log_every == 0 or step == stop_at or stopper.requested
                due_eval = step % args.eval_every == 0 or step == args.steps
                due_ckpt = step % args.ckpt_every == 0 or step == stop_at or stopper.requested
                if (due_log or due_eval or due_ckpt) and int(first_bad) >= 0:
                    kept = list_checkpoints(args.out)
                    msg = (f"loss or gradient norm not finite at step {int(first_bad)} (detected "
                           f"at step {step}); stopping without a checkpoint. Last good checkpoint: "
                           f"{kept[-1][1] if kept else 'none'}. Lower the peak rate, or check that "
                           "softmax and the losses run in float32.")
                    record({"event": "error", "step": step, "first_bad_step": int(first_bad),
                            "message": msg})
                    log(f"error: {msg}")
                    return EXIT_NONFINITE
                if due_log:
                    vals = {k: float(v) / n_interval for k, v in sums.items()}   # host sync
                    pps = n_interval * args.batch * rows * cols / (time.perf_counter() - t_interval - paused)
                    lr_adam = lr["adamw"] if isinstance(lr, dict) else lr
                    rec = {"event": "train", "step": step, "loss": vals["loss"], "acc": vals["acc"],
                           "lr": lr_adam, "grad_norm": vals["grad_norm"], "grad_norm_max": float(gmax),
                           "steps_averaged": n_interval, "patches_per_sec": pps, "elapsed": elapsed()}
                    muon_lr = ""
                    if isinstance(lr, dict):
                        rec["lr_muon"] = lr["muon"]
                        muon_lr = f"  lr_muon {lr['muon']:.2e}"
                    record(rec)
                    print(f"step {step:6d}/{args.steps}  loss {rec['loss']:.4f}  acc {100 * rec['acc']:.1f}%  "
                          f"lr {lr_adam:.2e}{muon_lr}  gnorm {rec['grad_norm']:.3f} (max {rec['grad_norm_max']:.3f})  "
                          f"{pps:,.0f} patches/s  {_clock(rec['elapsed'])}", flush=True)
                    for k in sums:
                        sums[k].zero_()
                    gmax.zero_()
                    n_interval, t_interval, paused = 0, time.perf_counter(), 0.0
                t_pause = time.perf_counter()
                if due_eval:
                    evaluate()
                if due_ckpt:
                    save_step()
                paused += time.perf_counter() - t_pause
                if stopper.requested:
                    record({"event": "stop", "step": step, "reason": stopper.requested})
                    print(f"stopped by {stopper.requested} at step {step}; resume with --resume auto "
                          f"--out {args.out}", flush=True)
                    status = EXIT_STOPPED
                    break
    finally:
        log_file.close()
    if status:
        return status
    if step < args.steps:
        print(f"stopped at step {step} as asked (--stop-at); resume with --resume auto --out {args.out}")
        return 0
    enc_cfg = dict(config, masked_patch_head=False)
    enc_path = args.out / "encoder.pt"
    save_atomic({"format": ENCODER_FORMAT, "stage": "A", "step": step, "config": enc_cfg,
                 "state": encoder_state(model), "best_monitor_loss": best, "best_step": best_step},
                enc_path)
    print(f"done: {step} steps in {_clock(elapsed())}; final checkpoint "
          f"{checkpoint_path(args.out, step)}, encoder weights {enc_path}, best monitor loss "
          f"{best:.4f} at step {best_step} ({args.out / 'best.pt'})", flush=True)
    return 0


# --------------------------------------------------------------------------- Stage B

CKPT_FORMAT_B = "ad-vit-stage-b/1"
MODEL_FORMAT = "ad-vit-model/1"
RESUME_FIXED_B = RESUME_FIXED + ("encoder", "eval_data", "eval_splits", "eval_thresholds",
                                 "init_model")


def stage_b_shares(args: argparse.Namespace, step: int) -> tuple[float, ...]:
    """Level shares of 0-based ``step``: ``--shares`` if given, else ``--curriculum``, else the
    built-in curriculum scaled to ``--steps`` (``level_shares``)."""
    return level_shares(args, step)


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


def _eval_line_b(res: dict[str, Any]) -> str:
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
    """The train split of one dataset as a CompactSplit: ``--cache`` if given (one dataset), else
    a matching cache under ``--cache-root``/<name> (read-only), else built or reused under
    runs/cache/<name>."""
    progress = lambda m: print(m, flush=True)  # noqa: E731
    if args.cache is not None:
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
    return open_compact_split(path, "train", Path("runs/cache") / name, args.shards,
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
    """Stage B fine-tuning; see the module docstring. ``model_overrides`` (tests only) changes
    ViTConfig fields of a fresh run; a resumed run takes its config from the checkpoint."""
    torch.set_num_threads(args.threads)
    device = args.device
    resume_path = _resume_source(args)
    ckpt = None
    now = _jsonable(args)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ckpt.get("format") != CKPT_FORMAT_B:
            raise UsageError(f"{resume_path}: not a Stage B checkpoint")
        # A checkpoint written before --eval-thresholds existed used the default thresholds.
        saved = {**RESUME_DEFAULTS, "eval_thresholds": list(EXACT_THRESHOLDS), "init_model": None,
                 **ckpt["args"]}
        differ = [f"--{k.replace('_', '-')} {saved[k]} (given {now[k]})"
                  for k in RESUME_FIXED_B if saved[k] != now[k]]
        if differ:
            raise UsageError(f"{resume_path} was trained with different settings; pass the "
                             "checkpoint's values: " + ", ".join(differ))
        check_resume_optimizer(ckpt, resume_path, args)
        if ckpt["args"]["data"] != str(args.data):
            print(f"note: checkpoint was trained on {ckpt['args']['data']}, now reading {args.data}")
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
        log(f"warning: {m}")
        warnings_seen.append(m)

    sampler = make_sampler(train.level, args, lambda s: stage_b_shares(args, s), warn=sampler_warn)

    def describe_part(d: dict[str, Any]) -> str:
        return (f"{d['path']}: {d['windows']:,} windows, per level "
                + ", ".join(f"L{k} {n:,}" for k, n in enumerate(d["by_level"])) + f" (cache {d['cache']})")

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
        print(f"  joined at step {d['joined_at_step']}: {describe_part(d)}")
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
    set_speed(model, args)
    optimizer = build_optimizer(model, args)
    step, best, best_step, elapsed_before = 0, -math.inf, None, 0.0
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        step, elapsed_before = int(ckpt["step"]), float(ckpt["elapsed"])
        best, best_step = float(ckpt["best_exact_format"]), ckpt["best_step"]
        torch.set_rng_state(ckpt["torch_rng"])
        del ckpt
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{describe_device(device)}; precision {args.precision}; {n_params:,} parameters")
    print(f"model: {init}")
    print(f"steps {args.steps}, batch {args.batch} = {args.accum} x {micro}, peak lr {args.lr:g}, "
          f"{describe_schedule(args)}; {describe_curriculum(args)}; out {args.out}")
    if args.lr_range_test is not None:
        print(f"lr range test: every rate rises exponentially from {args.lr_range_test:g} x its peak "
              f"to its peak over {args.steps} steps (warmup and cosine not used)")
    if args.optimizer != "adamw":
        print(f"optimizer: {describe_optimizer(args)}")
    if args.attention != "mha" or args.compile:
        print(describe_speed(args))
    if step:
        print(f"resumed from {resume_path} at step {step}; best exact-format rate so far "
              f"{best:.4f} (step {best_step})", flush=True)

    log_path = args.log or args.out / "log.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "a")
    t_start = time.perf_counter()

    def elapsed() -> float:
        return elapsed_before + time.perf_counter() - t_start

    def record(rec: dict[str, Any]) -> None:
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()

    def checkpoint(path: Path) -> None:
        save_atomic({
            "format": CKPT_FORMAT_B, "step": step, "config": config, "args": _jsonable(args),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "sampler": {"seed": args.seed, "next_step": step, "mode": args.sampling},
            "datasets": [{"path": d["path"], "joined_at_step": d["joined_at_step"]} for d in in_use],
            "best_exact_format": best, "best_step": best_step, "best_set": best_set,
            "elapsed": elapsed(), "init": init, **optimizer_record(args),
        }, path)

    def save_step() -> None:
        path = checkpoint_path(args.out, step)
        checkpoint(path)
        removed = prune_checkpoints(args.out, args.keep)
        record({"event": "checkpoint", "step": step, "path": str(path),
                "removed": [p.name for p in removed]})
        print(f"checkpoint {path}", flush=True)

    def evaluate() -> None:
        nonlocal best, best_step
        for mon in monitors:
            t = time.perf_counter()
            res = evaluate_stage_b_monitor(model, mon, device=device, batch_size=eval_batch,
                                           precision=args.precision, pad=args.attention == "flex",
                                           thresholds=args.eval_thresholds,
                                           workers=args.eval_workers)
            res.update(event="eval", step=step, seconds=time.perf_counter() - t, elapsed=elapsed())
            record(res)
            print(f"eval [{mon.name}] step {step}: {_eval_line_b(res)}  ({res['seconds']:.0f} s)",
                  flush=True)
            rate = res["summary"]["all"]["exact_format"]
            if mon.name == best_set and step > 0 and rate is not None and rate > best:
                best, best_step = rate, step
                checkpoint(args.out / "best.pt")
                print(f"new best exact-format rate on {best_set!r} {best:.4f}: "
                      f"{args.out / 'best.pt'}", flush=True)

    def load_batch(s: int) -> dict[str, torch.Tensor]:
        """The training batch of 0-based step s: depends only on (seed, s)."""
        ix = sampler.indices(s, args.batch, stage_b_shares(args, s))
        batch = train.batch(ix)
        if device.type == "cuda":
            batch = {k: v.pin_memory() for k, v in batch.items()}
        return batch

    record({"event": "resume" if step else "start", "step": step, "args": _jsonable(args),
            "config": config, "init": init, "best_set": best_set,
            "monitors": {m.name: {"windows": m.windows(), "sources": m.sources()} for m in monitors},
            "train_windows": len(train), "train_by_level": counts, "cache": str(train.path),
            "datasets": in_use, "data_feed": None if args.data_feed is None else str(args.data_feed)})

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
                log(f"note: data feed: {p}/dataset.json not readable yet ({exc}); retrying at the next checkpoint")
                continue
            t = time.perf_counter()
            offset = len(train)
            try:
                lv = add_dataset(p, step)
            except (ValueError, OSError) as exc:
                log(f"warning: data feed: not joining {p}: {exc}")
                record({"event": "warning", "step": step, "message": f"not joining {p}: {exc}"})
                refused.add(str(p.resolve()))   # reported once per process
                continue
            sampler.join(step, lv, offset)
            used.add(str(p.resolve()))
            joined = True
            d = in_use[-1]
            record({"event": "join", "step": step, **d, "train_windows": len(train),
                    "train_by_level": train.level_counts(), "seconds": time.perf_counter() - t})
            print(f"join at step {step}: {describe_part(d)}; train now {len(train):,} windows, per "
                  "level " + ", ".join(f"L{k} {n:,}" for k, n in enumerate(train.level_counts()))
                  + f" ({time.perf_counter() - t:.1f} s)", flush=True)
        return joined

    refused: set[str] = set()
    stop_at = args.stop_at or args.steps
    status = 0
    loader = concurrent.futures.ThreadPoolExecutor(1)
    try:
        with Stopper() as stopper:
            if step == 0 and args.eval_at_start:
                evaluate()
            zero = torch.zeros((), device=device)
            sums = {k: zero.clone() for k in (*TERMS, "grad_norm")}
            gmax = zero.clone()
            first_bad = torch.full((), -1, dtype=torch.long, device=device)
            levels_seen = np.zeros(LEVELS, dtype=np.int64)
            n_interval, t_interval, paused = 0, time.perf_counter(), 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            pending = loader.submit(load_batch, step) if step < stop_at else None
            while step < stop_at:
                cpu = pending.result()
                pending = loader.submit(load_batch, step + 1) if step + 1 < stop_at else None
                levels_seen += np.bincount(cpu["level"].numpy(), minlength=LEVELS)
                batch = batch_to(cpu, device)
                lr = step_lr(args, step)
                shares = stage_b_shares(args, step)
                res = stage_b_train_step(model, optimizer, batch, lr=lr, accum=args.accum,
                                         precision=args.precision)
                step += 1
                for k in sums:
                    sums[k] += res[k]
                gmax = torch.maximum(gmax, res["grad_norm"])
                bad = ~(torch.isfinite(res["total"]) & torch.isfinite(res["grad_norm"]))
                first_bad = torch.where(bad & (first_bad < 0), step, first_bad)
                n_interval += 1

                due_log = step % args.log_every == 0 or step == stop_at or stopper.requested
                due_eval = step % args.eval_every == 0 or step == args.steps
                due_ckpt = step % args.ckpt_every == 0 or step == stop_at or stopper.requested
                if (due_log or due_eval or due_ckpt) and int(first_bad) >= 0:
                    kept = list_checkpoints(args.out)
                    msg = (f"loss or gradient norm not finite at step {int(first_bad)} (detected "
                           f"at step {step}); stopping without a checkpoint. Last good checkpoint: "
                           f"{kept[-1][1] if kept else 'none'}. Lower the peak rate, or check that "
                           "softmax and the losses run in float32.")
                    record({"event": "error", "step": step, "first_bad_step": int(first_bad),
                            "message": msg})
                    log(f"error: {msg}")
                    return EXIT_NONFINITE
                if due_log:
                    vals = {k: float(v) / n_interval for k, v in sums.items()}   # host sync
                    pps = n_interval * args.batch * rows * config["cols"] / (
                        time.perf_counter() - t_interval - paused)
                    lr_adam = lr["adamw"] if isinstance(lr, dict) else lr
                    rec = {"event": "train", "step": step, **{k: vals[k] for k in TERMS},
                           "lr": lr_adam, "grad_norm": vals["grad_norm"],
                           "grad_norm_max": float(gmax), "steps_averaged": n_interval,
                           "shares": list(shares), "windows_by_level": levels_seen.tolist(),
                           "patches_per_sec": pps, "elapsed": elapsed(), **_rss_gib()}
                    if device.type == "cuda":
                        rec["gpu_peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                    muon_lr = ""
                    if isinstance(lr, dict):
                        rec["lr_muon"] = lr["muon"]
                        muon_lr = f"  lr_muon {lr['muon']:.2e}"
                    record(rec)
                    print(f"step {step:6d}/{args.steps}  " + "  ".join(f"{k} {rec[k]:.4f}" for k in TERMS)
                          + f"  lr {lr_adam:.2e}{muon_lr}  gnorm {rec['grad_norm']:.3f} "
                          f"(max {rec['grad_norm_max']:.3f})  {pps:,.0f} patches/s  "
                          f"{_clock(rec['elapsed'])}", flush=True)
                    for k in sums:
                        sums[k].zero_()
                    gmax.zero_()
                    levels_seen[:] = 0
                    n_interval, t_interval, paused = 0, time.perf_counter(), 0.0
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
                    record({"event": "warning", "step": step, "message": warnings_seen.pop(0)})
                if due_ckpt:
                    save_step()
                paused += time.perf_counter() - t_pause
                if stopper.requested:
                    record({"event": "stop", "step": step, "reason": stopper.requested})
                    print(f"stopped by {stopper.requested} at step {step}; resume with --resume auto "
                          f"--out {args.out}", flush=True)
                    status = EXIT_STOPPED
                    break
    finally:
        loader.shutdown(wait=True, cancel_futures=True)
        log_file.close()
    if status:
        return status
    if step < args.steps:
        print(f"stopped at step {step} as asked (--stop-at); resume with --resume auto --out {args.out}")
        return 0
    model_path = args.out / "model.pt"
    save_atomic({"format": MODEL_FORMAT, "stage": "B", "step": step, "config": config,
                 "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                 "init": init, "best_exact_format": best, "best_step": best_step,
                 "best_set": best_set}, model_path)
    print(f"done: {step} steps in {_clock(elapsed())}; final checkpoint "
          f"{checkpoint_path(args.out, step)}, weights for inference {model_path}, best "
          f"exact-format rate on {best_set!r} {best:.4f} at step {best_step} "
          f"({args.out / 'best.pt'})", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        if args.stage == "A":
            return run_stage_a(args)
        if args.stage == "B":
            return run_stage_b(args)
        return run_stage0(args)
    except UsageError as exc:
        log(f"error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
