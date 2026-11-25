"""What changes with the step: learning rates (warmup + cosine / wsd, or a range test) and level
shares, and the batch sampler that draws windows with those shares."""
from __future__ import annotations

import argparse
from typing import Any

from vit.data import (
    STAGE_A_SHARES, LevelSampler, ShuffleLevelSampler, curriculum_shares, parse_curriculum, table_shares,
)
from vit.train import lr_at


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


def make_sampler(levels: Any, args: argparse.Namespace, warn: Any = None) -> LevelSampler:
    """The run's sampler: ``--sampling replace`` or ``shuffle``, drawing with ``level_shares``."""
    if args.sampling == "shuffle":
        return ShuffleLevelSampler(levels, args.seed, args.batch, lambda s: level_shares(args, s), warn=warn)
    return LevelSampler(levels, args.seed)
