"""Training building blocks: AdamW, learning-rate schedule, one Stage B training step, loss floors.

Settings follow training.md ("Optimizer settings"): AdamW with beta 0.9 / 0.98, eps 1e-6,
weight decay 0.01 on matrices only (``model.param_groups``), linear warmup then cosine decay to
10% of the peak rate (or, as an option, warmup-stable-decay: ``lr_at(schedule="wsd")``), global-norm gradient clipping at 1.0, bf16 autocast (the losses run in
float32 inside, and LayerNorm runs in float32 under autocast).

Muon is an alternative the docs do not specify (``make_optimizer(kind="muon")``): Muon
(``harness.vit.muon``) on the encoder blocks' attention and MLP matrices, AdamW as above on
everything else. Both groups follow the same schedule shape from their own peak rates, and the
gradient clipping stays one global norm over all parameters.

Gradient accumulation splits one batch of N windows into ``accum`` micro-batches of N / accum
windows and averages their gradients (each micro-batch loss is scaled by 1 / accum). The
encoder treats windows independently, so this equals the full-batch gradient exactly for the
terms that are a mean over a fixed number of items per window (``L_type`` over bits, ``L_start``
over rows). ``L_len`` (mean over start rows), ``L_group`` (mean over instructions) and
``L_SupCon`` (mean over anchors) are means over a per-window count that varies, so averaging
micro-batch means weights each micro-batch equally rather than each item; they agree exactly
only when every micro-batch holds the same number of items.

The Stage 0 diagnostics (``group_parts``, ``supcon_floor``, ``group_reg_floor``) measure how far
each term is from the minimum it can reach on a fixed batch.

Stage A (masked patch modeling) pieces are at the end: the per-step mask, one optimizer step,
the fixed monitor set and its evaluation, and checkpoint files. The Stage A loss is a mean over
masked patches, and the number of masked patches varies a little per window (307 to 314 at the
default size), so ``stage_a_accumulate`` weights each micro-batch by its share of the batch's
masked patches; the result equals the full-batch mean up to float rounding.

Stage B pieces follow: one optimizer step without host syncs of its own, the fixed per-level
monitor sets of a test split, and their evaluation (each loss term, and the metrics of
``harness.vit.metrics`` with true starts and lengths).
"""
from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from harness.corpus.labels import FIELD_TYPE_NAMES

from .data import LEVELS, WindowSet, stage_a_inputs
from .losses import (
    DELTA_D, DELTA_V, GROUP_REG, MASK_RATIO, TAU, group_loss, span_mask, stage_a_loss,
    stage_b_losses, supcon_instr_row,
)
from .model import STAGE_A_HEADS, STAGE_B_HEADS, ViTConfig, ViTEncoder, param_groups
from .muon import Muon

__all__ = [
    "BETAS", "CLIP_NORM", "EPS", "FINAL_LR_RATIO", "MUON_LR", "MUON_LR_ADJUST", "MUON_MOMENTUM",
    "MUON_QKV", "MUON_WEIGHT_DECAY", "OPTIMIZERS", "PRECISIONS", "SCHEDULES", "STAGE_A_LR", "STAGE_A_STEPS",
    "STAGE_A_WARMUP", "TERMS", "WEIGHT_DECAY", "MonitorSet", "MuonAdamW", "accumulate_gradients",
    "autocast", "batch_to", "build_monitor", "checkpoint_path", "encoder_state",
    "evaluate_stage_a", "evaluate_stage_b", "group_parts", "group_reg_floor", "list_checkpoints",
    "load_encoder_weights", "lr_at", "make_optimizer", "micro_batches", "model_from_config",
    "muon_params", "prune_checkpoints",
    "save_atomic", "set_lr", "stage_a_accumulate", "stage_a_mask", "stage_a_train_step",
    "stage_b_forward", "supcon_floor", "train_step",
    "EXACT_THRESHOLDS", "STAGE_B_LR", "STAGE_B_WARMUP", "StageBMonitor",
    "evaluate_stage_b_monitor", "stage_b_outputs", "stage_b_train_step",
]

BETAS = (0.9, 0.98)
EPS = 1e-6
WEIGHT_DECAY = 0.01
CLIP_NORM = 1.0
FINAL_LR_RATIO = 0.1
PRECISIONS = ("bf16", "fp32")
TERMS = ("type", "group", "start", "len", "supcon", "total")
STAGE_A_LR = 5e-4
STAGE_A_WARMUP = 1_000
STAGE_A_STEPS = 20_000
OPTIMIZERS = ("adamw", "muon")
# Muon defaults are torch.optim.Muon's (PyTorch 2.9.1). The rate is a placeholder: no value is
# known to suit this model, it has to be swept.
MUON_LR = 1e-3
MUON_MOMENTUM = 0.95
MUON_WEIGHT_DECAY = 0.1
MUON_LR_ADJUST = "original"
MUON_QKV = ("split", "stacked")


# --------------------------------------------------------------------------- optimizer, schedule

def muon_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """The encoder-block matrices Muon trains: (attention in-projections, the others).

    Per ``nn.TransformerEncoderLayer``: ``self_attn.in_proj_weight`` (query, key, value stacked,
    3d x d) in the first list; ``self_attn.out_proj.weight``, ``linear1.weight`` and
    ``linear2.weight`` in the second. Frozen parameters are left out.
    """
    qkv, other = [], []
    for m in model.modules():
        if isinstance(m, nn.TransformerEncoderLayer):
            qkv.append(m.self_attn.in_proj_weight)
            other += [m.self_attn.out_proj.weight, m.linear1.weight, m.linear2.weight]
    return ([p for p in qkv if p.requires_grad], [p for p in other if p.requires_grad])


class MuonAdamW:
    """Muon on the encoder-block matrices, AdamW on everything else, stepped together.

    ``param_groups`` lists the AdamW groups first (so ``param_groups[0]`` is AdamW's decay
    group), then the Muon groups. ``set_lr`` takes {"adamw": rate, "muon": rate}.
    """

    def __init__(self, adamw: torch.optim.AdamW, muon: Muon) -> None:
        self.adamw = adamw
        self.muon = muon

    @property
    def param_groups(self) -> list[dict]:
        return self.adamw.param_groups + self.muon.param_groups

    def set_lr(self, lr: Mapping[str, float]) -> None:
        if not isinstance(lr, Mapping) or set(lr) != {"adamw", "muon"}:
            raise TypeError(f"Muon + AdamW needs rates {{'adamw': ..., 'muon': ...}}, got {lr!r}")
        for name, opt in (("adamw", self.adamw), ("muon", self.muon)):
            for group in opt.param_groups:
                group["lr"] = lr[name]

    def lrs(self) -> dict[str, float]:
        return {"adamw": self.adamw.param_groups[0]["lr"], "muon": self.muon.param_groups[0]["lr"]}

    def step(self) -> None:
        self.adamw.step()
        self.muon.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return {"adamw": self.adamw.state_dict(), "muon": self.muon.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if set(state) != {"adamw", "muon"}:
            raise ValueError("not a Muon + AdamW optimizer state")
        self.adamw.load_state_dict(state["adamw"])
        self.muon.load_state_dict(state["muon"])


def make_optimizer(model: nn.Module, lr: float, weight_decay: float = WEIGHT_DECAY, *,
                   kind: str = "adamw", muon_lr: float = MUON_LR,
                   muon_momentum: float = MUON_MOMENTUM, muon_weight_decay: float = MUON_WEIGHT_DECAY,
                   muon_lr_adjust: str = MUON_LR_ADJUST, muon_qkv: str = "split",
                   ns_dtype: torch.dtype = torch.bfloat16) -> torch.optim.AdamW | MuonAdamW:
    """``kind`` "adamw": AdamW over ``param_groups(model)`` (no decay on LayerNorm, biases,
    embedding tables); the ``muon_*`` arguments are ignored.

    ``kind`` "muon": a ``MuonAdamW``. Muon (Nesterov) takes ``muon_params(model)`` with rate
    ``muon_lr``, momentum, decoupled weight decay and learning-rate adjustment as given;
    ``muon_qkv`` "split" orthogonalises query, key and value of each in-projection separately,
    "stacked" the 3d x d matrix as one. AdamW takes every other parameter, grouped as
    ``param_groups`` groups them, with rate ``lr`` and ``weight_decay``.
    """
    if kind == "adamw":
        return torch.optim.AdamW(param_groups(model, weight_decay), lr=lr, betas=BETAS, eps=EPS)
    if kind != "muon":
        raise ValueError(f"optimizer kind {kind!r} not in {OPTIMIZERS}")
    if muon_qkv not in MUON_QKV:
        raise ValueError(f"muon_qkv {muon_qkv!r} not in {MUON_QKV}")
    qkv, other = muon_params(model)
    taken = {id(p) for p in qkv + other}
    adam_groups = [dict(g, params=[p for p in g["params"] if id(p) not in taken])
                   for g in param_groups(model, weight_decay)]
    adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=BETAS, eps=EPS)
    muon = Muon([{"params": qkv, "blocks": 3 if muon_qkv == "split" else 1},
                 {"params": other, "blocks": 1}],
                lr=muon_lr, weight_decay=muon_weight_decay, momentum=muon_momentum,
                nesterov=True, adjust_lr=muon_lr_adjust, ns_dtype=ns_dtype)
    return MuonAdamW(adamw, muon)


SCHEDULES = ("cosine", "wsd")


def lr_at(step: int, peak: float, warmup: int, total: int, final_ratio: float = FINAL_LR_RATIO,
          schedule: str = "cosine", decay: int | None = None) -> float:
    """Learning rate of 0-based ``step`` in a run of ``total`` steps.

    Steps 0 .. warmup-1 rise linearly, peak * (step + 1) / warmup, so step 0 already trains and
    step warmup-1 is at the peak. warmup = 0 starts at the peak.

    "cosine": from the warmup a half cosine falls to final_ratio * peak, reached exactly at the
    last step (total - 1); later steps stay there.

    "wsd" (warmup-stable-decay, ``decay`` steps of decay): after the warmup the rate stays at
    the peak up to step total - 1 - decay, then a half cosine over the last ``decay`` steps
    (total - decay .. total - 1) falls to final_ratio * peak, reached exactly at the last step;
    later steps stay there. Needs 1 <= decay <= total - max(warmup, 1).
    """
    if step < 0 or total < 1 or warmup < 0:
        raise ValueError(f"bad schedule: step {step}, warmup {warmup}, total {total}")
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule {schedule!r} not in {SCHEDULES}")
    if step < warmup:
        return peak * (step + 1) / warmup
    anchor = max(warmup - 1, 0)          # last step at the peak
    if schedule == "wsd":
        if decay is None or not 1 <= decay <= total - max(warmup, 1):
            raise ValueError(f"bad wsd decay {decay} for warmup {warmup}, total {total}")
        anchor = total - 1 - decay
        if step <= anchor:               # stable phase: exactly the peak
            return peak
    span = total - 1 - anchor
    progress = 1.0 if span <= 0 else max(0.0, min(1.0, (step - anchor) / span))
    final = final_ratio * peak
    return final + (peak - final) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer: torch.optim.Optimizer | MuonAdamW, lr: float | Mapping[str, float]) -> None:
    """Set every group's rate to ``lr``; a ``MuonAdamW`` takes {"adamw": ..., "muon": ...}
    (each its own peak times the same ``lr_at`` shape)."""
    if isinstance(optimizer, MuonAdamW):
        optimizer.set_lr(lr)
        return
    for group in optimizer.param_groups:
        group["lr"] = lr


# --------------------------------------------------------------------------- one step

def autocast(device: torch.device, precision: str):
    """bf16 autocast for ``precision`` "bf16", nothing for "fp32"."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision {precision!r} not in {PRECISIONS}")
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def batch_to(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def micro_batches(batch: Mapping[str, torch.Tensor], accum: int) -> list[dict[str, torch.Tensor]]:
    """Split a batch of N windows into ``accum`` consecutive micro-batches of N / accum windows."""
    n = int(batch["bits"].shape[0])
    if accum < 1 or n % accum:
        raise ValueError(f"batch of {n} windows does not split into {accum} equal micro-batches")
    size = n // accum
    return [{k: v[i * size:(i + 1) * size] for k, v in batch.items()} for i in range(accum)]


def stage_b_forward(model: nn.Module, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Model outputs for the Stage B heads (instruction embeddings of uncut instructions only)."""
    return model(batch["bits"], heads=STAGE_B_HEADS, instr_row=supcon_instr_row(batch))


Objective = Callable[[dict[str, torch.Tensor]], torch.Tensor]


def accumulate_gradients(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    *,
    accum: int = 1,
    precision: str = "bf16",
    objective: Objective | None = None,
) -> dict[str, torch.Tensor]:
    """Forward and backward over ``accum`` micro-batches; gradients add up in ``.grad``.

    Each micro-batch's objective (default: the Stage B total) is scaled by 1 / accum before
    backward, so the gradients and the returned terms are averages over micro-batches. The
    batch must already be on the model's device. Returns the averaged terms as detached float32
    scalars (device tensors; no host sync here). Does not zero gradients first.
    """
    device = batch["bits"].device
    objective = objective or (lambda terms: terms["total"])
    sums: dict[str, torch.Tensor] = {}
    for mb in micro_batches(batch, accum):
        with autocast(device, precision):
            out = stage_b_forward(model, mb)
        terms = stage_b_losses(out, mb)
        (objective(terms) / accum).backward()
        for k, v in terms.items():
            sums[k] = sums.get(k, 0.0) + v.detach() / accum
    return sums


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | MuonAdamW,
    batch: Mapping[str, torch.Tensor],
    *,
    lr: float | Mapping[str, float] | None = None,
    accum: int = 1,
    precision: str = "bf16",
    clip: float = CLIP_NORM,
) -> dict[str, float]:
    """One optimizer step on one batch (already on the model's device).

    Sets the learning rate (if given; see ``set_lr``), accumulates gradients over ``accum``
    micro-batches, clips the global gradient norm over all parameters to ``clip`` and steps. A
    non-finite gradient norm skips the update. Returns each loss term, "total", "grad_norm"
    (before clipping), "lr" (AdamW's rate), "skipped" (0 or 1), and with Muon "lr_muon".
    """
    if lr is not None:
        set_lr(optimizer, lr)
    optimizer.zero_grad(set_to_none=True)
    terms = accumulate_gradients(model, batch, accum=accum, precision=precision)
    params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, clip)
    finite = bool(torch.isfinite(grad_norm))
    if finite:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    result = {k: float(v) for k, v in terms.items()}
    result["grad_norm"] = float(grad_norm)
    result["lr"] = float(optimizer.param_groups[0]["lr"])
    result["skipped"] = 0 if finite else 1
    if isinstance(optimizer, MuonAdamW):
        result["lr_muon"] = float(optimizer.lrs()["muon"])
    return result


# --------------------------------------------------------------------------- Stage 0 diagnostics

_HUGE = 1e9   # a pull margin no distance reaches: switches the pull hinge off


def group_parts(
    g: torch.Tensor, batch: Mapping[str, torch.Tensor],
    delta_v: float = DELTA_V, delta_d: float = DELTA_D, reg: float = GROUP_REG,
) -> dict[str, torch.Tensor]:
    """L_group split into "pull", "push" and "reg" (reg already times 0.001), via ``group_loss``.

    Each part is group_loss with the other two switched off (push off with delta_d = 0, pull off
    with an unreachable delta_v, reg off with reg = 0); every call averages over the same
    instructions, so pull + push + reg equals L_group.
    """
    ir, cut, fid = batch["instr_row"], batch["cut"], batch["field_id"]
    with torch.no_grad():
        return {
            "pull": group_loss(g, fid, ir, cut, delta_v, 0.0, 0.0),
            "push": group_loss(g, fid, ir, cut, _HUGE, delta_d, 0.0),
            "reg": reg * group_loss(g, fid, ir, cut, _HUGE, 0.0, 1.0),
        }


def _kept_instructions(batch: Mapping[str, torch.Tensor]) -> list[np.ndarray]:
    """Per window, the start rows of uncut instructions (the ones L_group, L_len, SupCon use)."""
    ir = supcon_instr_row(batch).cpu().numpy()
    return [np.unique(row[row >= 0]) for row in ir]


def supcon_floor(batch: Mapping[str, torch.Tensor], tau: float = TAU) -> dict[str, float]:
    """Bounds on the minimum of L_SupCon over unit vectors for this batch's class structure.

    For anchor i with m = |P(i)| positives, negatives n and mean positive similarity s:
        l_i = log(sum_p e^{s_ip/tau} + sum_n e^{s_in/tau}) - s/tau
            >= log(m + sum_n e^{(s_in - s)/tau})            (Jensen on the positives)
            >= log(m + |N(i)| e^{-2/tau})                    (s <= 1, s_in >= -1)
    "lower" is the mean of the last line over anchors. "attained" is the loss of an explicit
    configuration: every instruction of a class at its class vertex of a regular simplex over
    the K classes in the window (pairwise similarity -1/(K-1); fits in 128 dimensions for
    K <= 129), i.e. log(m + |N(i)| e^{-(1 + 1/(K-1))/tau}). The minimum lies between the two;
    both are within about 1e-3 of the mean of log m. Also returns "anchors".
    """
    cls = batch["instr_class"].cpu().numpy()
    lower, attained = [], []
    for w, starts in enumerate(_kept_instructions(batch)):
        if not len(starts):
            continue
        classes, counts = np.unique(cls[w, starts], return_counts=True)
        k = len(classes)
        n_all = len(starts)
        neg_sim = -1.0 / (k - 1) if k > 1 else 1.0
        for c in counts:
            if c < 2:
                continue
            m, negs = c - 1, n_all - c
            lower += [math.log(m + negs * math.exp(-2.0 / tau))] * c
            attained += [math.log(m + negs * math.exp((neg_sim - 1.0) / tau))] * c
    if not lower:
        return {"lower": 0.0, "attained": 0.0, "anchors": 0}
    return {"lower": float(np.mean(lower)), "attained": float(np.mean(attained)), "anchors": len(lower)}


def group_reg_floor(batch: Mapping[str, torch.Tensor], delta_d: float = DELTA_D,
                    reg: float = GROUP_REG) -> dict[str, float]:
    """Bounds on the smallest L_group for this batch: pull and push can be 0, the regularizer not.

    With pull and push at 0, an instruction's F field means are pairwise >= 2 delta_d apart.
    At most one mean can lie closer than delta_d to the origin, so mean |mu_f| >=
    delta_d (F - 1) / F ("lower"); a regular simplex centred at the origin attains
    2 delta_d sqrt((F - 1) / (2F)) ("attained"; fits in 16 dimensions for F <= 17). Both are
    exact (0, or delta_d) for F <= 2. Returned values are reg times the mean over instructions
    that have at least one field, as in group_loss; also "instructions" and "max_fields".
    """
    fid = batch["field_id"].cpu().numpy()
    b = fid.shape[0]
    fid = fid.reshape(b, fid.shape[1], -1)
    instr_row = supcon_instr_row(batch).cpu().numpy()
    lower, attained, max_f = [], [], 0
    for w, starts in enumerate(_kept_instructions(batch)):
        for s in starts:
            ids = fid[w, instr_row[w] == s].ravel()
            f = len(np.unique(ids[ids >= 0]))
            if f == 0:
                continue
            max_f = max(max_f, f)
            lower.append(delta_d * (f - 1) / f)
            attained.append(2 * delta_d * math.sqrt((f - 1) / (2 * f)))
    if not lower:
        return {"lower": 0.0, "attained": 0.0, "instructions": 0, "max_fields": 0}
    return {"lower": reg * float(np.mean(lower)), "attained": reg * float(np.mean(attained)),
            "instructions": len(lower), "max_fields": max_f}


@torch.no_grad()
def evaluate_stage_b(model: nn.Module, batch: Mapping[str, torch.Tensor], *, accum: int = 1,
                     precision: str = "bf16") -> dict[str, float]:
    """Stage B terms, L_group's parts and the SupCon and L_group floors, without gradients.

    Averaged over the same ``accum`` micro-batches a training step uses, so the numbers are on
    the scale of the logged training loss (a floor of an average of micro-batch means is the
    average of the micro-batch floors).
    """
    was_training = model.training
    model.eval()
    acc: dict[str, float] = {}
    try:
        for mb in micro_batches(batch, accum):
            with autocast(mb["bits"].device, precision):
                out = stage_b_forward(model, mb)
            vals = {k: float(v) for k, v in stage_b_losses(out, mb).items()}
            vals.update({f"group_{k}": float(v) for k, v in group_parts(out["grouping"], mb).items()})
            sc, gr = supcon_floor(mb), group_reg_floor(mb)
            vals.update(supcon_floor_lower=sc["lower"], supcon_floor=sc["attained"],
                        group_floor_lower=gr["lower"], group_floor=gr["attained"])
            for k, v in vals.items():
                acc[k] = acc.get(k, 0.0) + v / accum
    finally:
        model.train(was_training)
    return acc


# --------------------------------------------------------------------------- Stage A

def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1, np.uint64)[0])


def stage_a_mask(batch: int, rows: int, cols: int, seed: int, step: int,
                 ratio: float = MASK_RATIO) -> torch.Tensor:
    """The span mask of training step ``step`` (B x rows x cols bool, on the CPU).

    Drawn with a CPU generator seeded from (seed, step), so it depends on nothing else: a
    resumed run draws the same masks, on any device.
    """
    gen = torch.Generator().manual_seed(_seed(seed, step, 0x4D41534B))
    return span_mask(batch, rows, cols, gen, ratio)


def stage_a_accumulate(model: nn.Module, raw_bytes: torch.Tensor, mask: torch.Tensor, *,
                       accum: int = 1, precision: str = "bf16") -> dict[str, torch.Tensor]:
    """Forward and backward of L_A over ``accum`` micro-batches; gradients add up in ``.grad``.

    ``raw_bytes`` (B x 2R uint8) and ``mask`` (B x R x C bool) must be on the model's device;
    bits are unpacked there. Each micro-batch's mean over its masked patches is weighted by its
    share of the batch's masked patches, so loss and gradients are the full-batch mean over
    masked patches. Returns detached device scalars "loss" and "acc" (masked-patch accuracy);
    no host sync. Does not zero gradients first.
    """
    device = raw_bytes.device
    inputs = stage_a_inputs(raw_bytes)
    inputs["mask"] = mask
    total = mask.sum().clamp_min(1).float()
    loss_sum = torch.zeros((), device=device)
    acc_sum = torch.zeros((), device=device)
    for mb in micro_batches(inputs, accum):
        with autocast(device, precision):
            out = model(mb["bits"], mb["mask"], heads=STAGE_A_HEADS)
        res = stage_a_loss(out["masked_patch"], mb["patch_value"], mb["mask"])
        share = mb["mask"].sum().float() / total
        (res["loss"] * share).backward()
        loss_sum += res["loss"].detach() * share
        acc_sum += res["acc"] * share
    return {"loss": loss_sum, "acc": acc_sum}


def stage_a_train_step(model: nn.Module, optimizer: torch.optim.Optimizer | MuonAdamW,
                       raw_bytes: torch.Tensor, mask: torch.Tensor, *,
                       lr: float | Mapping[str, float], accum: int = 1, precision: str = "bf16",
                       clip: float = CLIP_NORM) -> dict[str, torch.Tensor]:
    """One Stage A optimizer step (``lr`` as ``set_lr`` takes it). Returns device scalars
    "loss", "acc", "grad_norm" (before clipping), without a host sync. A non-finite loss is not
    caught here (that would need a sync every step); the caller checks the returned values when
    it logs.
    """
    set_lr(optimizer, lr)
    optimizer.zero_grad(set_to_none=True)
    res = stage_a_accumulate(model, raw_bytes, mask, accum=accum, precision=precision)
    params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
    res["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, clip).detach()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return res


@dataclass
class MonitorSet:
    """Fixed Stage A evaluation windows per level, each with a fixed mask.

    Attributes (per level k): ``raw[k]`` N x 2R uint8 bytes, ``field_type[k]`` N x 8R uint8
    labels, ``mask[k]`` N x R x C bool, ``source[k]`` window indices in ``split``.
    """

    split: str
    raw: dict[int, torch.Tensor]
    field_type: dict[int, torch.Tensor]
    mask: dict[int, torch.Tensor]
    source: dict[int, np.ndarray]

    def windows(self) -> dict[str, int]:
        return {f"L{k}": int(v.shape[0]) for k, v in self.raw.items()}


def build_monitor(sets: Mapping[int, WindowSet], cols: int = 4, seed: int = 0,
                  ratio: float = MASK_RATIO) -> MonitorSet:
    """A MonitorSet from per-level WindowSets holding ``bytes`` and ``field_type``.

    Level k's masks come from a CPU generator seeded from (seed, k), so the same windows get
    the same masks in every evaluation and every run.
    """
    raw, ftype, mask, source = {}, {}, {}, {}
    for k, ws in sorted(sets.items()):
        raw[k] = torch.from_numpy(np.ascontiguousarray(ws.arrays["bytes"], dtype=np.uint8))
        ftype[k] = torch.from_numpy(np.ascontiguousarray(ws.arrays["field_type"], dtype=np.uint8))
        rows = raw[k].shape[1] // 2
        gen = torch.Generator().manual_seed(_seed(seed, k, 0x4D4F4E))
        mask[k] = span_mask(len(ws), rows, cols, gen, ratio)
        source[k] = ws.source.copy()
    split = next(iter(sets.values())).split if sets else ""
    return MonitorSet(split, raw, ftype, mask, source)


def _rates(correct: torch.Tensor, count: torch.Tensor) -> dict[str, float | None]:
    return {name: (float(correct[i] / count[i]) if float(count[i]) > 0 else None)
            for i, name in enumerate(FIELD_TYPE_NAMES)}


@torch.no_grad()
def evaluate_stage_a(model: nn.Module, monitor: MonitorSet, *, device: torch.device,
                     batch_size: int, precision: str = "bf16", pad: bool = False) -> dict[str, Any]:
    """L_A and masked accuracy on the monitor set: overall, per level, per field type, per
    level x field type.

    "loss" and "acc" are means over masked patches (overall = pooled over all levels' masked
    patches). Per field type the accuracy is per bit, as ``stage_a_loss`` defines it: bit b of
    the predicted 4-bit value against the true bit, counted under that bit's field type, so a
    patch whose bits have several types counts toward each. A type with no masked bits is None.

    ``pad``: fill each level's last, short batch up to ``batch_size`` windows with copies of its
    last window before the forward pass and drop their outputs, so a model compiled for fixed
    shapes sees one batch size. Windows do not interact in the encoder, so the result is the
    same up to float rounding.
    """
    was_training = model.training
    model.eval()
    n_types = len(FIELD_TYPE_NAMES)

    def zeros() -> torch.Tensor:
        return torch.zeros(n_types, dtype=torch.float64, device=device)

    total = {"loss": 0.0, "right": 0.0, "masked": 0, "bit_correct": zeros(), "bit_count": zeros()}
    by_level = {}
    try:
        for k in sorted(monitor.raw):
            loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            right = torch.zeros((), dtype=torch.float64, device=device)
            masked = torch.zeros((), dtype=torch.int64, device=device)
            bit_correct, bit_count = zeros(), zeros()
            n = monitor.raw[k].shape[0]
            for lo in range(0, n, batch_size):
                raw = monitor.raw[k][lo:lo + batch_size].to(device, non_blocking=True)
                mask = monitor.mask[k][lo:lo + batch_size].to(device, non_blocking=True)
                ft = monitor.field_type[k][lo:lo + batch_size].to(device, non_blocking=True)
                inputs = stage_a_inputs(raw)
                b = raw.shape[0]
                bits, fwd_mask = inputs["bits"], mask
                if pad and b < batch_size:
                    fill = batch_size - b
                    bits = torch.cat([bits, bits[-1:].expand(fill, *bits.shape[1:])])
                    fwd_mask = torch.cat([mask, mask[-1:].expand(fill, *mask.shape[1:])])
                with autocast(device, precision):
                    out = model(bits, fwd_mask, heads=STAGE_A_HEADS)
                ft = ft.long().view(b, mask.shape[1], mask.shape[2], -1)
                res = stage_a_loss(out["masked_patch"][:b], inputs["patch_value"], mask, ft, n_types)
                m = mask.sum()
                loss_sum += res["loss"].double() * m
                right += res["acc"].double() * m
                masked += m
                bit_correct += res["bit_correct"].double()
                bit_count += res["bit_count"].double()
            m = int(masked)
            by_level[f"L{k}"] = {
                "windows": n, "masked": m,
                "loss": float(loss_sum) / max(m, 1), "acc": float(right) / max(m, 1),
                "acc_by_type": _rates(bit_correct, bit_count),
                "bits_by_type": {name: int(bit_count[i]) for i, name in enumerate(FIELD_TYPE_NAMES)},
            }
            total["loss"] += float(loss_sum)
            total["right"] += float(right)
            total["masked"] += m
            total["bit_correct"] += bit_correct
            total["bit_count"] += bit_count
    finally:
        model.train(was_training)
    m = max(total["masked"], 1)
    return {"split": monitor.split, "masked": total["masked"], "loss": total["loss"] / m,
            "acc": total["right"] / m, "acc_by_type": _rates(total["bit_correct"], total["bit_count"]),
            "by_level": by_level}


# --------------------------------------------------------------------------- Stage B

STAGE_B_LR = 3e-4
STAGE_B_WARMUP = 500
EXACT_THRESHOLDS = (1.0, 1.5)   # field-decoder distance thresholds; 1.0 is metrics.py's default


def stage_b_train_step(model: nn.Module, optimizer: torch.optim.Optimizer | MuonAdamW,
                       batch: Mapping[str, torch.Tensor], *, lr: float | Mapping[str, float],
                       accum: int = 1, precision: str = "bf16",
                       clip: float = CLIP_NORM) -> dict[str, torch.Tensor]:
    """One Stage B optimizer step on a batch already on the model's device (``lr`` as
    ``set_lr`` takes it). Returns the loss terms (``TERMS``) and "grad_norm" (before clipping)
    as detached device scalars. Like ``stage_a_train_step`` it always steps and does not check
    for non-finite values (the caller does when it logs); the losses themselves sync with the
    host a few times per step (``torch.unique``, set sizes), which is why this adds none.
    """
    set_lr(optimizer, lr)
    optimizer.zero_grad(set_to_none=True)
    res = accumulate_gradients(model, batch, accum=accum, precision=precision)
    params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
    res["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, clip).detach()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return res


@dataclass
class StageBMonitor:
    """Fixed Stage B evaluation windows of one test set, per level, as stored records.

    ``name`` is the set (the split asked for); ``sets[k]`` holds level k's windows with the
    ``STAGE_B_KEYS`` arrays, ``sets[k].split`` the split they came from (L0 of a held-out-encoding
    set comes from ``heldout_programs``) and ``sets[k].source`` their indices there.
    """

    name: str
    sets: dict[int, WindowSet]

    def windows(self) -> dict[str, int]:
        return {f"L{k}": len(v) for k, v in self.sets.items()}

    def sources(self) -> dict[str, str]:
        return {f"L{k}": v.split for k, v in self.sets.items()}


def stage_b_outputs(model: ViTEncoder, batch: Mapping[str, torch.Tensor], *,
                    pad_to: int | None = None) -> dict[str, torch.Tensor]:
    """Stage B head outputs, as ``stage_b_forward`` gives them, for a batch on the model's
    device. ``pad_to``: encode with the batch filled up to that many windows (copies of the last)
    and drop the copies before the heads, so a model compiled for fixed shapes sees one batch
    size; windows do not interact in the encoder, so the outputs are the same up to rounding."""
    bits = batch["bits"]
    b = bits.shape[0]
    if pad_to is not None and b < pad_to:
        bits = torch.cat([bits, bits[-1:].expand(pad_to - b, *bits.shape[1:])])
    hidden = model.encode(bits)[:b]
    out = {"hidden": hidden, "field_type": model.field_type(hidden),
           "grouping": model.grouping(hidden)}
    out["start"], out["length"] = model.start_length(hidden)
    out["instr_embed"], out["instr_batch"], out["instr_start"] = model.instr_embed(
        hidden, supcon_instr_row(batch))
    return out


def _metric_summary(r: Mapping[str, Any]) -> dict[str, Any]:
    """The headline numbers of one ``MetricAccumulator`` level result."""
    def get(*path: str) -> Any:
        x: Any = r
        for p in path:
            x = None if x is None else x.get(p)
        return x
    return {"type_macro_f1": get("field_type", "macro_f1"),
            "type_macro_f1_code": get("field_type", "macro_f1_code"),
            "type_acc": get("field_type", "accuracy"),
            "field_f1": get("field", "f1"),
            "exact_format": get("exact_format", "rate"),
            "field_f1_fixed_merged": get("field_fixed_merged", "f1"),
            "exact_format_fixed_merged": get("exact_format_fixed_merged", "rate"),
            "length_acc": get("length", "accuracy"),
            "ari": get("clustering", "ari")}


_SCORE_KEYS = {"field_type": np.int8, "field_id": np.int16, "start": np.int8, "length": np.int8,
               "cut": bool, "instr_class": np.int16, "level": np.int8, "instr_row": np.int16}


def _score_eval_batch(batch: Mapping[str, np.ndarray], pred_type: np.ndarray,
                      grouping: np.ndarray, pred_len: np.ndarray, emb: np.ndarray,
                      emb_window: np.ndarray, emb_row: np.ndarray,
                      thresholds: Sequence[float]) -> list[dict[int, dict[str, Any]]]:
    """``score_batch`` counts per level of one evaluation batch, one dict per threshold.
    Module-level and numpy-only so a worker process can run it."""
    from .metrics import MetricAccumulator, clusters_from_embeddings, decode_fields

    b, rows = batch["instr_row"].shape
    cluster = clusters_from_embeddings(emb, emb_window, emb_row, (b, rows))
    out = []
    for th in thresholds:
        acc = MetricAccumulator()
        acc.add(batch, pred_type, decode_fields(grouping, batch["instr_row"], threshold=th),
                pred_len, cluster)
        out.append(acc.levels)
    return out


@torch.no_grad()
def evaluate_stage_b_monitor(model: ViTEncoder, monitor: StageBMonitor, *, device: torch.device,
                             batch_size: int, precision: str = "bf16", pad: bool = False,
                             thresholds: Sequence[float] = EXACT_THRESHOLDS,
                             workers: int = 0) -> dict[str, Any]:
    """Stage B losses and metrics on one monitor set: overall ("all") and per level.

    Losses: each term per batch, averaged over batches weighted by their windows. That is the
    exact mean for L_type (over bits) and L_start (over rows); for L_len, L_group and L_SupCon
    (means over a varying number of items per window) it is the mean of batch means.

    Metrics (``harness.vit.metrics``), with TRUE starts and lengths ("boundaries": "oracle"):
    field-type macro-F1 over the classes that occur, field F1, exact-format rate (as stored and
    with fixed bits merged), length accuracy, clustering ARI. Fields are decoded from the
    grouping vectors at ``thresholds[0]`` (metrics.py's default 1.0) for the full results; each
    further threshold adds its field F1 and exact-format rate under "by_threshold". "all" pools
    the counts of every level. ``pad`` as ``stage_b_outputs``' ``pad_to=batch_size``.

    ``workers`` > 0 scores the batches (field decoding and metrics, all on the CPU and most of
    the time) in that many worker processes while the GPU runs the next batches; the counts are
    merged in batch order, so the result is the same as with ``workers`` = 0.
    """
    import concurrent.futures
    import multiprocessing

    from .metrics import MetricAccumulator

    was_training = model.training
    model.eval()
    accs = [MetricAccumulator() for _ in thresholds]
    loss_sum: dict[int, dict[str, float]] = {}
    win: dict[int, int] = {}
    pool = (concurrent.futures.ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")) if workers > 0 else None)
    pending: list[concurrent.futures.Future] = []

    def merge(levels_per_threshold: list[dict[int, dict[str, Any]]]) -> None:
        for acc, levels in zip(accs, levels_per_threshold):
            for level, counts in levels.items():
                acc.add_counts(level, counts)

    try:
        for k, ws in sorted(monitor.sets.items()):
            for lo in range(0, len(ws), batch_size):
                ix = np.arange(lo, min(lo + batch_size, len(ws)))
                cpu = ws.batch(ix)
                batch = batch_to(cpu, device)
                with autocast(device, precision):
                    out = stage_b_outputs(model, batch, pad_to=batch_size if pad else None)
                terms = stage_b_losses(out, batch)
                b = len(ix)
                sums = loss_sum.setdefault(k, {t: 0.0 for t in TERMS})
                for t in TERMS:
                    sums[t] += float(terms[t]) * b
                win[k] = win.get(k, 0) + b
                job = ({key: cpu[key].numpy().astype(dt) for key, dt in _SCORE_KEYS.items()},
                       out["field_type"].argmax(-1).to(torch.uint8).cpu().numpy(),
                       out["grouping"].float().cpu().numpy(),
                       out["length"].float().cpu().numpy(),
                       out["instr_embed"].float().cpu().numpy(),
                       out["instr_batch"].cpu().numpy(), out["instr_start"].cpu().numpy(),
                       tuple(thresholds))
                if pool is None:
                    merge(_score_eval_batch(*job))
                    continue
                pending.append(pool.submit(_score_eval_batch, *job))
                while len(pending) > 2 * workers:       # bound the queued batches' memory
                    merge(pending.pop(0).result())
        while pending:
            merge(pending.pop(0).result())
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        model.train(was_training)

    def pooled(acc: Any) -> dict[str, Any]:
        merged = type(acc)()
        for counts in acc.levels.values():
            merged.add_counts(-1, counts)
        return merged.result()["L-1"]

    results = [{**acc.result(), "all": pooled(acc)} for acc in accs]
    losses = {f"L{k}": {t: v / win[k] for t, v in s.items()} for k, s in loss_sum.items()}
    n_all = sum(win.values())
    losses["all"] = {t: sum(s[t] for s in loss_sum.values()) / max(n_all, 1) for t in TERMS}
    main = results[0]
    keys = ["all"] + [f"L{k}" for k in sorted(win)]
    return {
        "set": monitor.name, "sources": monitor.sources(), "windows": monitor.windows(),
        "boundaries": "oracle (true starts and lengths)", "threshold": thresholds[0],
        "losses": {k: losses[k] for k in keys},
        "summary": {k: _metric_summary(main[k]) for k in keys},
        "by_threshold": {f"{th:g}": {k: {"field_f1": r[k]["field"]["f1"],
                                         "exact_format": r[k]["exact_format"]["rate"],
                                         "exact_format_fixed_merged":
                                             r[k]["exact_format_fixed_merged"]["rate"]}
                                     for k in keys}
                         for th, r in zip(thresholds, results)},
        "metrics": {k: main[k] for k in keys},
    }


# --------------------------------------------------------------------------- checkpoints

_CKPT_RE = re.compile(r"^step-(\d{8})\.pt$")


def checkpoint_path(out: Path, step: int) -> Path:
    return Path(out) / f"step-{step:08d}.pt"


def list_checkpoints(out: Path) -> list[tuple[int, Path]]:
    """(step, path) of the ``step-NNNNNNNN.pt`` files in ``out``, by step."""
    out = Path(out)
    if not out.is_dir():
        return []
    found = [(int(m.group(1)), out / m.group(0)) for m in map(_CKPT_RE.match, os.listdir(out)) if m]
    return sorted(found)


def prune_checkpoints(out: Path, keep: int = 3) -> list[Path]:
    """Delete all but the last ``keep`` step checkpoints; returns the deleted paths. ``best.pt``,
    ``final`` files and anything else in ``out`` are not touched."""
    doomed = [p for _, p in list_checkpoints(out)[:-keep]] if keep > 0 else []
    for p in doomed:
        p.unlink()
    return doomed


def save_atomic(obj: Any, path: Path) -> None:
    """torch.save to a temporary file in the same directory, fsync, then rename over ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


ENCODER_PREFIXES = ("embed.", "encoder.")


def encoder_state(model: ViTEncoder) -> dict[str, torch.Tensor]:
    """Patch embedding, mask token, position tables and the encoder blocks (with the final
    LayerNorm): what Stage B starts from. No head is included."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if k.startswith(ENCODER_PREFIXES)}


def load_encoder_weights(model: ViTEncoder, path: Path | str) -> dict[str, Any]:
    """Load an encoder-weights file (written by Stage A) into ``model``'s embedding and encoder;
    heads keep their own initialization. The file's config must match the model's except for
    the masked-patch head. Returns the file's metadata (everything but the weights)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dataclasses.asdict(model.cfg)
    for name, value in blob["config"].items():
        if name not in ("masked_patch_head", "dropout") and cfg.get(name) != value:
            raise ValueError(f"{path}: config {name}={value!r}, model has {cfg.get(name)!r}")
    want = {k for k in model.state_dict() if k.startswith(ENCODER_PREFIXES)}
    got = set(blob["state"])
    if want != got:
        raise ValueError(f"{path}: encoder keys differ (missing {sorted(want - got)[:4]}, "
                         f"unexpected {sorted(got - want)[:4]})")
    model.load_state_dict(blob["state"], strict=False)
    return {k: v for k, v in blob.items() if k != "state"}


def model_from_config(config: Mapping[str, Any]) -> ViTEncoder:
    return ViTEncoder(ViTConfig(**config))

