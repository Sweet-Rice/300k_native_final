"""Muon on the encoder-block matrices, AdamW on the rest, and the learning-rate schedules."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

BETAS = (0.9, 0.98)
EPS = 1e-6
WEIGHT_DECAY = 0.01
CLIP_NORM = 1.0
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def newton_schulz(g: torch.Tensor) -> torch.Tensor:
    """Five quintic Newton-Schulz steps in bf16, as torch.optim.Muon."""
    a, b, c = NS_COEFFICIENTS
    tall = g.size(0) > g.size(1)
    x = g.to(torch.bfloat16)
    if tall:
        x = x.T
    x = x / x.norm().clamp(min=1e-7)
    for _ in range(5):
        gram = x @ x.T
        x = torch.addmm(x, torch.addmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    """Nesterov Muon with decoupled weight decay; a group's "blocks" orthogonalises row blocks
    separately (3 for a stacked q/k/v in-projection)."""

    def __init__(self, params, lr: float, weight_decay: float, momentum: float):
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum, "blocks": 1})

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr, wd, mu, blocks = group["lr"], group["weight_decay"], group["momentum"], group["blocks"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - mu)
                update = p.grad.lerp(buf, mu)
                rows = p.shape[0] // blocks
                update = torch.cat([newton_schulz(u) for u in update.split(rows)])
                p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr * math.sqrt(max(1, rows / p.shape[1])))


def param_groups(model: nn.Module) -> list[dict]:
    """AdamW groups: weight decay on matrices, none on 1-D parameters and embedding tables."""
    tables = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 or id(p) in tables else decay).append(p)
    return [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}]


def muon_params(model: nn.Module) -> tuple[list, list]:
    """(q/k/v in-projections, other attention and MLP matrices) of the encoder layers."""
    qkv, other = [], []
    for m in model.modules():
        if isinstance(m, nn.TransformerEncoderLayer):
            qkv.append(m.self_attn.in_proj_weight)
            other += [m.self_attn.out_proj.weight, m.linear1.weight, m.linear2.weight]
    return [p for p in qkv if p.requires_grad], [p for p in other if p.requires_grad]


def make_optimizers(model: nn.Module, lr: float, muon_lr: float, muon_momentum: float,
                    muon_wd: float) -> list[torch.optim.Optimizer]:
    """[AdamW, Muon]; every group keeps its own peak rate in group["peak"]."""
    qkv, other = muon_params(model)
    taken = {id(p) for p in qkv + other}
    adam_groups = [dict(g, params=[p for p in g["params"] if id(p) not in taken], peak=lr)
                   for g in param_groups(model)]
    adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=BETAS, eps=EPS)
    muon = Muon([{"params": qkv, "blocks": 3, "peak": muon_lr}, {"params": other, "peak": muon_lr}],
                lr=muon_lr, weight_decay=muon_wd, momentum=muon_momentum)
    return [adamw, muon]


def optimizer_state(opts: list) -> dict:
    return {"adamw": opts[0].state_dict(), "muon": opts[1].state_dict()}


def load_optimizer_state(opts: list, state: dict) -> None:
    for opt, key in zip(opts, ("adamw", "muon")):
        peaks = [g["peak"] for g in opt.param_groups]
        opt.load_state_dict(state[key])
        for g, peak in zip(opt.param_groups, peaks):   # older checkpoints carry no peak
            g["peak"] = peak


def set_lr(opts: list, factor: float) -> None:
    for opt in opts:
        for g in opt.param_groups:
            g["lr"] = g["peak"] * factor


# Schedules: factor(step, s) after warmup, as a multiple of each group's peak. s has warmup,
# total, final_ratio and decay (wsd: steps of the final decay). Add one by adding an entry.

def _cosine_from(step: int, anchor: int, s) -> float:
    """Half cosine from 1 at anchor to final_ratio at the last step (total - 1)."""
    span = s.total - 1 - anchor
    progress = 1.0 if span <= 0 else max(0.0, min(1.0, (step - anchor) / span))
    return s.final_ratio + (1 - s.final_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def cosine(step: int, s) -> float:
    return _cosine_from(step, max(s.warmup - 1, 0), s)


def wsd(step: int, s) -> float:
    anchor = s.total - 1 - s.decay
    return 1.0 if step <= anchor else _cosine_from(step, anchor, s)


def constant(step: int, s) -> float:
    return 1.0


SCHEDULES = {"wsd": wsd, "cosine": cosine, "constant": constant}


def lr_factor(step: int, s) -> float:
    if step < s.warmup:
        return (step + 1) / s.warmup
    return SCHEDULES[s.name](step, s)
