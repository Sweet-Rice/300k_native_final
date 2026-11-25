"""Muon with row-block orthogonalisation, following ``torch.optim.Muon`` (PyTorch 2.9.1).

The update rule is the installed one's, step for step: momentum buffer B <- lerp(B, g, 1 - mu)
(an exponential average, which is what the code does; its docstring writes mu B + g, and the two
differ only in scale, which the normalisation removes), Nesterov update lerp(g, B, mu), five
quintic Newton-Schulz steps with coefficients (3.4445, -4.7750, 2.0315) after dividing by the
Frobenius norm (clamped at eps), decoupled weight decay theta <- theta (1 - lr wd) with the
unadjusted rate, then theta <- theta - lr' O with lr' = lr sqrt(max(1, A / B)) ("original") or
lr 0.2 sqrt(max(A, B)) ("match_rms_adamw").

Two additions:

``blocks`` (per parameter group): split each A x B parameter into ``blocks`` equal row blocks of
A / blocks rows and orthogonalise each block as its own matrix; the learning-rate adjustment
uses the block's shape. The attention in-projection holds query, key and value stacked as one
3d x d matrix, and with blocks = 3 each is orthogonalised separately, as when they are three
parameters. The momentum buffer stays one tensor per parameter (the momentum is elementwise, so
this is the same as three buffers).

``ns_dtype``: the dtype Newton-Schulz runs in (the installed implementation always uses
bfloat16). The result is added to the parameter in that dtype, as there.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch

__all__ = ["LR_ADJUST", "Muon", "NS_COEFFICIENTS", "NS_EPS", "NS_STEPS", "adjusted_lr",
           "newton_schulz"]

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5
NS_EPS = 1e-7
LR_ADJUST = ("original", "match_rms_adamw")


def newton_schulz(g: torch.Tensor, coefficients: tuple[float, float, float] = NS_COEFFICIENTS,
                  steps: int = NS_STEPS, eps: float = NS_EPS,
                  dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Approximate orthogonalisation of a 2-D ``g``: U S' V^T with S' roughly in (0.5, 1.5)
    (``torch.optim._muon._zeropower_via_newtonschulz``). Returns a new tensor of ``dtype``."""
    if g.ndim != 2:
        raise ValueError(f"Newton-Schulz needs a 2-D matrix, got shape {tuple(g.shape)}")
    a, b, c = coefficients
    tall = g.size(0) > g.size(1)
    x = g.to(dtype)
    if tall:
        x = x.T
    x = x / x.norm().clamp(min=eps)        # spectral norm <= Frobenius norm = 1
    for _ in range(steps):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    return x.T if tall else x


def adjusted_lr(lr: float, adjust: str, shape: tuple[int, int]) -> float:
    rows, cols = shape
    if adjust == "original":
        return lr * math.sqrt(max(1, rows / cols))
    if adjust == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(rows, cols))
    raise ValueError(f"learning-rate adjustment {adjust!r} not in {LR_ADJUST}")


class Muon(torch.optim.Optimizer):
    """Muon for 2-D parameters; defaults are ``torch.optim.Muon``'s. Group keys: lr,
    weight_decay, momentum, nesterov, ns_coefficients, eps, ns_steps, adjust_lr, blocks."""

    def __init__(self, params: Iterable, lr: float = 1e-3, weight_decay: float = 0.1,
                 momentum: float = 0.95, nesterov: bool = True,
                 ns_coefficients: tuple[float, float, float] = NS_COEFFICIENTS,
                 eps: float = NS_EPS, ns_steps: int = NS_STEPS, adjust_lr: str = "original",
                 blocks: int = 1, ns_dtype: torch.dtype = torch.bfloat16) -> None:
        if lr < 0 or momentum < 0 or weight_decay < 0:
            raise ValueError(f"bad Muon settings: lr {lr}, momentum {momentum}, "
                             f"weight_decay {weight_decay}")
        defaults = {"lr": lr, "weight_decay": weight_decay, "momentum": momentum,
                    "nesterov": nesterov, "ns_coefficients": tuple(ns_coefficients), "eps": eps,
                    "ns_steps": ns_steps, "adjust_lr": adjust_lr, "blocks": blocks}
        super().__init__(params, defaults)
        # Not a group setting, so loading a state dict does not change it.
        self.ns_dtype = ns_dtype
        for group in self.param_groups:
            if group["adjust_lr"] not in LR_ADJUST:
                raise ValueError(f"adjust_lr {group['adjust_lr']!r} not in {LR_ADJUST}")
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"Muon takes 2-D parameters only, got shape {tuple(p.shape)}")
                if group["blocks"] < 1 or p.shape[0] % group["blocks"]:
                    raise ValueError(f"{p.shape[0]} rows do not split into {group['blocks']} blocks")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd, mu = group["lr"], group["weight_decay"], group["momentum"]
            blocks = group["blocks"]
            ns = dict(coefficients=group["ns_coefficients"], steps=group["ns_steps"],
                      eps=group["eps"], dtype=self.ns_dtype)
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1 - mu)
                update = grad.lerp(buf, mu) if group["nesterov"] else buf
                rows = p.shape[0] // blocks
                if blocks == 1:
                    update = newton_schulz(update, **ns)
                else:
                    update = torch.cat([newton_schulz(u, **ns) for u in update.split(rows)])
                p.mul_(1 - lr * wd)
                p.add_(update, alpha=-adjusted_lr(lr, group["adjust_lr"], (rows, p.shape[1])))
        return loss
