#!/usr/bin/env python3
"""Benchmark one training step of the ViT encoder skeleton on random input.

The model is the architecture doc's code skeleton: ``PatchEmbed`` (4 bits as +1/-1 -> d, mask
token, row and column tables) feeding ``nn.TransformerEncoder`` with ``norm_first=True``,
8 blocks, d = 256, 4 heads, MLP 1,024, 512 rows x 4 columns = 2,048 tokens. A stand-in loss
touches every token: a linear d -> 16 head predicts each patch's nybble value, cross-entropy in
float32, with 15% of patches replaced by the mask token. One step is forward, backward and an
AdamW update (training.md settings: betas 0.9/0.98, eps 1e-6, weight decay 0.01, clip 1.0).

Modes:

- default: time ``--steps`` optimizer steps after ``--warmup`` steps and print one JSON line
  (config, torch version, peak allocated/reserved memory, mean step time, tokens per second,
  enabled SDPA backends, loss finiteness, float32 checks under autocast).
- ``--profile``: also record the GPU kernel names of one step whose names look like attention.
- ``--sdpa-probe``: no training; call bare ``F.scaled_dot_product_attention`` at 2,048 tokens
  with each backend forced in turn and print one JSON line per backend (available or the error,
  peak memory, max abs difference to the fp32 math path, finite gradients).

Exit status: 0 on success, 3 on out-of-memory (a JSON line with ``"oom": true`` is printed),
2 on bad arguments.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

D, ROWS, COLS = 256, 512, 4
TOKENS = ROWS * COLS
HEADS, LAYERS, MLP = 4, 8, 4 * D
BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "math": SDPBackend.MATH,
}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- model (doc skeleton)

class PatchEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, D)                    # 4 bits as +1/-1 -> d
        self.mask_token = nn.Parameter(torch.zeros(D))
        self.row = nn.Embedding(ROWS, D)
        self.col = nn.Embedding(COLS, D)

    def forward(self, bits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # bits: B x 512 x 4 x 4 float, mask: B x 512 x 4 bool
        x = self.proj(bits)                            # B x 512 x 4 x d
        if mask is not None:
            x = torch.where(mask[..., None], self.mask_token.to(x.dtype), x)
        x = x + self.row.weight[:, None, :] + self.col.weight[None, :, :]
        return x.flatten(1, 2)                         # B x 2048 x d


class Bench(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = PatchEmbed()
        block = nn.TransformerEncoderLayer(
            d_model=D, nhead=HEADS, dim_feedforward=MLP, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, num_layers=LAYERS, norm=nn.LayerNorm(D),
                                             enable_nested_tensor=False)
        self.head = nn.Linear(D, 16)                   # stand-in: nybble value per patch

    def forward(self, bits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.embed(bits, mask)))  # B x 2048 x 16


def random_batch(batch: int, device: torch.device, gen: torch.Generator) -> tuple[torch.Tensor, ...]:
    raw = torch.randint(0, 2, (batch, ROWS, COLS, 4), device=device, generator=gen)
    bits = raw.float() * 2 - 1
    target = (raw * torch.tensor([1, 2, 4, 8], device=device)).sum(-1).flatten(1)  # B x 2048
    mask = torch.rand((batch, ROWS, COLS), device=device, generator=gen) < 0.15
    return bits, mask, target


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.float().flatten(0, 1), target.flatten())


def sdpa_flags() -> dict[str, bool]:
    b = torch.backends.cuda
    return {"flash": b.flash_sdp_enabled(), "mem_efficient": b.mem_efficient_sdp_enabled(),
            "math": b.math_sdp_enabled(), "cudnn": b.cudnn_sdp_enabled()}


def environment(device: torch.device) -> dict[str, Any]:
    env: dict[str, Any] = {
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "aotriton_experimental": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
        "sdpa_flags": sdpa_flags(),
    }
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        env.update(device_name=torch.cuda.get_device_name(device),
                   mem_free_at_start_gib=round(free / 2**30, 3),
                   mem_total_gib=round(total / 2**30, 3))
    return env


# --------------------------------------------------------------------------- training benchmark

def float32_checks(model: Bench, bits, mask, target, autocast) -> dict[str, Any]:
    """Run one forward under the step's autocast setting; record dtypes of LayerNorm outputs and loss."""
    seen: dict[str, set[str]] = {}

    def hook(mod, inp, out):
        seen.setdefault(type(mod).__name__, set()).add(str(out.dtype))

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.LayerNorm, nn.Linear))]
    try:
        with autocast():
            logits = model(bits, mask)
            loss = loss_fn(logits, target)
    finally:
        for h in handles:
            h.remove()
    return {"layernorm_out": sorted(seen.get("LayerNorm", ())),
            "linear_out": sorted(seen.get("Linear", ())),
            "logits": str(logits.dtype), "loss": str(loss.dtype)}


def attention_kernels(step, device: torch.device) -> dict[str, int]:
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize(device)
    keys = ("attn", "attention", "flash", "aotriton", "softmax", "bmm", "efficient", "fmha", "sdp")
    names: dict[str, int] = {}
    for ev in prof.key_averages():
        if any(k in ev.key.lower() for k in keys):
            names[ev.key[:160]] = int(ev.count)
    return names


def run_bench(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    model = Bench().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-6,
                            weight_decay=0.01)
    n_params = sum(p.numel() for p in model.parameters())
    bf16 = args.precision == "bf16"

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16)

    def kernel_ctx():
        if args.sdpa_backend == "default":
            return _null()
        return sdpa_kernel([BACKENDS[args.sdpa_backend]])

    state = {"nonfinite_loss": 0, "nonfinite_grad": 0, "losses": []}

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.accum):
            bits, mask, target = random_batch(args.batch, device, gen)
            with kernel_ctx(), autocast():
                loss = loss_fn(model(bits, mask), target)
            (loss / args.accum).backward()
            total += loss.detach()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        state["last"] = (total / args.accum, norm, grads)

    def check() -> None:
        loss, norm, grads = state["last"]
        lv = float(loss)
        state["losses"].append(lv)
        if not math.isfinite(lv):
            state["nonfinite_loss"] += 1
        if not math.isfinite(float(norm)) or not all(bool(torch.isfinite(g).all()) for g in grads):
            state["nonfinite_grad"] += 1

    result: dict[str, Any] = {"config": {
        "batch": args.batch, "accum": args.accum, "windows_per_step": args.batch * args.accum,
        "precision": args.precision, "sdpa_backend": args.sdpa_backend, "steps": args.steps,
        "warmup": args.warmup, "device": args.device, "tokens": TOKENS, "d": D, "heads": HEADS,
        "layers": LAYERS, "mlp": MLP}, "params": n_params, **environment(device)}

    bits, mask, target = random_batch(2, device, gen)
    with kernel_ctx():
        result["float32_checks"] = float32_checks(model, bits, mask, target, autocast)
    del bits, mask, target

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.warmup):
        step()
        check()
    torch.cuda.synchronize(device)
    times = []
    for _ in range(args.steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        step()
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
        check()
    if args.profile:
        with kernel_ctx():
            result["attention_kernels"] = attention_kernels(step, device)

    mean = sum(times) / len(times)
    tokens_per_step = args.batch * args.accum * TOKENS
    ops_per_token = 6 * n_params + 12 * TOKENS * D * LAYERS   # training.md "Compute budget"
    result.update(
        peak_allocated_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
        peak_reserved_gib=round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
        step_time_mean_s=round(mean, 5),
        step_time_min_s=round(min(times), 5),
        step_time_max_s=round(max(times), 5),
        tokens_per_s=round(tokens_per_step / mean),
        s_per_64_windows=round(mean * 64 / (args.batch * args.accum), 5),
        hours_40k_steps_of_64=round(40_000 * mean * 64 / (args.batch * args.accum) / 3600, 2),
        ops_per_token=ops_per_token,
        effective_tflops=round(tokens_per_step / mean * ops_per_token / 1e12, 2),
        loss_first=state["losses"][0], loss_last=state["losses"][-1],
        nonfinite_loss_steps=state["nonfinite_loss"], nonfinite_grad_steps=state["nonfinite_grad"],
        loss_finite=state["nonfinite_loss"] == 0, grads_finite=state["nonfinite_grad"] == 0,
    )
    return result


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------- bare SDPA probe

def run_probe(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Force each SDPA backend on a B x 4 x 2048 x 64 problem; compare to the fp32 math path."""
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    b, hd = args.batch, D // HEADS
    q, k, v = (torch.randn(b, HEADS, TOKENS, hd, device=device) for _ in range(3))
    go = torch.randn(b, HEADS, TOKENS, hd, device=device)
    with sdpa_kernel([SDPBackend.MATH]):
        qr, kr, vr = (t.clone().requires_grad_() for t in (q, k, v))
        ref = F.scaled_dot_product_attention(qr, kr, vr)
        ref.backward(go)
    ref_grads = [qr.grad, kr.grad, vr.grad]
    same: dict[torch.dtype, tuple[torch.Tensor, list[torch.Tensor]]] = {}
    for dtype in (torch.float32, torch.bfloat16):   # math path on the same reduced-precision input
        with sdpa_kernel([SDPBackend.MATH]):
            qs, ks, vs = (t.to(dtype).clone().requires_grad_() for t in (q, k, v))
            o = F.scaled_dot_product_attention(qs, ks, vs)
            o.backward(go.to(dtype))
        same[dtype] = (o.detach().float(), [t.grad.float() for t in (qs, ks, vs)])
    score_bytes = {dt: b * HEADS * TOKENS * TOKENS * torch.tensor([], dtype=dt).element_size()
                   for dt in (torch.float32, torch.bfloat16)}
    rows = []
    for name in ["default", *BACKENDS]:
        for dtype in (torch.float32, torch.bfloat16):
            row: dict[str, Any] = {"backend": name, "dtype": str(dtype).split(".")[-1], "batch": b,
                                   "score_matrix_gib": round(score_bytes[dtype] / 2**30, 3)}
            qi, ki, vi = (t.to(dtype).clone().requires_grad_() for t in (q, k, v))
            ctx = _null() if name == "default" else sdpa_kernel([BACKENDS[name]])
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            try:
                with ctx:
                    out = F.scaled_dot_product_attention(qi, ki, vi)
                    torch.cuda.synchronize(device)
                    row["fwd_extra_gib"] = round((torch.cuda.max_memory_allocated(device) - base) / 2**30, 3)
                    out.backward(go.to(dtype))
                torch.cuda.synchronize(device)
                row["fwd_bwd_extra_gib"] = round((torch.cuda.max_memory_allocated(device) - base) / 2**30, 3)
                row["available"] = True
                row["out_max_abs_diff_vs_fp32_math"] = float((out.detach().float() - ref.detach()).abs().max())
                row["grad_max_abs_diff_vs_fp32_math"] = max(
                    float((t.grad.float() - r).abs().max()) for t, r in zip((qi, ki, vi), ref_grads))
                so, sg = same[dtype]
                row["out_max_abs_diff_vs_same_dtype_math"] = float((out.detach().float() - so).abs().max())
                row["grad_max_abs_diff_vs_same_dtype_math"] = max(
                    float((t.grad.float() - r).abs().max()) for t, r in zip((qi, ki, vi), sg))
                row["grads_finite"] = all(bool(torch.isfinite(t.grad).all()) for t in (qi, ki, vi))
                row["out_finite"] = bool(torch.isfinite(out.detach()).all())
            except torch.OutOfMemoryError as exc:
                row.update(available=None, oom=True, error=str(exc).splitlines()[0][:200])
            except RuntimeError as exc:
                row.update(available=False, error=" ".join(str(exc).split())[:300])
            rows.append(row)
            del qi, ki, vi
            out = None
    return rows


# --------------------------------------------------------------------------- main

def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="bench_encoder.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--batch", type=int, default=64, help="windows per micro-batch")
    p.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--steps", type=int, default=20, help="timed optimizer steps")
    p.add_argument("--warmup", type=int, default=5, help="untimed optimizer steps before timing")
    p.add_argument("--device", default="cuda")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sdpa-backend", choices=("default", *BACKENDS), default="default",
                   help="restrict scaled_dot_product_attention to one backend")
    p.add_argument("--profile", action="store_true", help="list attention-like GPU kernels of one step")
    p.add_argument("--sdpa-probe", action="store_true", help="bare SDPA backend probe instead of training")
    args = p.parse_args(argv)
    if args.batch < 1 or args.accum < 1 or args.steps < 1 or args.warmup < 0:
        p.error("--batch, --accum, --steps must be >= 1 and --warmup >= 0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        log("error: a CUDA/ROCm device is required (memory statistics come from torch.cuda)")
        return 2
    try:
        if args.sdpa_probe:
            for row in run_probe(args):
                print(json.dumps(row), flush=True)
        else:
            print(json.dumps(run_bench(args)), flush=True)
    except torch.OutOfMemoryError as exc:
        print(json.dumps({"oom": True, "batch": args.batch, "accum": args.accum,
                          "precision": args.precision, "sdpa_backend": args.sdpa_backend,
                          "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
                          "error": str(exc).splitlines()[0][:300]}), flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
