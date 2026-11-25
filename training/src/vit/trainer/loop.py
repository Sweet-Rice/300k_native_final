"""The parts of the training loop both stages share: exit codes, signal handling, the run log,
interval statistics kept on the device, the non-finite check, and the end-of-run handling."""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from typing import Any, Iterable

import torch

from vit.model import ViTEncoder
from vit.train import list_checkpoints, make_optimizer

from .config import describe_device, describe_optimizer, describe_speed

# Exit status of the trainer. 1 is left to Python (uncaught exception).
EXIT_OK = 0
EXIT_USAGE = 2        # bad arguments or inputs
EXIT_STOPPED = 3      # SIGINT / SIGTERM, after a checkpoint; --resume auto continues
EXIT_NONFINITE = 4    # loss or gradient norm not finite; no checkpoint written


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def build_optimizer(model: torch.nn.Module, args: argparse.Namespace):
    """AdamW, or Muon + AdamW, as the optimizer arguments say."""
    if args.optimizer == "adamw":
        return make_optimizer(model, args.lr)
    return make_optimizer(model, args.lr, kind="muon", muon_lr=args.muon_lr,
                          muon_momentum=args.muon_momentum, muon_weight_decay=args.muon_wd,
                          muon_lr_adjust=args.muon_lr_adjust, muon_qkv=args.muon_qkv)


def set_speed(model: ViTEncoder, args: argparse.Namespace) -> None:
    """Apply --attention and --compile to a model already on its device."""
    model.set_attention(args.attention)
    if args.compile:
        model.compile_encoder()


def print_header(args: argparse.Namespace, model: torch.nn.Module, *lines: str) -> None:
    """Startup header: device and size, then ``lines``, then optimizer and speed when not default."""
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{describe_device(args.device)}; precision {args.precision}; {n_params:,} parameters")
    for line in lines:
        print(line)
    if args.optimizer != "adamw":
        print(f"optimizer: {describe_optimizer(args)}")
    if args.attention != "mha" or args.compile:
        print(describe_speed(args))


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


class RunLog:
    """The JSON-lines log (``--log``, default OUT/log.jsonl, appended) and the run's clock;
    ``elapsed`` includes the time before a resume."""

    def __init__(self, args: argparse.Namespace, elapsed_before: float) -> None:
        path = args.log or args.out / "log.jsonl"
        args.out.mkdir(parents=True, exist_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a")
        self.elapsed_before = elapsed_before
        self.t_start = time.perf_counter()

    def elapsed(self) -> float:
        return self.elapsed_before + time.perf_counter() - self.t_start

    def record(self, rec: dict[str, Any]) -> None:
        self.file.write(json.dumps(rec) + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class Interval:
    """Sums over the steps since the last log line. They stay on the device and are read (one
    host sync) only at log steps; ``first_bad`` is the first step whose ``loss_key`` or gradient
    norm was not finite (-1: none). Throughput counts training time only: ``paused`` (evaluation
    and checkpoint time) is subtracted."""

    def __init__(self, keys: Iterable[str], loss_key: str, device: torch.device) -> None:
        zero = torch.zeros((), device=device)
        self.sums = {k: zero.clone() for k in keys}
        self.gmax = zero.clone()
        self.first_bad = torch.full((), -1, dtype=torch.long, device=device)
        self.loss_key = loss_key
        self.n, self.t0, self.paused = 0, time.perf_counter(), 0.0

    def add(self, res: dict[str, torch.Tensor], step: int) -> None:
        """Add one step's results; ``step`` is the number of steps done including this one."""
        for k in self.sums:
            self.sums[k] += res[k]
        self.gmax = torch.maximum(self.gmax, res["grad_norm"])
        bad = ~(torch.isfinite(res[self.loss_key]) & torch.isfinite(res["grad_norm"]))
        self.first_bad = torch.where(bad & (self.first_bad < 0), step, self.first_bad)
        self.n += 1

    def means(self) -> dict[str, float]:
        return {k: float(v) / self.n for k, v in self.sums.items()}

    def per_second(self, units_per_step: int) -> float:
        return self.n * units_per_step / (time.perf_counter() - self.t0 - self.paused)

    def reset(self) -> None:
        for k in self.sums:
            self.sums[k].zero_()
        self.gmax.zero_()
        self.n, self.t0, self.paused = 0, time.perf_counter(), 0.0


def due(args: argparse.Namespace, step: int, stop_at: int, stopper: Stopper) -> tuple[bool, bool, bool]:
    """(log, eval, checkpoint) due after ``step`` steps."""
    last = step == stop_at or bool(stopper.requested)
    return (step % args.log_every == 0 or last,
            step % args.eval_every == 0 or step == args.steps,
            step % args.ckpt_every == 0 or last)


def nonfinite(args: argparse.Namespace, run: RunLog, step: int, first_bad: int) -> int:
    """Log the non-finite stop and return its exit code."""
    kept = list_checkpoints(args.out)
    msg = (f"loss or gradient norm not finite at step {first_bad} (detected "
           f"at step {step}); stopping without a checkpoint. Last good checkpoint: "
           f"{kept[-1][1] if kept else 'none'}. Lower the peak rate, or check that "
           "softmax and the losses run in float32.")
    run.record({"event": "error", "step": step, "first_bad_step": first_bad, "message": msg})
    log(f"error: {msg}")
    return EXIT_NONFINITE


def lr_fields(lr: float | dict[str, float]) -> tuple[float, dict[str, float], str]:
    """(AdamW rate, extra log fields, extra text) of a step's rate(s)."""
    if isinstance(lr, dict):
        return lr["adamw"], {"lr_muon": lr["muon"]}, f"  lr_muon {lr['muon']:.2e}"
    return lr, {}, ""


def stopped(args: argparse.Namespace, run: RunLog, step: int, reason: str) -> int:
    run.record({"event": "stop", "step": step, "reason": reason})
    print(f"stopped by {reason} at step {step}; resume with --resume auto --out {args.out}", flush=True)
    return EXIT_STOPPED


def reached_stop_at(args: argparse.Namespace, step: int) -> bool:
    """True (and says so) when the loop ended at --stop-at before --steps."""
    if step < args.steps:
        print(f"stopped at step {step} as asked (--stop-at); resume with --resume auto --out {args.out}")
        return True
    return False

