"""Entry point of the trainer (scripts/train_encoder.py).

Exit status: 0 finished (or reached --stop-at), 2 bad arguments or inputs, 3 stopped by
SIGINT/SIGTERM (after a checkpoint; --resume auto continues), 4 non-finite loss or gradient norm.
1 is Python's own status for an uncaught exception.
"""
from __future__ import annotations

from typing import Sequence

from .config import UsageError, parse_args
from .loop import EXIT_USAGE, log
from .stage_a import run_stage_a
from .stage_b import run_stage_b


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        return run_stage_a(args) if args.stage == "A" else run_stage_b(args)
    except UsageError as exc:
        log(f"error: {exc}")
        return EXIT_USAGE
