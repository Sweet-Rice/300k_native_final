"""Entry point: exit 0 done, 2 usage, 3 stopped by a signal after a checkpoint, 4 non-finite."""
from __future__ import annotations

import sys
from typing import Sequence

from .config import UsageError, parse_args
from .loop import EXIT_USAGE, log, run
from .provenance import stamp_run


def main(argv: Sequence[str] | None = None) -> int:
    try:
        argv = list(sys.argv[1:] if argv is None else argv)
        args = parse_args(argv)
        log(f"provenance: {stamp_run(args, argv)}")
        return run(args)
    except UsageError as exc:
        log(f"error: {exc}")
        return EXIT_USAGE
