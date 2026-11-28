"""A record of exactly what each start (or resume) of a run used, written into the run folder.

``<out>/provenance/<UTC time>.json``: the command line, the git commit with a list of uncommitted
files, the sha256 of each dataset's dataset.json, and the Python and torch versions.
``<out>/provenance/<UTC time>.diff``: ``git diff HEAD`` at that moment, so a run started from
uncommitted code can be rebuilt (apply the diff to the recorded commit).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parents[4]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                              timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def stamp_run(args: Any, argv: Sequence[str]) -> Path:
    import torch
    stamp_dir = Path(args.out) / "provenance"
    stamp_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    diff = _git("diff", "HEAD", "--binary")
    datasets = [Path(d) for d in getattr(args, "datasets", [])]
    if getattr(args, "eval_data", None) is not None:
        datasets.append(Path(args.eval_data))
    record = {
        "time_utc": now,
        "argv": [sys.executable, *sys.argv[:1], *argv],
        "git": {"commit": _git("rev-parse", "HEAD").strip(),
                "uncommitted": [l for l in _git("status", "--porcelain", "--untracked-files=no").splitlines()],
                "diff_file": f"{now}.diff" if diff else None},
        "datasets": {str(d): _sha256(d / "dataset.json") for d in datasets},
        "python": platform.python_version(), "torch": torch.__version__, "host": platform.node(),
    }
    (stamp_dir / f"{now}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if diff:
        (stamp_dir / f"{now}.diff").write_text(diff, encoding="utf-8")
    return stamp_dir / f"{now}.json"
