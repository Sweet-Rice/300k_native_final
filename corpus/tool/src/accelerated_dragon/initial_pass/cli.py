import argparse
import json
from pathlib import Path
import sys

from .survey import survey


def main() -> int:
    parser = argparse.ArgumentParser(description="Survey a binary with Ghidra SLEIGH.")
    parser.add_argument("BIN", type=Path)
    parser.add_argument("--base", type=lambda value: int(value, 0), default=0)
    parser.add_argument("--language", default="RISCV:LE:32:default")
    parser.add_argument("--out", type=Path, metavar="FILE")
    args = parser.parse_args()
    try:
        data = args.BIN.read_bytes()
    except FileNotFoundError:
        print(f"error: {args.BIN} not found", file=sys.stderr)
        return 2

    from .ghidra import GhidraDecoder

    result = survey(data, GhidraDecoder(args.language), args.base)
    text = json.dumps(result, indent=2) + "\n"
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_text(text, encoding="utf-8")
    return 0
