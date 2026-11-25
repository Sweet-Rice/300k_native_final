"""RV32I/RV32IMC binary disassembler using Ghidra SLEIGH language specifications.

Provides CLI command `sleigh-disasm` and programmatic function `disassemble`
to decode raw binaries using a SLEIGH language directory (.ldefs/.sla).

Features:
  - Variable-length instruction disassembly with Ghidra's SLEIGH engine (16-bit, 32-bit, etc.).
  - Ground-truth evaluation: decodes scrambled binaries using generated truth SLEIGH specs.
  - Code/data gap handling: with --mapping, only designated code ranges are disassembled,
    and intervening byte intervals are formatted as '; data 0xS-0xE (N bytes)'.
  - Optional P-code tracing: --pcode outputs indented P-code operations per instruction.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

from .ghidra_lang import Decoder, extract_language_id, load_language, start_ghidra
from .unscramble import load_mapping_ranges

__all__ = ["disassemble", "main"]


def _get_pcode_lines(instruction: Any) -> list[str]:
    """Extract formatted P-code operation lines from a decoded PseudoInstruction."""
    try:
        pcode_ops = list(instruction.getPcode())
    except Exception:
        pcode_ops = list(
            instruction.getPrototype().getPcode(
                instruction.getInstructionContext(), None
            )
        )
    return [f"    {str(op)}" for op in pcode_ops]


def disassemble(
    bin_path: str | Path,
    language_dir: str | Path,
    mapping_path: str | Path | None = None,
    base: int | None = None,
    pcode: bool = False,
) -> list[str]:
    """Disassemble an RV32 binary using a SLEIGH language specification.

    Args:
        bin_path: Path to the binary file to disassemble.
        language_dir: Path to directory containing the SLEIGH language (.ldefs and .sla).
        mapping_path: Optional path to scramble mapping JSON defining code_ranges.
        base: Base memory address for instructions and data gaps (default: None, using image.base_address from the mapping or 0).
        pcode: If True, include indented P-code operation lines after each instruction.

    Returns:
        List of formatted output lines.

    Raises:
        FileNotFoundError: If bin_path, language_dir, or mapping_path does not exist.
        ValueError: If language_dir is invalid, sla is missing/stale, or GHIDRA_INSTALL_DIR unset.
    """
    bin_file = Path(bin_path)
    if not bin_file.is_file():
        raise FileNotFoundError(f"{bin_file} not found")

    lang_dir = Path(language_dir)
    if not lang_dir.exists():
        raise FileNotFoundError(f"{lang_dir} not found")
    if not lang_dir.is_dir():
        raise ValueError(f"{lang_dir} is not a directory")

    ldefs_files = sorted(lang_dir.glob("*.ldefs"))
    if not ldefs_files:
        raise ValueError(f"no .ldefs file found in {lang_dir}")
    if len(ldefs_files) > 1:
        raise ValueError(f"multiple .ldefs files found in {lang_dir}")
    ldefs_file = ldefs_files[0]

    # Validate SLA existence and freshness relative to .slaspec
    sla_name = None
    tree = ET.parse(ldefs_file)
    root = tree.getroot()
    for elem in root.iter("language"):
        if "slafile" in elem.attrib:
            sla_name = elem.attrib["slafile"]
            break
    if not sla_name:
        sla_name = ldefs_file.with_suffix(".sla").name
    sla_path = lang_dir / sla_name
    slaspec_path = sla_path.with_suffix(".slaspec")
    if not sla_path.is_file() or (
        slaspec_path.is_file() and sla_path.stat().st_mtime < slaspec_path.stat().st_mtime
    ):
        raise ValueError(f"{sla_path} is missing or older than {slaspec_path}; recompile")

    raw_bytes = bin_file.read_bytes()
    file_size = len(raw_bytes)

    code_ranges: list[tuple[int, int]] | None = None
    mapping_data: dict[str, Any] | None = None
    if mapping_path is not None:
        mapping_data, code_ranges = load_mapping_ranges(mapping_path, file_size)

    if base is None:
        if mapping_data is not None:
            base_addr = mapping_data["image"].get("base_address", 0)
        else:
            base_addr = 0
    else:
        base_addr = base

    ghidra_env = os.environ.get("GHIDRA_INSTALL_DIR")
    if not ghidra_env:
        raise ValueError("GHIDRA_INSTALL_DIR is not set; run: set -a; . ./.env; set +a")

    start_ghidra()
    lang = load_language(ldefs_file)
    decoder = Decoder(lang)

    lines: list[str] = []

    def _disasm_range(start: int, end: int) -> None:
        offset = start
        while offset < end:
            addr = base_addr + offset
            window_len = min(8, end - offset)
            window = raw_bytes[offset : offset + window_len]
            ins = decoder.decode(addr, window) if window_len >= 2 else None
            if ins is not None:
                ins_len = int(ins.getLength())
                if 2 <= ins_len <= window_len and ins_len % 2 == 0:
                    consumed = raw_bytes[offset : offset + ins_len]
                    lines.append(f"{addr:08x}: {consumed.hex()}  {str(ins)}")
                    if pcode:
                        lines.extend(_get_pcode_lines(ins))
                    offset += ins_len
                    continue

            step = 2 if (end - offset) >= 2 else 1
            consumed = raw_bytes[offset : offset + step]
            lines.append(f"{addr:08x}: {consumed.hex()}  (bad)")
            offset += step

    if code_ranges is not None:
        cursor = 0
        for start, end in code_ranges:
            if start > cursor:
                gap_len = start - cursor
                s_addr = base_addr + cursor
                e_addr = base_addr + start
                lines.append(f"; data 0x{s_addr:x}-0x{e_addr:x} ({gap_len} bytes)")

            _disasm_range(start, end)
            cursor = max(cursor, end)

        if cursor < file_size:
            gap_len = file_size - cursor
            s_addr = base_addr + cursor
            e_addr = base_addr + file_size
            lines.append(f"; data 0x{s_addr:x}-0x{e_addr:x} ({gap_len} bytes)")
    else:
        _disasm_range(0, file_size)

    return lines


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for sleigh-disasm."""
    parser = argparse.ArgumentParser(
        prog="sleigh-disasm",
        description="Disassemble RV32I binary using a SLEIGH language specification.",
    )
    parser.add_argument("BIN", type=Path, help="Binary file to disassemble")
    parser.add_argument(
        "--language",
        type=Path,
        required=True,
        metavar="DIR",
        help="Directory containing the SLEIGH language (.ldefs and .sla)",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        metavar="MAPPING_JSON",
        help="Optional scramble mapping JSON for code range filtering",
    )
    parser.add_argument(
        "--base",
        type=lambda v: int(v, 0),
        default=None,
        metavar="ADDR",
        help="Base memory address (default: None; uses mapping image.base_address, or 0)",
    )
    parser.add_argument(
        "--pcode",
        action="store_true",
        help="Print P-code operations after each decoded instruction",
    )
    args = parser.parse_args(argv)

    if not args.BIN.is_file():
        print(f"error: {args.BIN} not found", file=sys.stderr)
        return 2
    if not args.language.exists():
        print(f"error: {args.language} not found", file=sys.stderr)
        return 2

    if not args.language.is_dir():
        print(f"error: {args.language} is not a directory", file=sys.stderr)
        return 2

    ldefs_files = sorted(args.language.glob("*.ldefs"))
    if not ldefs_files:
        print(f"error: no .ldefs file found in {args.language}", file=sys.stderr)
        return 2
    if len(ldefs_files) > 1:
        print(f"error: multiple .ldefs files found in {args.language}", file=sys.stderr)
        return 2

    sla_name = None
    try:
        tree = ET.parse(ldefs_files[0])
        root = tree.getroot()
        for elem in root.iter("language"):
            if "slafile" in elem.attrib:
                sla_name = elem.attrib["slafile"]
                break
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if not sla_name:
        sla_name = ldefs_files[0].with_suffix(".sla").name
    sla_path = args.language / sla_name
    slaspec_path = sla_path.with_suffix(".slaspec")
    if not sla_path.is_file() or (
        slaspec_path.is_file() and sla_path.stat().st_mtime < slaspec_path.stat().st_mtime
    ):
        print(f"error: {sla_path} is missing or older than {slaspec_path}; recompile", file=sys.stderr)
        return 2

    if args.mapping is not None:
        if not args.mapping.is_file():
            print(f"error: {args.mapping} not found", file=sys.stderr)
            return 2
        try:
            file_size = args.BIN.stat().st_size
            load_mapping_ranges(args.mapping, file_size)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    if not os.environ.get("GHIDRA_INSTALL_DIR"):
        print(
            "error: GHIDRA_INSTALL_DIR is not set; run: set -a; . ./.env; set +a",
            file=sys.stderr,
        )
        return 2

    try:
        lines = disassemble(
            args.BIN,
            args.language,
            mapping_path=args.mapping,
            base=args.base,
            pcode=args.pcode,
        )
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
