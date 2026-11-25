"""Command-line interface and orchestration for the RV32I/RV32IMC binary scrambler.

Provides the CLI command `scramble` and programmatic function `scramble_file`
producing the two evaluation lanes from an RV32I/RV32IMC binary and seed:
  - Blind lane: Scrambled binary (out_dir/blind/scrambled.bin) given to agents.
  - Hidden ground truth: Mapping file (out_dir/truth/mapping.json) and compiled
    SLEIGH language (out_dir/truth/sleigh/scrambled.sla) for exact evaluation.

Exit code conventions:
  - 0: Successful scramble and SLEIGH compilation.
  - 1: SLEIGH compilation failure or execution error.
  - 2: Input/argument validation failure (missing binary, negative seed,
       unsupported level/randomize, non-empty output directory, unset
       SLEIGH_COMPILER_PATH, code map errors, bad code range).
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Sequence

from .image import CodeMap, analyze_image, load_code_map as _load_code_map, transform_image
from .layout import SUPPORTED_LEVELS
from .mapping import build_mapping, mapping_to_json, validate_request
from .sleigh import compile_sla, write_language
from .transform import parse_code_ranges

__all__ = ["scramble_file", "main"]


def scramble_file(
    bin_path: str | Path,
    seed: int,
    out_dir: str | Path,
    code_range_specs: Sequence[str | tuple[int, int]] | None = None,
    compiler: str | Path | None = None,
    *,
    level: int,
    randomize: bool = False,
    code_map: CodeMap | None = None,
) -> dict:
    """Scramble an RV32I/RV32IMC binary file and write blind and truth artifacts.

    Encodes code within the supplied ranges, leaving bytes outside all ranges unchanged.
    Level 1 selects the instruction-parcel byte order (little or big) from the seed;
    level 2 adds a seed-selected global block permutation of field positions per
    instruction length; level 3 then moves unpinned fields independently per format.
    Data remains little-endian.
    Validates and analyzes the input image first, stages all outputs in a temporary
    sibling directory, compiles SLEIGH once, and atomically publishes to out_dir
    only after all steps succeed.

    Directory layout created under out_dir:
      out_dir/
        blind/
          scrambled.bin       # Scrambled binary (evaluation target)
        truth/
          mapping.json        # Mapping schema ad-scrambler-mapping/2
          sleigh/
            scrambled.slaspec # Generated SLEIGH specification
            scrambled.ldefs   # Language definition metadata
            scrambled.pspec   # Processor specification (PC register)
            scrambled.cspec   # Compiler prototype specification
            scrambled.sla     # Compiled SLEIGH binary language

    Args:
        bin_path: Path to the raw RV32I/RV32IMC input binary (.bin).
        seed: Non-negative integer seed determining the scrambled ISA.
        out_dir: Destination directory path; must either not exist or be empty.
        code_range_specs: Optional sequence of 'START:END' strings or (start, end)
            integer pairs. Exactly one of code_range_specs or code_map must be provided.
        compiler: Optional path to the SLEIGH compiler executable (sleigh).
            If None, read from the SLEIGH_COMPILER_PATH environment variable.
        level: Scrambling level; one of ``layout.SUPPORTED_LEVELS``.
        randomize: Randomized geometry flag; see ``mapping.validate_request``.
        code_map: Optional CodeMap object specifying code ranges and metadata.
            Exactly one of code_range_specs or code_map must be provided.

    Returns:
        dict: Summary containing paths and metadata:
            - "blind": String path to scrambled.bin.
            - "truth": String path to truth/ directory.
            - "seed": Seed integer used.
            - "code_ranges": List of [start, end] integer byte ranges scrambled.
            - "input": Dict with "sha256" and "size" of the input binary.
            - "output": Dict with "sha256" and "size" of the scrambled binary.

    Raises:
        FileNotFoundError: If bin_path does not exist or is not a file.
        ValueError: If seed is negative, the level/randomize request is unsupported, out_dir is
            non-empty, SLEIGH_COMPILER_PATH is unset, range source is invalid or
            unaligned, or analysis/transformation fails.
        RuntimeError: If SLEIGH compilation fails.
    """
    bin_p = Path(bin_path)
    if not bin_p.is_file():
        raise FileNotFoundError(f"{bin_p} not found")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    validate_request(level, randomize)

    out_p = Path(out_dir)
    if out_p.exists() and (not out_p.is_dir() or any(out_p.iterdir())):
        raise ValueError(f"{out_p} is not empty")

    if compiler is None:
        compiler_env = os.environ.get("SLEIGH_COMPILER_PATH")
        if not compiler_env:
            raise ValueError(
                "SLEIGH_COMPILER_PATH is not set; run: set -a; . ./.env; set +a"
            )
        compiler_path = Path(compiler_env)
    else:
        compiler_path = Path(compiler)

    if code_range_specs is not None and code_map is not None:
        raise ValueError("cannot specify both code_range_specs and code_map")
    if code_range_specs is None and code_map is None:
        raise ValueError("exactly one of code_range_specs or code_map is required")

    try:
        data = bin_p.read_bytes()
    except OSError as e:
        raise ValueError(f"could not read {bin_p}: {e}") from e

    if code_range_specs is not None:
        parsed_ranges = parse_code_ranges(code_range_specs, len(data))
        cm = CodeMap(code_ranges=tuple(parsed_ranges))
    else:
        if not isinstance(code_map, CodeMap):
            raise ValueError("code_map must be an instance of CodeMap")
        cm = code_map

    analysis = analyze_image(data, cm, level=level)
    mapping = build_mapping(
        seed,
        level=level,
        randomize=randomize,
        used_registers=analysis.used_registers,
    )
    try:
        result = transform_image(data, mapping, cm, analysis=analysis)
    except ValueError as exc:
        raise ValueError(f"{bin_p}: {exc}") from exc
    input_info = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }
    output_info = {
        "sha256": hashlib.sha256(result.data).hexdigest(),
        "size": len(result.data),
    }

    mapping_json = mapping_to_json(
        mapping,
        input_info=input_info,
        output_info=output_info,
        code_ranges=result.code_ranges,
        input_code_ranges=result.input_code_ranges,
        image=result.image,
    )

    out_p.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(dir=out_p.parent, prefix=f".{out_p.name}.staging-")
    )
    try:
        blind_dir = staging_dir / "blind"
        truth_dir = staging_dir / "truth"
        sleigh_dir = truth_dir / "sleigh"

        blind_dir.mkdir(parents=True, exist_ok=True)
        sleigh_dir.mkdir(parents=True, exist_ok=True)

        scrambled_bin = blind_dir / "scrambled.bin"
        scrambled_bin.write_bytes(result.data)

        (truth_dir / "mapping.json").write_text(mapping_json, encoding="utf-8")

        write_language(mapping, sleigh_dir)
        slaspec_path = sleigh_dir / "scrambled.slaspec"
        sla_path = sleigh_dir / "scrambled.sla"
        try:
            compile_sla(slaspec_path, sla_path, compiler_path)
        except OSError as e:
            raise RuntimeError(
                f"SLEIGH compile failed to execute compiler '{compiler_path}': {e}"
            ) from e

        if not sla_path.is_file() or sla_path.stat().st_size == 0:
            raise RuntimeError(
                f"SLEIGH compile did not produce a nonempty language file: {sla_path}"
            )

        if out_p.exists() and (not out_p.is_dir() or any(out_p.iterdir())):
            raise ValueError(f"{out_p} is not empty")
        try:
            os.replace(staging_dir, out_p)
        except OSError as exc:
            if out_p.exists() and (not out_p.is_dir() or any(out_p.iterdir())):
                raise ValueError(f"{out_p} is not empty") from exc
            raise
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return {
        "blind": str(out_p / "blind" / "scrambled.bin"),
        "truth": str(out_p / "truth"),
        "seed": seed,
        "code_ranges": [list(r) for r in result.code_ranges],
        "input": input_info,
        "output": output_info,
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for the RV32I/RV32IMC binary scrambler.

    Check order and exit codes:
      1. Missing BIN: Prints "error: {BIN} not found" to stderr -> exit 2.
      2. Negative seed: Prints "error: seed must be a non-negative integer" -> exit 2.
      3. Invalid level/randomize combination: Prints the request error -> exit 2.
      4. Non-empty output dir: Prints "error: {DIR} is not empty" -> exit 2.
      5. SLEIGH_COMPILER_PATH unset: Prints missing-compiler error -> exit 2.
      6. Code map load errors or bad code ranges: Prints "error: {msg}" -> exit 2.
      7. SLEIGH compile failure: Prints compiler error output -> exit 1.
      8. Success: Prints "blind: ..." and "truth: ..." to stdout -> exit 0.

    Args:
        argv: Command-line arguments. If None, sys.argv[1:] is used.

    Returns:
        int: Process exit status code (0 for success, 1 or 2 for errors).
    """
    parser = argparse.ArgumentParser(description="Scramble RV32I/RV32IMC binary.")
    parser.add_argument("BIN", type=Path)
    parser.add_argument("--seed", type=lambda v: int(v, 0), required=True)
    parser.add_argument(
        "--level",
        type=int,
        required=True,
        choices=list(SUPPORTED_LEVELS),
        help=(
            "Scrambling level (0 for baseline LE parcels, 1 for seed-selected parcel endianness, "
            "2 for globally moved fields, 3 for format-specific positions, 4 for scattered bits)"
        ),
    )
    parser.add_argument(
        "--randomize",
        action="store_true",
        default=False,
        help="Randomize register count, widths and instruction lengths (requires complete relocation sidecar)",
    )
    parser.add_argument("--out", type=Path, required=True, metavar="DIR")
    code_group = parser.add_mutually_exclusive_group(required=True)
    code_group.add_argument(
        "--code-range",
        action="append",
        metavar="START:END",
        help=(
            "Byte range [START, END) of code to scramble; START and END must be aligned."
            " Repeat for multiple ranges, or use --code-map instead."
        ),
    )
    code_group.add_argument(
        "--code-map",
        type=Path,
        metavar="FILE",
        help=(
            'JSON file with the binary\'s code ranges: {"code_ranges": ["START:END", ...]}.'
            " Same rules as --code-range. Use instead of --code-range."
        ),
    )
    args = parser.parse_args(argv)

    if not args.BIN.is_file():
        print(f"error: {args.BIN} not found", file=sys.stderr)
        return 2

    if args.seed < 0:
        print("error: seed must be a non-negative integer", file=sys.stderr)
        return 2

    try:
        validate_request(args.level, args.randomize)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        print(f"error: {args.out} is not empty", file=sys.stderr)
        return 2

    compiler_env = os.environ.get("SLEIGH_COMPILER_PATH")
    if not compiler_env:
        print(
            "error: SLEIGH_COMPILER_PATH is not set; run: set -a; . ./.env; set +a",
            file=sys.stderr,
        )
        return 2
    compiler_path = Path(compiler_env)

    if args.code_map is not None:
        try:
            cm = _load_code_map(args.code_map)
        except (ValueError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        code_range_specs = None
        code_map = cm
    else:
        code_range_specs = args.code_range
        code_map = None

    try:
        res = scramble_file(
            args.BIN,
            args.seed,
            args.out,
            code_range_specs=code_range_specs,
            compiler=compiler_path,
            level=args.level,
            randomize=args.randomize,
            code_map=code_map,
        )
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1

    print(f"blind: {res['blind']}")
    print(f"truth: {res['truth']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
