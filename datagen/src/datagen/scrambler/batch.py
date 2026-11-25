"""Batch scrambling orchestration for RV32I/RV32IMC binaries.

Applies seed-deterministic bitfield scrambling across multiple RV32I/RV32IMC binaries
under a single scrambled ISA mapping (level 0 with little-endian instruction parcels,
or level 1 with seed-selected instruction parcel endianness; data remains little-endian).
Generates the evaluation lanes:
  - Blind lane: Scrambled binaries (out_dir/blind/<stem>.bin) for evaluation.
  - Hidden ground truth: Per-binary mappings (out_dir/truth/mappings/<stem>.json),
    batch manifest (out_dir/truth/manifest.json), and compiled SLEIGH language
    (out_dir/truth/sleigh/scrambled.sla) compiled once for the shared seed.

Exit code conventions:
  - 0: Successful batch scramble and SLEIGH compilation.
  - 1: SLEIGH compilation failure or external tool failure.
  - 2: Input/argument validation failure (missing input, negative seed,
       unsupported level/randomize, non-empty output directory, unset
       SLEIGH_COMPILER_PATH, no .bin files, duplicate stems, missing sidecars,
       bad code ranges).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Sequence

from .image import CodeMap, analyze_image, load_code_map, transform_image
from .layout import SUPPORTED_LEVELS
from .mapping import build_mapping, language_id, mapping_to_json, validate_request
from .sleigh import compile_sla, write_language
from .transform import parse_code_ranges

__all__ = ["scramble_batch", "main"]


def scramble_batch(
    inputs: Sequence[str | Path],
    seed: int,
    out_dir: str | Path,
    code_range_specs: Sequence[str | tuple[int, int]] | None = None,
    compiler: str | Path | None = None,
    *,
    level: int,
    randomize: bool = False,
) -> dict[str, Any]:
    """Scramble multiple RV32I/RV32IMC binaries under a shared scrambled ISA.

    Validates all inputs, parameters, and code ranges, and analyzes all binaries
    before creating any output directory or building the shared mapping. SLEIGH
    language specification is compiled once for the shared mapping.

    Args:
        inputs: Sequence of input file or directory paths. Directories contribute
            their non-recursive *.bin files sorted by name.
        seed: Non-negative integer seed defining the scrambled ISA.
        out_dir: Destination directory path; must either not exist or be empty.
        code_range_specs: Optional sequence of 'START:END' range strings or (start, end)
            integer pairs. If provided and non-empty, these ranges apply to every
            binary and sidecars are ignored. If None or empty, each binary requires
            a sidecar '<stem>.ranges.json' file.
        compiler: Optional path to the SLEIGH compiler executable (sleigh).
            If None, read from the SLEIGH_COMPILER_PATH environment variable.
        level: Scrambling level; one of ``layout.SUPPORTED_LEVELS``.
        randomize: Randomized geometry flag; see ``mapping.validate_request``.

    Returns:
        dict[str, Any]: Batch manifest dictionary describing the scrambled artifacts.

    Raises:
        FileNotFoundError: If an input path does not exist.
        ValueError: If seed is negative, the level/randomize request is unsupported, out_dir is
            non-empty, SLEIGH_COMPILER_PATH is unset, no .bin files are found,
            duplicate binary stems exist, a sidecar code map is missing or invalid,
            a code range is invalid, or an input file cannot be read.
        RuntimeError: If SLEIGH compilation fails.
    """
    if not inputs:
        raise ValueError("no .bin files found")

    for p_raw in inputs:
        p = Path(p_raw)
        if not p.exists():
            raise FileNotFoundError(f"{p} not found")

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

    raw_binaries: list[Path] = []
    for p_raw in inputs:
        p = Path(p_raw)
        if p.is_dir():
            dir_bins = sorted(
                [c for c in p.iterdir() if c.is_file() and c.name.endswith(".bin")],
                key=lambda c: c.name,
            )
            raw_binaries.extend(dir_bins)
        elif p.is_file():
            raw_binaries.append(p)

    if not raw_binaries:
        raise ValueError("no .bin files found")

    seen_resolved: set[Path] = set()
    deduped: list[Path] = []
    for p in raw_binaries:
        res = p.resolve()
        if res not in seen_resolved:
            seen_resolved.add(res)
            deduped.append(p)

    by_stem: dict[str, list[Path]] = {}
    for p in deduped:
        by_stem.setdefault(p.stem, []).append(p)

    for stem in sorted(by_stem.keys()):
        group = by_stem[stem]
        if len(group) > 1:
            paths_str = ", ".join(str(x) for x in group)
            raise ValueError(f"duplicate binary name '{stem}': {paths_str}")

    binaries = sorted(deduped, key=lambda p: p.stem)

    all_used_registers: set[int] = set()
    validated: list[tuple[Path, bytes, CodeMap, Any]] = []

    for bin_p in binaries:
        try:
            data = bin_p.read_bytes()
        except OSError as e:
            raise ValueError(f"could not read {bin_p}: {e}") from e

        if code_range_specs:
            ranges = parse_code_ranges(code_range_specs, len(data))
            cm = CodeMap(code_ranges=tuple(ranges))
        else:
            sidecar = bin_p.parent / f"{bin_p.stem}.ranges.json"
            if not sidecar.is_file():
                raise ValueError(
                    f"{bin_p}: no code map {sidecar} "
                    "(or pass --code-range to apply the same ranges to every input)"
                )
            cm = load_code_map(sidecar)

        analysis = analyze_image(data, cm, level=level)
        all_used_registers.update(analysis.used_registers)
        validated.append((bin_p, data, cm, analysis))

    used_registers = tuple(sorted(all_used_registers))
    mapping = build_mapping(
        seed,
        level=level,
        randomize=randomize,
        used_registers=used_registers,
    )

    out_p.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(dir=out_p.parent, prefix=f".{out_p.name}.staging-")
    )
    try:
        blind_dir = staging_dir / "blind"
        truth_dir = staging_dir / "truth"
        sleigh_dir = truth_dir / "sleigh"
        mappings_dir = truth_dir / "mappings"

        blind_dir.mkdir(parents=True, exist_ok=True)
        sleigh_dir.mkdir(parents=True, exist_ok=True)
        mappings_dir.mkdir(parents=True, exist_ok=True)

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

        manifest_binaries: list[dict[str, Any]] = []

        for bin_p, data, cm, analysis in validated:
            stem = bin_p.stem
            try:
                result = transform_image(data, mapping, cm, analysis=analysis)
            except ValueError as exc:
                raise ValueError(f"{bin_p}: {exc}") from exc

            scrambled_bin = blind_dir / f"{stem}.bin"
            scrambled_bin.write_bytes(result.data)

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
            (mappings_dir / f"{stem}.json").write_text(mapping_json, encoding="utf-8")

            manifest_binaries.append({
                "blind": f"blind/{stem}.bin",
                "code_ranges": [list(r) for r in result.code_ranges],
                "input": input_info,
                "mapping": f"truth/mappings/{stem}.json",
                "name": stem,
                "output": output_info,
                "source": str(bin_p),
            })

        manifest = {
            "binaries": manifest_binaries,
            "format": "ad-scrambler-batch/2",
            "language_id": language_id(mapping),
            "level": level,
            "randomize": randomize,
            "seed": seed,
        }

        manifest_json = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        (truth_dir / "manifest.json").write_text(manifest_json, encoding="utf-8")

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

    return manifest


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for batch scrambling RV32I/RV32IMC binaries.

    Args:
        argv: Optional command-line arguments list. If None, sys.argv[1:] is used.

    Returns:
        int: 0 on success, 1 on compiler failure, 2 on validation or usage error.
    """
    parser = argparse.ArgumentParser(
        prog="scramble-batch",
        description="Batch scramble RV32I/RV32IMC binaries.",
    )
    parser.add_argument(
        "INPUT",
        nargs="+",
        type=Path,
        help="Input RV32I/RV32IMC binary files or directories.",
    )
    parser.add_argument(
        "--seed",
        type=lambda v: int(v, 0),
        required=True,
        help="Non-negative integer seed determining the scrambled ISA.",
    )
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
        help="Randomize geometry using the corpus register union (requires complete relocation sidecars)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        metavar="DIR",
        help="Output destination directory; must not exist or must be empty.",
    )
    parser.add_argument(
        "--code-range",
        action="append",
        metavar="START:END",
        default=None,
        help=(
            "Byte range [START, END) of code to scramble, applied to every input binary. "
            "START and END must be aligned. Repeat for multiple ranges. "
            "Overrides sidecar <stem>.ranges.json maps."
        ),
    )
    args = parser.parse_args(argv)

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

    try:
        manifest = scramble_batch(
            inputs=args.INPUT,
            seed=args.seed,
            out_dir=args.out,
            code_range_specs=args.code_range,
            compiler=compiler_path,
            level=args.level,
            randomize=args.randomize,
        )
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1

    print(f"blind: {args.out / 'blind'}")
    print(f"truth: {args.out / 'truth'}")
    print(f"binaries: {len(manifest['binaries'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
