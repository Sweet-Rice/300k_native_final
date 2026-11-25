"""Unscramble an RV32I/RV32IMC binary using its ground-truth mapping file.

Provides the CLI command and programmatic interfaces `unscramble_file` and
`load_mapping_ranges` to validate mapping code ranges, invert bitfield transformations
recorded in an 'ad-scrambler-mapping/2' mapping file, restore original binary bytes,
and verify checksum integrity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from .image import restore_image
from .mapping import Mapping, mapping_from_json
from .transform import parse_code_ranges

__all__ = ["load_mapping_ranges", "unscramble_file", "main"]


def _load_mapping(
    mapping_path: str | Path,
    size: int,
) -> tuple[dict[str, Any], list[tuple[int, int]], Mapping]:
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("size must be a non-negative integer")

    mapping_p = Path(mapping_path)
    if not mapping_p.is_file():
        raise FileNotFoundError(f"{mapping_p} not found")

    try:
        content = mapping_p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{mapping_p}: invalid encoding: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"{mapping_p}: could not read file: {exc}") from exc

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{mapping_p}: Malformed mapping JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{mapping_p}: invalid mapping: expected a JSON object")

    if data.get("format") != "ad-scrambler-mapping/2":
        raise ValueError(f"{mapping_p}: Unsupported format: {data.get('format')!r}")

    try:
        mapping = mapping_from_json(content)
    except ValueError as exc:
        raise ValueError(f"{mapping_p}: {exc}") from exc

    if data["output"]["size"] != size:
        raise ValueError(
            f"{mapping_p}: mapping output size {data['output']['size']} "
            f"does not match binary size {size}"
        )

    try:
        code_ranges = parse_code_ranges(data["code_ranges"], size)
    except ValueError as exc:
        raise ValueError(f"{mapping_p}: {exc}") from exc

    return data, code_ranges, mapping


def load_mapping_ranges(
    mapping_path: str | Path,
    size: int,
) -> tuple[dict[str, Any], list[tuple[int, int]]]:
    """Load, parse, and validate code ranges from an ad-scrambler-mapping/2 JSON file.

    Validates that:
    - The mapping file exists and is encoded in valid UTF-8.
    - The JSON contains an object with format 'ad-scrambler-mapping/2'.
    - All schema and structural invariants are validated via mapping_from_json.
    - 'code_ranges' is a list of [START, END] ranges that parse and satisfy
      alignment, ordering, bounds (within size), and disjointness constraints.

    Args:
        mapping_path: Path to the mapping.json ground-truth file.
        size: Total size in bytes of the scrambled binary file.

    Returns:
        tuple[dict[str, Any], list[tuple[int, int]]]: A 2-tuple of:
            - data: Parsed mapping JSON object dictionary.
            - code_ranges: Validated list of (start, end) byte-offset tuples.

    Raises:
        FileNotFoundError: If mapping_path does not exist or is not a file.
        ValueError: If JSON is malformed, format is unsupported, required fields are
            missing or invalid, or code ranges violate validation rules.
    """
    data, code_ranges, _ = _load_mapping(mapping_path, size)
    return data, code_ranges


def unscramble_file(
    scrambled_path: str | Path,
    mapping_path: str | Path,
    out_path: str | Path,
) -> dict[str, Any]:
    """Invert scrambling on a binary using its ground-truth mapping.

    Loads the scramble mapping and code ranges, validates the scrambled file's
    SHA-256 and size against the mapping's output metadata, reverses the scrambled
    image transformation using restore_image, verifies the restored binary matches
    the mapping's input metadata, and writes the restored binary to out_path using
    exclusive creation.

    Args:
        scrambled_path: Path to the scrambled input binary.
        mapping_path: Path to the mapping.json file.
        out_path: Destination path for the restored binary; must not already exist.

    Returns:
        Summary dict containing:
            - "restored": String path of the written binary.
            - "sha256": SHA-256 hex digest of the restored binary.
            - "size": Size in bytes of the restored binary.
            - "code_ranges": List of [start, end] integer byte ranges unscrambled.

    Raises:
        FileNotFoundError: If scrambled_path or mapping_path does not exist.
        ValueError: If out_path already exists, the mapping format is invalid,
            or the scrambled binary fails the output integrity check.
        RuntimeError: If the restored binary fails the input integrity check.
    """
    scrambled_p = Path(scrambled_path)
    if not scrambled_p.is_file():
        raise FileNotFoundError(f"{scrambled_p} not found")

    mapping_p = Path(mapping_path)
    if not mapping_p.is_file():
        raise FileNotFoundError(f"{mapping_p} not found")

    out_p = Path(out_path)
    if os.path.lexists(out_p):
        raise ValueError(f"{out_p} already exists")

    scrambled_bytes = scrambled_p.read_bytes()

    raw_data, code_ranges, mapping = _load_mapping(mapping_p, len(scrambled_bytes))

    output_info = raw_data["output"]
    expected_output_hash = output_info["sha256"]
    expected_output_size = output_info["size"]
    actual_output_hash = hashlib.sha256(scrambled_bytes).hexdigest()
    actual_output_size = len(scrambled_bytes)

    if actual_output_hash != expected_output_hash or actual_output_size != expected_output_size:
        raise ValueError(
            f"{scrambled_p} does not match the mapping's output hash "
            f"(expected {expected_output_hash}, got {actual_output_hash})"
        )

    try:
        restored_bytes = restore_image(scrambled_bytes, mapping, raw_data["image"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"failed to restore image: {exc}") from exc

    input_info = raw_data["input"]
    expected_input_hash = input_info["sha256"]
    expected_input_size = input_info["size"]
    actual_input_hash = hashlib.sha256(restored_bytes).hexdigest()
    actual_input_size = len(restored_bytes)

    if actual_input_hash != expected_input_hash or actual_input_size != expected_input_size:
        raise RuntimeError(
            f"restored binary hash mismatch "
            f"(expected {expected_input_hash}, got {actual_input_hash})"
        )

    try:
        out_p.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"cannot create directory {out_p.parent}: {exc}") from exc

    try:
        with open(out_p, "xb") as f:
            f.write(restored_bytes)
    except FileExistsError as exc:
        raise ValueError(f"{out_p} already exists") from exc
    except OSError as exc:
        if os.path.lexists(out_p):
            try:
                out_p.unlink()
            except OSError:
                pass
        raise ValueError(f"failed to write {out_p}: {exc}") from exc

    return {
        "restored": str(out_p),
        "sha256": actual_input_hash,
        "size": actual_input_size,
        "code_ranges": [[s, e] for s, e in code_ranges],
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line interface for unscrambling an RV32I/RV32IMC binary.

    Args:
        argv: Command-line arguments. Defaults to sys.argv[1:].

    Returns:
        Exit code: 0 on success, 1 on consistency check failure, 2 on usage or validation errors.
    """
    parser = argparse.ArgumentParser(
        description="Unscramble an RV32I/RV32IMC binary using its ground-truth mapping."
    )
    parser.add_argument("SCRAMBLED", type=Path, help="Path to scrambled binary (.bin)")
    parser.add_argument(
        "--mapping",
        type=Path,
        required=True,
        metavar="MAPPING_JSON",
        help="Path to mapping.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        metavar="FILE",
        help="Destination path for restored binary",
    )
    args = parser.parse_args(argv)

    try:
        res = unscramble_file(args.SCRAMBLED, args.mapping, args.out)
    except (FileNotFoundError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(f"restored: {res['restored']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
