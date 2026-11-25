"""Source analysis and reversible flat-image transforms.

Ordinary modes retain offsets and copy data verbatim. Randomized modes validate
the complete /2 sidecar against source bytes, rebuild aligned sections, repair
references with final addresses, and retain only overwritten fields for inversion.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import backend
from .layout import resolve_policy
from .relocations import normalize_extras, records

if TYPE_CHECKING:
    from .isa import DecodedInstruction
    from .mapping import Mapping

__all__ = [
    "CodeMap",
    "ImageAnalysis",
    "ImageResult",
    "load_code_map",
    "analyze_image",
    "transform_image",
    "restore_image",
    "validate_image_metadata",
]


@dataclass(frozen=True)
class CodeMap:
    """Specification of code boundaries, base address, and optional relocations/sections."""

    code_ranges: tuple[tuple[int, int], ...]
    base_address: int = 0
    relocations: tuple[dict[str, Any], ...] = ()
    sections: tuple[dict[str, Any], ...] = ()
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.code_ranges, (list, tuple)) or not self.code_ranges:
            raise ValueError("at least one code range is required")
        # Normalize code_ranges
        normalized_ranges: list[tuple[int, int]] = []
        for idx, r in enumerate(self.code_ranges):
            if isinstance(r, (list, tuple)) and len(r) == 2:
                s, e = r[0], r[1]
                if isinstance(s, bool) or isinstance(e, bool):
                    raise ValueError(f"code_ranges[{idx}] bounds cannot be boolean")
                if not isinstance(s, int) or not isinstance(e, int):
                    raise ValueError(f"code_ranges[{idx}] bounds must be integers")
                if s < 0 or e < 0:
                    raise ValueError(f"code_ranges[{idx}] bounds must be non-negative: ({s}, {e})")
                if s % 2 != 0 or e % 2 != 0:
                    raise ValueError(f"code_ranges[{idx}] bounds must be 2-byte aligned: ({s}, {e})")
                if s >= e:
                    raise ValueError(f"code_ranges[{idx}] START must be less than END: ({s}, {e})")
                normalized_ranges.append((s, e))
            else:
                raise ValueError(f"code_ranges[{idx}] must be a pair of [START, END]: {r!r}")

        # Check disjointness
        normalized_ranges.sort(key=lambda item: (item[0], item[1]))
        for i in range(len(normalized_ranges) - 1):
            if normalized_ranges[i][1] > normalized_ranges[i + 1][0]:
                raise ValueError(
                    f"Overlapping code ranges: {normalized_ranges[i]} and {normalized_ranges[i + 1]}"
                )

        object.__setattr__(self, "code_ranges", tuple(normalized_ranges))

        # Normalize base_address
        base = self.base_address
        if isinstance(base, bool):
            raise ValueError("base_address cannot be boolean")
        if isinstance(base, str):
            try:
                base = int(base.strip(), 0)
            except ValueError as exc:
                raise ValueError(f"invalid base_address string: {base!r}") from exc
        elif not isinstance(base, int):
            raise ValueError(f"base_address must be an integer, got {type(base).__name__}")
        if base < 0:
            raise ValueError(f"base_address must be non-negative, got {base}")
        object.__setattr__(self, "base_address", base)

        object.__setattr__(self, "relocations", records(
            self.relocations, "relocations", ("offset", "target", "hi", "lo", "origin")
        ))
        object.__setattr__(self, "sections", records(
            self.sections, "sections", ("start", "end", "alignment")
        ))
        object.__setattr__(self, "extras", normalize_extras(self.extras))


def load_code_map(path: str | Path) -> CodeMap:
    """Load a CodeMap specification from a JSON sidecar file.

    Accepts 'START:END' strings or pairs of non-boolean integers/base-0 strings in
    'code_ranges'. Floats and other coercible values are rejected. Known numeric
    fields (such as 'base_address') are parsed; unrelated keys are stored in extras.

    Args:
        path: Path to the JSON code map file.

    Returns:
        CodeMap: Validated code map record.

    Raises:
        ValueError: If the file is missing, invalid JSON, or fails structure/numeric validation.
    """
    map_path = Path(path)
    if not map_path.exists():
        raise ValueError(f"{path} not found")
    if not map_path.is_file():
        raise ValueError(f"{path} is not a file")

    try:
        content = map_path.read_text(encoding="utf-8")
    except UnicodeError as exc:
        raise ValueError(f"{path}: invalid JSON: not valid UTF-8") from exc
    except OSError as exc:
        raise ValueError(f"could not read {path}: {exc}") from exc

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc.msg}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a JSON object")

    if "code_ranges" not in data:
        raise ValueError(f"{path}: missing 'code_ranges' key")
    if data.get("relocation_format") == "ad-relocations/2":
        required = {
            "base_address", "relocations", "sections", "relocations_complete",
            "image_sha256", "alignment_sites", "alignments_complete",
        }
        missing = required - set(data)
        if missing:
            raise ValueError(f"{path}: incomplete ad-relocations/2 sidecar: missing {sorted(missing)}")

    raw_ranges = data["code_ranges"]
    if not isinstance(raw_ranges, list):
        raise ValueError(f"{path}: 'code_ranges' must be a list")
    if not raw_ranges:
        raise ValueError("at least one code range is required")

    parsed_ranges: list[tuple[int, int]] = []
    for idx, item in enumerate(raw_ranges):
        if isinstance(item, bool):
            raise ValueError(f"{path}: 'code_ranges' item at index {idx} cannot be boolean")

        if isinstance(item, str):
            parts = item.split(":")
            if len(parts) != 2:
                raise ValueError(f"{path}: invalid code range {item!r}: expected START:END")
            try:
                start = int(parts[0].strip(), 0)
                end = int(parts[1].strip(), 0)
            except ValueError as exc:
                raise ValueError(
                    f"{path}: invalid code range {item!r}: START and END must be integers"
                ) from exc
        elif isinstance(item, (list, tuple)):
            if len(item) != 2:
                raise ValueError(
                    f"{path}: 'code_ranges' item at index {idx} must be a pair of [START, END]"
                )
            s_val, e_val = item[0], item[1]
            if isinstance(s_val, bool) or isinstance(e_val, bool):
                raise ValueError(f"{path}: 'code_ranges' item at index {idx} bounds cannot be boolean")
            if not isinstance(s_val, (int, str)) or not isinstance(e_val, (int, str)):
                raise ValueError(
                    f"{path}: 'code_ranges' item at index {idx} bounds must be integers or integer strings"
                )
            try:
                start = int(s_val.strip(), 0) if isinstance(s_val, str) else s_val
                end = int(e_val.strip(), 0) if isinstance(e_val, str) else e_val
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"{path}: 'code_ranges' item at index {idx} bounds must be integers"
                ) from exc
        else:
            raise ValueError(
                f"{path}: 'code_ranges' item at index {idx} is not a valid range specifier: {item!r}"
            )

        if start < 0:
            raise ValueError(f"Invalid code range: START must be non-negative (got {start})")
        if end < 0:
            raise ValueError(f"Invalid code range: END must be non-negative (got {end})")
        if start % 2 != 0:
            raise ValueError(f"Invalid code range: START must be 2-byte aligned (got {start})")
        if end % 2 != 0:
            raise ValueError(f"Invalid code range: END must be 2-byte aligned (got {end})")
        if start >= end:
            raise ValueError(f"Invalid code range: START must be less than END (got start={start}, end={end})")

        parsed_ranges.append((start, end))

    # Sort ranges and check for overlap
    parsed_ranges.sort(key=lambda r: (r[0], r[1]))
    for i in range(len(parsed_ranges) - 1):
        cur_start, cur_end = parsed_ranges[i]
        next_start, next_end = parsed_ranges[i + 1]
        if cur_end > next_start:
            raise ValueError(f"Overlapping code ranges: ({cur_start}, {cur_end}) and ({next_start}, {next_end})")

    # Known numeric metadata
    base_address = 0
    if "base_address" in data:
        b_val = data["base_address"]
        if isinstance(b_val, bool):
            raise ValueError(f"{path}: 'base_address' cannot be boolean")
        if isinstance(b_val, int):
            base_address = b_val
        elif isinstance(b_val, str):
            try:
                base_address = int(b_val.strip(), 0)
            except ValueError as exc:
                raise ValueError(f"{path}: invalid 'base_address': {b_val!r}") from exc
        else:
            raise ValueError(f"{path}: 'base_address' must be an integer or integer string")
        if base_address < 0:
            raise ValueError(f"{path}: 'base_address' must be non-negative (got {base_address})")

    relocations: tuple[dict[str, Any], ...] = ()
    if "relocations" in data:
        relocs_val = data["relocations"]
        if not isinstance(relocs_val, list):
            raise ValueError(f"{path}: 'relocations' must be a list")
        for r_idx, r_item in enumerate(relocs_val):
            if not isinstance(r_item, dict):
                raise ValueError(f"{path}: 'relocations' item at index {r_idx} must be an object")
        relocations = tuple(relocs_val)

    sections: tuple[dict[str, Any], ...] = ()
    if "sections" in data:
        secs_val = data["sections"]
        if not isinstance(secs_val, list):
            raise ValueError(f"{path}: 'sections' must be a list")
        for s_idx, s_item in enumerate(secs_val):
            if not isinstance(s_item, dict):
                raise ValueError(f"{path}: 'sections' item at index {s_idx} must be an object")
        sections = tuple(secs_val)

    known_keys = {"code_ranges", "base_address", "relocations", "sections"}
    extras = {k: v for k, v in data.items() if k not in known_keys}

    return CodeMap(
        code_ranges=tuple(parsed_ranges),
        base_address=base_address,
        relocations=relocations,
        sections=sections,
        extras=extras,
    )


@dataclass(frozen=True)
class ImageAnalysis:
    """Results of analyzing code regions within a binary image."""

    instructions: tuple[DecodedInstruction, ...]
    used_registers: tuple[int, ...]

    # The native backend stores its decoded buffer in ``_native`` and leaves
    # ``instructions`` unset; the tuple is built here on first access.
    def __getattr__(self, name: str) -> Any:
        native = self.__dict__.get("_native")
        if name == "instructions" and native is not None:
            instructions = native.instructions()
            object.__setattr__(self, "instructions", instructions)
            return instructions
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        if state.pop("_native", None) is not None:
            state["instructions"] = self.instructions
        return state

    @classmethod
    def _from_native(cls, native: Any) -> ImageAnalysis:
        analysis = object.__new__(cls)
        object.__setattr__(analysis, "used_registers", native.used_registers())
        object.__setattr__(analysis, "_native", native)
        return analysis


def analyze_image(data: bytes, code_map: CodeMap, *, level: int) -> ImageAnalysis:
    """Analyze executable code ranges in a binary image.

    Validates code ranges against binary size, enforces exact 2-byte aligned instruction
    boundaries, decodes instructions via the source RV32IMC decoder, and collects
    actual and implicit architectural registers (excluding non-register fields such as fence).

    Args:
        data: Raw binary image bytes.
        code_map: Validated CodeMap record.
        level: Runtime level; one of ``layout.SUPPORTED_LEVELS`` (booleans rejected).

    Returns:
        ImageAnalysis: Scanned instructions and sorted architectural register numbers.

    Raises:
        ValueError: If boundaries are invalid, instructions fail decode, or level is unsupported.
        TypeError: If input types are invalid.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes or bytearray")
    data = bytes(data)

    if not isinstance(code_map, CodeMap):
        raise TypeError("code_map must be a CodeMap")

    resolve_policy(level)

    if isinstance(code_map.base_address, bool) or not isinstance(code_map.base_address, int):
        raise ValueError("base_address must be an integer")
    if code_map.base_address < 0:
        raise ValueError("base_address must be non-negative")
    if code_map.base_address + len(data) > 0x1_0000_0000:
        raise ValueError(
            f"base_address {code_map.base_address} + size {len(data)} exceeds 2**32"
        )
    if not code_map.code_ranges:
        raise ValueError("at least one code range is required")

    # Validate ranges against data size
    for start, end in code_map.code_ranges:
        if end > len(data):
            raise ValueError(f"code range end {end} exceeds binary size {len(data)}")

    native = backend.engine()
    if native is not None:
        result = native.analyze(data, code_map.code_ranges)
        if result is not None:
            return ImageAnalysis._from_native(result)
        backend.note_fallback()  # the reference loop below raises the exact error

    from .isa import FORMATS, INSTRUCTION_BY_ID, decode_instruction

    instructions: list[DecodedInstruction] = []
    used_regs: set[int] = {0}  # x0 is always included

    for start, end in code_map.code_ranges:
        offset = start
        while offset < end:
            inst = decode_instruction(data, offset, end)
            if offset + inst.length > end:
                raise ValueError(
                    f"instruction at {offset:#x} with length {inst.length} exceeds range end {end:#x}"
                )
            instructions.append(inst)

            spec = INSTRUCTION_BY_ID[inst.spec_id]
            used_regs.update(spec.implicit_registers)
            for fspec in FORMATS[spec.format_id].fields:
                if fspec.kind == "register":
                    used_regs.add(inst.values[fspec.name])

            offset += inst.length

        if offset != end:
            raise ValueError(
                f"code range [{start:#x}, {end:#x}) does not end on an exact instruction boundary (ended at {offset:#x})"
            )

    return ImageAnalysis(
        instructions=tuple(instructions),
        used_registers=tuple(sorted(used_regs)),
    )


@dataclass(frozen=True)
class ImageResult:
    """Output of image transformation including transformed bytes and reversible metadata."""

    data: bytes
    input_code_ranges: tuple[tuple[int, int], ...]
    code_ranges: tuple[tuple[int, int], ...]
    image: dict[str, Any]


def transform_image(
    data: bytes, mapping: Mapping, code_map: CodeMap, *, analysis: ImageAnalysis | None = None
) -> ImageResult:
    """Transform code within a binary image using the given scrambled Mapping.

    Ordinary geometry preserves instruction offsets/lengths and all data bytes. Randomized
    geometry validates complete relocation metadata and rebuilds aligned sections, repairs
    declared address fields/data, and records only the patches/padding needed for reversal.
    All output parcels follow ``mapping.parcel_endian``; data accesses remain little-endian.

    Args:
        data: Original binary bytes.
        mapping: Validated mapping, ordinary or randomized.
        code_map: Validated CodeMap.
        analysis: Optional result of ``analyze_image(data, code_map, level=mapping.level)``
            the caller already has; it is reused instead of decoding the image again.

    Returns:
        ImageResult: Scrambled bytes and image metadata.

    Raises:
        ValueError: On an unsupported mapping level, invalid metadata, or invalid source code.
    """
    from .mapping import validate_request
    validate_request(mapping.level, mapping.randomize)
    if mapping.randomize:
        return _transform_randomized(data, mapping, code_map, analysis)

    if analysis is None:
        analysis = analyze_image(data, code_map, level=mapping.level)

    from .transform import encode_scrambled

    native = backend.engine()
    transformed = None
    if native is not None:
        from ._native_setup import codec

        handle = analysis.__dict__.get("_native")
        if handle is None:
            handle = native.analyze(data, code_map.code_ranges)
        if handle is not None:
            transformed = native.transform_ordinary(codec(native, mapping), handle, data)
        if transformed is None:
            backend.note_fallback()

    out_buf = bytearray(data)
    inst_records: list[dict[str, Any]] = []

    for inst in analysis.instructions if transformed is None else ():
        scrambled_bytes = encode_scrambled(inst.spec_id, inst.values, mapping)
        if len(scrambled_bytes) != inst.length:
            raise ValueError(
                f"encode_scrambled produced {len(scrambled_bytes)} bytes for {inst.spec_id}, expected {inst.length}"
            )
        out_buf[inst.offset : inst.offset + inst.length] = scrambled_bytes
        inst_records.append({
            "input_offset": inst.offset,
            "output_offset": inst.offset,
            "input_length": inst.length,
            "output_length": inst.length,
            "spec_id": inst.spec_id,
        })

    # Segments partitioning [0, len(data))
    segments: list[dict[str, Any]] = []
    cur_pos = 0
    for start, end in code_map.code_ranges:
        if start > cur_pos:
            segments.append({
                "input_start": cur_pos,
                "output_start": cur_pos,
                "size": start - cur_pos,
                "kind": "data",
            })
        segments.append({
            "input_start": start,
            "output_start": start,
            "size": end - start,
            "kind": "code",
        })
        cur_pos = end

    if cur_pos < len(data):
        segments.append({
            "input_start": cur_pos,
            "output_start": cur_pos,
            "size": len(data) - cur_pos,
            "kind": "data",
        })

    if transformed is not None:
        out_buf, inst_records = transformed

    image_dict: dict[str, Any] = {
        "base_address": code_map.base_address,
        "input_code_ranges": [list(r) for r in code_map.code_ranges],
        "code_ranges": [list(r) for r in code_map.code_ranges],
        "instructions": inst_records,
        "segments": segments,
        "padding": [],
        "relocation_patches": [],
    }

    return ImageResult(
        data=bytes(out_buf),
        input_code_ranges=code_map.code_ranges,
        code_ranges=code_map.code_ranges,
        image=image_dict,
    )


def restore_image(data: bytes, mapping: Mapping, image_metadata: dict[str, Any]) -> bytes:
    """Reverse image transformation using supplied image metadata and mapping.

    Validates code/data partitions and instruction coverage, then re-encodes source
    instructions. Ordinary geometry requires equal input/output code ranges and
    leaves non-code bytes unchanged.

    Randomized geometry permits unequal ranges, verifies and removes recorded
    inserted padding, and restores saved original immediates/four-byte data patches.
    Inverse metadata retains overwritten fields, not the original instruction corpus.
    This function validates metadata and decoded bytes; ``unscramble_file`` owns
    scrambled/restored size and SHA-256 verification.

    Args:
        data: Scrambled binary bytes.
        mapping: Mapping configuration.
        image_metadata: Reversible image metadata dictionary.

    Returns:
        bytes: Restored binary bytes identical to the original input.

    Raises:
        ValueError: If metadata is malformed, boundaries do not match, or decode fails.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes or bytearray")
    data = bytes(data)
    from .mapping import validate_request
    validate_request(mapping.level, mapping.randomize)

    if mapping.randomize:
        return _restore_randomized(data, mapping, image_metadata)

    if not isinstance(image_metadata, dict):
        raise ValueError("image_metadata must be a dictionary")

    required_keys = {
        "base_address",
        "input_code_ranges",
        "code_ranges",
        "instructions",
        "segments",
        "padding",
        "relocation_patches",
    }
    if set(image_metadata.keys()) != required_keys:
        raise ValueError(f"image_metadata keys must match exact required set: {sorted(required_keys)}")

    base = image_metadata["base_address"]
    if isinstance(base, bool) or not isinstance(base, int) or base < 0:
        raise ValueError(f"invalid base_address in image_metadata: {base!r}")
    if base + len(data) > 0x1_0000_0000:
        raise ValueError(f"base_address {base} + size {len(data)} exceeds 2**32")

    code_ranges = CodeMap(code_ranges=image_metadata["code_ranges"]).code_ranges
    input_code_ranges = CodeMap(code_ranges=image_metadata["input_code_ranges"]).code_ranges
    if input_code_ranges != code_ranges:
        raise ValueError("input_code_ranges must equal code_ranges without randomized geometry")
    if code_ranges[-1][1] > len(data):
        raise ValueError("code_ranges exceed binary size")

    if image_metadata["padding"] not in ([], ()):
        raise ValueError("padding must be empty without randomized geometry")
    if image_metadata["relocation_patches"] not in ([], ()):
        raise ValueError("relocation_patches must be empty without randomized geometry")

    # Validate segments
    raw_segs = image_metadata["segments"]
    if not isinstance(raw_segs, (list, tuple)):
        raise ValueError("segments in image_metadata must be a list or tuple")

    seg_pos = 0
    range_idx = 0
    for s_idx, seg in enumerate(raw_segs):
        if not isinstance(seg, dict):
            raise ValueError(f"segment[{s_idx}] must be an object")
        if set(seg.keys()) != {"input_start", "output_start", "size", "kind"}:
            raise ValueError(f"segment[{s_idx}] keys must match exact required set")
        in_s = seg.get("input_start")
        out_s = seg.get("output_start")
        sz = seg.get("size")
        kind = seg.get("kind")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (in_s, out_s)):
            raise ValueError(f"segment[{s_idx}] offsets must be non-boolean integers")
        if in_s != seg_pos or out_s != seg_pos:
            raise ValueError(f"segment[{s_idx}] start {out_s} does not match expected position {seg_pos}")
        if isinstance(sz, bool) or not isinstance(sz, int) or sz <= 0:
            raise ValueError(f"segment[{s_idx}] has invalid size {sz}")
        while range_idx < len(code_ranges) and code_ranges[range_idx][1] <= seg_pos:
            range_idx += 1
        if range_idx < len(code_ranges):
            start, end = code_ranges[range_idx]
            expected_kind = "code" if start <= seg_pos else "data"
            boundary = end if expected_kind == "code" else start
        else:
            expected_kind = "data"
            boundary = len(data)
        if kind != expected_kind or seg_pos + sz > boundary:
            raise ValueError(f"segment[{s_idx}] does not agree with code_ranges")
        seg_pos += sz

    if seg_pos != len(data):
        raise ValueError(f"segments total size {seg_pos} does not match binary size {len(data)}")

    # Validate instructions and restore code
    raw_insts = image_metadata["instructions"]
    if not isinstance(raw_insts, (list, tuple)):
        raise ValueError("instructions in image_metadata must be a list or tuple")

    from .isa import INSTRUCTION_BY_ID, encode_instruction
    from .transform import decode_scrambled

    native = backend.engine()
    if native is not None:
        from ._native_setup import codec

        restored = native.restore_ordinary(codec(native, mapping), data, code_ranges, raw_insts)
        if restored is not None:
            return restored
        backend.note_fallback()

    inst_idx = 0
    restored_buf = bytearray(data)

    for cr_start, cr_end in code_ranges:
        pos = cr_start
        while pos < cr_end:
            if inst_idx >= len(raw_insts):
                raise ValueError(
                    f"code range [{cr_start:#x}, {cr_end:#x}) not fully covered by instruction map"
                )
            inst_rec = raw_insts[inst_idx]
            inst_idx += 1
            if not isinstance(inst_rec, dict):
                raise ValueError(f"instruction record at index {inst_idx - 1} must be an object")

            if set(inst_rec.keys()) != {
                "input_offset",
                "output_offset",
                "input_length",
                "output_length",
                "spec_id",
            }:
                raise ValueError(f"instruction record at index {inst_idx - 1} keys must match exact required set")
            in_off = inst_rec.get("input_offset")
            out_off = inst_rec.get("output_offset")
            in_len = inst_rec.get("input_length")
            out_len = inst_rec.get("output_length")
            spec_id = inst_rec.get("spec_id")
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (in_off, out_off, in_len, out_len)
            ):
                raise ValueError("instruction record offsets and lengths must be non-boolean integers")
            if out_off != pos or in_off != pos:
                raise ValueError(f"instruction record offset {out_off} does not match expected position {pos}")
            if out_len not in (2, 4) or in_len != out_len:
                raise ValueError(f"instruction record length {out_len} invalid")
            if not isinstance(spec_id, str) or spec_id not in INSTRUCTION_BY_ID:
                raise ValueError(f"instruction record spec_id {spec_id!r} not recognized")
            if pos + out_len > cr_end:
                raise ValueError(f"instruction record at {pos:#x} length {out_len} exceeds range end {cr_end:#x}")

            decoded = decode_scrambled(data, pos, pos + out_len, mapping)
            if decoded.length != out_len:
                raise ValueError(
                    f"decoded length {decoded.length} does not match record length {out_len} at {pos:#x}"
                )
            if decoded.spec_id != spec_id:
                raise ValueError(
                    f"decoded spec_id {decoded.spec_id!r} does not match record spec_id {spec_id!r} at {pos:#x}"
                )

            orig_bytes = encode_instruction(decoded.spec_id, decoded.values)
            if len(orig_bytes) != out_len:
                raise ValueError(f"encode_instruction produced {len(orig_bytes)} bytes, expected {out_len}")

            restored_buf[pos : pos + out_len] = orig_bytes
            pos += out_len

        if pos != cr_end:
            raise ValueError(f"code range [{cr_start:#x}, {cr_end:#x}) ended at {pos:#x}")

    if inst_idx != len(raw_insts):
        raise ValueError(
            f"instruction map has {len(raw_insts) - inst_idx} extra instruction records outside code ranges"
        )

    return bytes(restored_buf)


def _transform_randomized(
    data: bytes, mapping: Mapping, code_map: CodeMap, analysis: ImageAnalysis | None = None
) -> ImageResult:
    from .randomized import format_id_for_spec
    from .relocations import address_map, repair, validate_source
    from .transform import encode_scrambled, padding_bytes

    if analysis is None:
        analysis = analyze_image(data, code_map, level=mapping.level)
    data = bytes(data)
    declarations, sites = validate_source(data, code_map, analysis.instructions)
    base = code_map.base_address
    instructions = analysis.instructions
    index = 0
    output_size = 0
    labels: dict[int, int] = {}
    segments: list[dict[str, Any]] = []
    padding: list[dict[str, Any]] = []
    instruction_records: list[dict[str, Any]] = []
    output_ranges = []
    range_ends = {end for _, end in code_map.code_ranges}
    range_starts = {start for start, _ in code_map.code_ranges}

    def pad(offset: int, alignment: int, kind: str) -> None:
        nonlocal output_size
        size = (-(base + output_size)) % alignment
        if size:
            if kind == "code" and size % 2:
                raise ValueError(f"alignment at {offset:#x} cannot be satisfied by two-byte padding NOPs")
            padding.append({"input_offset": offset, "output_offset": output_size, "size": size, "kind": kind})
            output_size += size

    for section in code_map.sections:
        start, end = section["start"], section["end"]
        pad(start, section["alignment"], "data")
        labels[start] = output_size
        if section["kind"] != "code":
            segments.append({"input_start": start, "output_start": output_size, "size": end - start, "kind": "data"})
            output_size += end - start
            labels[end] = output_size
            continue
        # Split executable segments at every original range/section boundary.
        source_start = start
        segment_output_start = output_size
        while index < len(instructions) and instructions[index].offset < end:
            inst = instructions[index]
            if inst.offset in range_starts and inst.offset != source_start:
                segments.append({"input_start": source_start, "output_start": segment_output_start,
                                 "size": inst.offset - source_start, "kind": "code"})
                output_ranges.append((segment_output_start, output_size))
                source_start, segment_output_start = inst.offset, output_size
            pad(inst.offset, sites.get(inst.offset, 1), "code")
            labels[inst.offset] = output_size
            length = mapping.formats[format_id_for_spec(inst.spec_id)].length_bits // 8
            instruction_records.append({
                "input_offset": inst.offset, "output_offset": output_size,
                "input_length": inst.length, "output_length": length, "spec_id": inst.spec_id,
            })
            output_size += length
            if inst.offset + inst.length in range_ends:
                labels[inst.offset + inst.length] = output_size
            index += 1
        segments.append({"input_start": source_start, "output_start": segment_output_start,
                         "size": end - source_start, "kind": "code"})
        output_ranges.append((segment_output_start, output_size))
        labels[end] = output_size
    labels[len(data)] = output_size
    if base + output_size > 0x1_0000_0000:
        raise ValueError("relayout exceeds the RV32 address space")
    addresses = address_map(base, len(data), labels, segments)
    immediates, words = repair(declarations, addresses)
    encoded_instructions = []
    patches = []
    targets = {record["offset"]: record["target"] for record in declarations}
    for record in declarations:
        if record["kind"] == "call":
            targets[record["lo"]] = record["target"]
    native_encoded = None
    native = backend.engine()
    if native is not None:
        from ._native_setup import codec

        handle = analysis.__dict__.get("_native")
        if handle is None:
            handle = native.analyze(data, code_map.code_ranges)
        if handle is not None:
            native_encoded = native.encode_instructions(codec(native, mapping), handle, immediates)
        if native_encoded is None:
            backend.note_fallback()
    for index, (inst, record) in enumerate(zip(instructions, instruction_records)):
        values = inst.values
        if inst.offset in immediates and immediates[inst.offset] != values["imm"]:
            patches.append({"input_offset": inst.offset, "field": "imm", "value": values["imm"]})
            values = {**values, "imm": immediates[inst.offset]}
        try:
            if native_encoded is not None:
                encoded = native_encoded[index]
            else:
                encoded = encode_scrambled(inst.spec_id, values, mapping)
        except ValueError as exc:
            fid = format_id_for_spec(inst.spec_id)
            placement = mapping.formats[fid].fields.get("imm")
            width = placement.width if placement is not None else "n/a"
            target = targets.get(inst.offset)
            target_label = f"{target:#x}" if target is not None else "n/a"
            raise ValueError(
                f"source offset {inst.offset:#x}, target {target_label}, allocated width {width}: {exc}"
            ) from exc
        if len(encoded) != record["output_length"]:
            raise ValueError(f"encoded length does not match layout at source offset {inst.offset:#x}")
        encoded_instructions.append(encoded)
    for source, word in words.items():
        original = data[source:source + 4]
        if word != original:
            patches.append({"input_offset": source, "original_bytes": original.hex()})
    patches.sort(key=lambda patch: patch["input_offset"])
    image = {
        "base_address": base,
        "input_code_ranges": [list(r) for r in code_map.code_ranges],
        "code_ranges": [list(r) for r in output_ranges],
        "instructions": instruction_records, "segments": segments,
        "padding": padding, "relocation_patches": patches,
    }
    validate_image_metadata(image, len(data), output_size, code_map.code_ranges, output_ranges, mapping)
    # Range-check/encode all references before allocating the final image (a
    # maliciously large alignment must not allocate gigabytes before overflow).
    out = bytearray(output_size)
    padding_nop = padding_bytes(mapping)
    for span in padding:
        if span["kind"] == "code":
            offset, size = span["output_offset"], span["size"]
            out[offset:offset + size] = padding_nop * (size // 2)
    for segment in segments:
        if segment["kind"] == "data":
            source, output, size = (segment[k] for k in ("input_start", "output_start", "size"))
            out[output:output + size] = data[source:source + size]
    for record, encoded in zip(instruction_records, encoded_instructions):
        output = record["output_offset"]
        out[output:output + len(encoded)] = encoded
    for source, word in words.items():
        output = addresses.target(base + source) - base
        out[output:output + 4] = word
    return ImageResult(bytes(out), code_map.code_ranges, tuple(output_ranges), image)


def _metadata_integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be a non-boolean integer >= {minimum}")
    return value


def _metadata_ranges(value: Any, size: int, label: str) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{label} must be a nonempty range list")
    result = []
    previous = 0
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{label} entries must be pairs")
        start = _metadata_integer(pair[0], label)
        end = _metadata_integer(pair[1], label)
        if start < previous or start >= end or end > size or start % 2 or end % 2:
            raise ValueError(f"{label} has unordered, overlapping, unaligned, or out-of-bounds ranges")
        result.append((start, end))
        previous = end
    return tuple(result)


def validate_image_metadata(
    image: Any, input_size: int, output_size: int,
    input_ranges: Any, output_ranges: Any, mapping: Mapping,
) -> None:
    """Validate randomized reversible metadata without reading binary contents.

    Source instructions tile source ranges. Output instructions and executable
    padding tile code segments; affine data and zero padding complete both image
    partitions. Only actual relocatable instruction fields/four-byte data spans
    may be patched. Padding contents and source re-encoding are checked at restore.
    """
    from .isa import FORMATS, INSTRUCTION_BY_ID, field_code
    from .randomized import format_id_for_spec
    from .transform import enabled_spec_ids

    from .mapping import validate_request
    validate_request(mapping.level, mapping.randomize)
    if mapping.randomize is not True:
        raise ValueError("randomized image metadata requires randomized geometry")
    _metadata_integer(input_size, "input size", minimum=1)
    _metadata_integer(output_size, "output size", minimum=1)
    keys = {"base_address", "input_code_ranges", "code_ranges", "instructions",
            "segments", "padding", "relocation_patches"}
    if not isinstance(image, dict) or set(image) != keys:
        raise ValueError("image metadata keys do not match the required set")
    base = _metadata_integer(image["base_address"], "base_address")
    if base % 2 or base + max(input_size, output_size) > 0x1_0000_0000:
        raise ValueError("image base/extent violates the RV32 address space/alignment")
    source_ranges = _metadata_ranges(input_ranges, input_size, "input_code_ranges")
    target_ranges = _metadata_ranges(output_ranges, output_size, "code_ranges")
    if _metadata_ranges(image["input_code_ranges"], input_size, "image.input_code_ranges") != source_ranges:
        raise ValueError("image input_code_ranges disagree with document ranges")
    if _metadata_ranges(image["code_ranges"], output_size, "image.code_ranges") != target_ranges:
        raise ValueError("image code_ranges disagree with document ranges")
    for name in ("instructions", "segments", "padding", "relocation_patches"):
        if not isinstance(image[name], list):
            raise ValueError(f"image {name} must be a list")
    instructions = image["instructions"]
    enabled = enabled_spec_ids(mapping)
    inst_by_offset = {}
    index = 0
    for start, end in source_ranges:
        position = start
        while position < end:
            if index >= len(instructions):
                raise ValueError("instruction map does not cover source code ranges")
            record = instructions[index]
            index += 1
            if not isinstance(record, dict) or set(record) != {
                "input_offset", "output_offset", "input_length", "output_length", "spec_id"
            }:
                raise ValueError("instruction record has invalid keys")
            for name in ("input_offset", "output_offset", "input_length", "output_length"):
                _metadata_integer(record[name], f"instruction {name}")
            spec_id = record["spec_id"]
            if not isinstance(spec_id, str) or spec_id not in INSTRUCTION_BY_ID or spec_id not in enabled:
                raise ValueError("instruction record names an unknown or disabled source constructor")
            source_length = FORMATS[INSTRUCTION_BY_ID[spec_id].format_id].length_bits // 8
            output_length = mapping.formats[format_id_for_spec(spec_id)].length_bits // 8
            if (record["input_offset"] != position or record["input_length"] != source_length
                    or record["output_length"] != output_length or record["output_offset"] % 2
                    or position + source_length > end):
                raise ValueError("instruction map has inconsistent offsets/lengths")
            inst_by_offset[position] = record
            position += source_length
    if index != len(instructions):
        raise ValueError("instruction map has extra records outside source ranges")
    code_pads, data_pads = {}, {}
    last_padding_end = 0
    for span in image["padding"]:
        if not isinstance(span, dict) or set(span) != {"input_offset", "output_offset", "size", "kind"}:
            raise ValueError("padding record has invalid keys")
        source = _metadata_integer(span["input_offset"], "padding input_offset")
        output = _metadata_integer(span["output_offset"], "padding output_offset")
        size = _metadata_integer(span["size"], "padding size", minimum=1)
        if source >= input_size or output < last_padding_end or output + size > output_size:
            raise ValueError("padding is unordered, overlapping, or out of bounds")
        last_padding_end = output + size
        kind = span["kind"]
        if kind not in ("code", "data"):
            raise ValueError("padding kind must be code or data")
        table = code_pads if kind == "code" else data_pads
        if source in table:
            raise ValueError("duplicate padding at a source boundary")
        if kind == "code" and (source not in inst_by_offset or output % 2 or size % 2):
            raise ValueError("code padding must contain whole NOP16s before a source instruction")
        table[source] = span
    source_cursor = output_cursor = inst_index = 0
    code_spans = []
    data_segments = []
    consumed_code, consumed_data = set(), set()
    for segment in image["segments"]:
        if not isinstance(segment, dict) or set(segment) != {"input_start", "output_start", "size", "kind"}:
            raise ValueError("segment record has invalid keys")
        source = _metadata_integer(segment["input_start"], "segment input_start")
        output = _metadata_integer(segment["output_start"], "segment output_start")
        size = _metadata_integer(segment["size"], "segment size", minimum=1)
        if source != source_cursor or source + size > input_size:
            raise ValueError("segments do not tile the source image")
        if source in data_pads:
            span = data_pads[source]
            if span["output_offset"] != output_cursor:
                raise ValueError("data padding is not immediately before its section boundary")
            output_cursor += span["size"]
            consumed_data.add(source)
        if output != output_cursor:
            raise ValueError("segment output_start leaves an output overlap/hole")
        end = source + size
        kind = segment["kind"]
        if kind == "code":
            position = source
            while position < end:
                if inst_index >= len(instructions):
                    raise ValueError("code segment lacks source instructions")
                record = instructions[inst_index]
                if record["input_offset"] != position or position + record["input_length"] > end:
                    raise ValueError("code segment crosses data or an instruction boundary")
                if position in code_pads:
                    span = code_pads[position]
                    if span["output_offset"] != output_cursor:
                        raise ValueError("code padding is not immediately before its instruction")
                    output_cursor += span["size"]
                    consumed_code.add(position)
                if record["output_offset"] != output_cursor:
                    raise ValueError("instruction output offsets leave an overlap/hole")
                output_cursor += record["output_length"]
                position += record["input_length"]
                inst_index += 1
            code_spans.append((output, output_cursor))
        elif kind == "data":
            if any(a < end and source < b for a, b in source_ranges):
                raise ValueError("data segment overlaps source code")
            output_cursor += size
            data_segments.append(segment)
        else:
            raise ValueError("segment kind must be code or data")
        source_cursor = end
    if (source_cursor != input_size or output_cursor != output_size
            or inst_index != len(instructions) or tuple(code_spans) != target_ranges):
        raise ValueError("segments/instructions do not tile the source/output images and code ranges")
    if consumed_code != set(code_pads) or consumed_data != set(data_pads):
        raise ValueError("padding is not attached to a legal segment/instruction boundary")
    patch_spans = []
    for patch in image["relocation_patches"]:
        if not isinstance(patch, dict):
            raise ValueError("relocation patch must be an object")
        source = _metadata_integer(patch.get("input_offset"), "patch input_offset")
        if set(patch) == {"input_offset", "field", "value"}:
            record = inst_by_offset.get(source)
            if record is None or patch["field"] != "imm" or type(patch["value"]) is not int:
                raise ValueError("instruction patch must name an actual source imm field")
            spec = INSTRUCTION_BY_ID[record["spec_id"]]
            if spec.format_id not in ("B", "J", "CB_BRANCH", "CJ", "U", "I", "S"):
                raise ValueError("instruction patch field is not relocatable")
            field_spec = next(field for field in FORMATS[spec.format_id].fields if field.name == "imm")
            field_code(field_spec, patch["value"])
            if ("imm" in spec.fixed_values and patch["value"] != spec.fixed_values["imm"]
                    or "imm" in spec.nonzero_fields and patch["value"] == 0
                    or patch["value"] in spec.excluded_values.get("imm", ())):
                raise ValueError("instruction patch violates its source constructor constraints")
            patch_spans.append((source, source + record["input_length"]))
        elif set(patch) == {"input_offset", "original_bytes"}:
            original = patch["original_bytes"]
            if (not isinstance(original, str) or len(original) != 8
                    or any(c not in "0123456789abcdef" for c in original)):
                raise ValueError("data patch original_bytes must be four lowercase hex bytes")
            if not any(s["input_start"] <= source and source + 4 <= s["input_start"] + s["size"]
                       for s in data_segments):
                raise ValueError("data patch is outside an affine data segment")
            patch_spans.append((source, source + 4))
        else:
            raise ValueError("relocation patch has invalid keys")
    patch_spans.sort()
    if any(a[1] > b[0] for a, b in zip(patch_spans, patch_spans[1:])):
        raise ValueError("duplicate or overlapping relocation patches")


def _restore_randomized(data: bytes, mapping: Mapping, image: dict[str, Any]) -> bytes:
    from .isa import encode_instruction
    from .transform import decode_scrambled, padding_bytes

    if not isinstance(image, dict) or not isinstance(image.get("segments"), list):
        raise ValueError("image metadata must contain a segment list")
    input_size = 0
    for segment in image["segments"]:
        if not isinstance(segment, dict):
            raise ValueError("segment must be an object")
        input_size += _metadata_integer(segment.get("size"), "segment size", minimum=1)
    validate_image_metadata(
        image, input_size, len(data), image.get("input_code_ranges"), image.get("code_ranges"), mapping
    )
    nop = padding_bytes(mapping)
    for span in image["padding"]:
        output, size = span["output_offset"], span["size"]
        expected = nop * (size // 2) if span["kind"] == "code" else bytes(size)
        if data[output:output + size] != expected:
            raise ValueError(f"recorded {span['kind']} padding bytes are invalid at output offset {output:#x}")
    patches = {patch["input_offset"]: patch for patch in image["relocation_patches"]}
    restored = bytearray(input_size)
    for segment in image["segments"]:
        if segment["kind"] == "data":
            source, output, size = (segment[k] for k in ("input_start", "output_start", "size"))
            restored[source:source + size] = data[output:output + size]
    native = backend.engine()
    restored_natively = False
    if native is not None:
        from ._native_setup import SPEC_INDEX, codec

        records = tuple(
            (r["input_offset"], r["output_offset"], r["output_length"], SPEC_INDEX[r["spec_id"]], r["input_length"])
            for r in image["instructions"]
        )
        imm_patches = {offset: patch["value"] for offset, patch in patches.items() if "value" in patch}
        restored_natively = native.restore_randomized(codec(native, mapping), data, records, imm_patches, restored)
        if not restored_natively:
            backend.note_fallback()
    for record in image["instructions"] if not restored_natively else ():
        source, output = record["input_offset"], record["output_offset"]
        decoded = decode_scrambled(data, output, output + record["output_length"], mapping)
        if decoded.spec_id != record["spec_id"] or decoded.length != record["output_length"]:
            raise ValueError(f"decoded instruction disagrees with image map at output offset {output:#x}")
        values = decoded.values
        patch = patches.get(source)
        if patch is not None:
            if patch["value"] == values["imm"]:
                raise ValueError(f"redundant relocation patch at source offset {source:#x}")
            values = {**values, "imm": patch["value"]}
        original = encode_instruction(decoded.spec_id, values)
        if len(original) != record["input_length"]:
            raise ValueError(f"restored instruction length disagrees at source offset {source:#x}")
        restored[source:source + len(original)] = original
    for source, patch in patches.items():
        if "original_bytes" in patch:
            original = bytes.fromhex(patch["original_bytes"])
            if restored[source:source + 4] == original:
                raise ValueError(f"redundant data relocation patch at source offset {source:#x}")
            restored[source:source + 4] = original
    return bytes(restored)
