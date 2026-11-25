"""Strict flat-image relocation validation and address-based repair.

The runtime consumes only normalized source offsets and absolute targets, never
ELF records. Every declaration is checked against the original instruction/data
before layout; repair uses the final address map, not provisional instruction PCs.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import re
from typing import TYPE_CHECKING, Any

from .isa import INSTRUCTION_BY_ID

if TYPE_CHECKING:
    from .image import CodeMap
    from .isa import DecodedInstruction

DIRECT_KINDS = {"B": "branch", "J": "jal", "CB_BRANCH": "rvc_branch", "CJ": "rvc_jump"}
KINDS = frozenset((*DIRECT_KINDS.values(), "pcrel_hi", "pcrel_lo_i", "pcrel_lo_s",
                   "abs_hi", "abs_lo_i", "abs_lo_s", "call", "abs32", "delta32"))


def number(value: Any, label: str) -> int:
    """Parse a known sidecar number without accepting booleans or floats."""
    if isinstance(value, str):
        try:
            return int(value.strip(), 0)
        except ValueError as exc:
            raise ValueError(f"{label} must be an integer or base-0 integer string") from exc
    if type(value) is not int:
        raise ValueError(f"{label} must be a non-boolean integer")
    return value


def records(value: Any, label: str, numeric: tuple[str, ...]) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list of objects")
    result = []
    for index, record in enumerate(value):
        if not isinstance(record, dict):
            raise ValueError(f"{label}[{index}] must be an object")
        record = dict(record)
        for name in numeric:
            if name in record:
                record[name] = number(record[name], f"{label}[{index}].{name}")
        result.append(record)
    return tuple(result)


def normalize_extras(extras: Any) -> dict[str, Any]:
    if not isinstance(extras, dict):
        raise ValueError("extras must be an object")
    extras = dict(extras)
    for name in ("relocations_complete", "alignments_complete"):
        if name in extras and type(extras[name]) is not bool:
            raise ValueError(f"{name} must be boolean")
    if "relocation_format" in extras and extras["relocation_format"] != "ad-relocations/2":
        raise ValueError("relocation_format must be ad-relocations/2")
    if "image_sha256" in extras and (
        not isinstance(extras["image_sha256"], str)
        or re.fullmatch(r"[0-9a-f]{64}", extras["image_sha256"]) is None
    ):
        raise ValueError("image_sha256 must be a lowercase SHA-256 digest")
    if "alignment_sites" in extras:
        extras["alignment_sites"] = records(extras["alignment_sites"], "alignment_sites", ("offset", "alignment"))
    return extras


def power_of_two(value: Any, label: str) -> None:
    if type(value) is not int or value <= 0 or value & (value - 1):
        raise ValueError(f"{label} must be a positive power of two")


@dataclass(frozen=True)
class AddressMap:
    """Exact code labels plus affine data spans, with boundary padding excluded.

    Exact labels take precedence over interval ends: a source label shared with
    the next section denotes the address AFTER that section's inserted padding.
    """

    base: int
    size: int
    labels: dict[int, int]
    data_spans: tuple[tuple[int, int, int], ...]
    data_starts: tuple[int, ...]

    def target(self, address: int, *, external: bool = False) -> int:
        offset = address - self.base
        inside = 0 <= offset <= self.size
        if external:
            if inside:
                raise ValueError(f"external target {address:#x} is inside the source image")
            return address
        if not inside:
            raise ValueError(f"target {address:#x} is outside the image; external: true is required")
        if offset in self.labels:
            return self.base + self.labels[offset]
        index = bisect_right(self.data_starts, offset) - 1
        if index >= 0:
            start, end, output = self.data_spans[index]
            if start <= offset < end:
                return self.base + output + offset - start
        raise ValueError(f"target {address:#x} refers to an instruction interior, not a source label")


def address_map(base: int, size: int, labels: dict[int, int], segments: list[dict]) -> AddressMap:
    spans = tuple((s["input_start"], s["input_start"] + s["size"], s["output_start"])
                  for s in segments if s["kind"] == "data")
    return AddressMap(base, size, labels, spans, tuple(s[0] for s in spans))


def fragments(displacement: int) -> tuple[int, int]:
    high = (displacement + 0x800) >> 12
    return (high & 0xfffff) << 12, displacement - (high << 12)


def validate_source(
    data: bytes, code_map: CodeMap, instructions: tuple[DecodedInstruction, ...]
) -> tuple[tuple[dict[str, Any], ...], dict[int, int]]:
    """Validate completeness, layout, and EVERY original declared relocation.

    Returns declarations plus discovered direct transfers, and alignment sites.
    No output encoding is performed until this function has succeeded.
    """
    extras = code_map.extras
    for name, expected in (("relocation_format", "ad-relocations/2"),
                           ("relocations_complete", True), ("alignments_complete", True)):
        if extras.get(name) != expected or type(extras.get(name)) is not type(expected):
            raise ValueError(f"randomized relayout requires {name}: {expected!r}")
    if "alignment_sites" not in extras:
        raise ValueError("randomized relayout requires alignment_sites")
    if extras.get("image_sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError("image_sha256 does not match the source image")
    base = code_map.base_address
    if base % 2:
        raise ValueError("randomized source base_address must be two-byte aligned")
    by_offset = {inst.offset: inst for inst in instructions}
    boundaries = set(by_offset) | {end for _, end in code_map.code_ranges}
    sections = code_map.sections
    if not sections:
        raise ValueError("randomized relayout requires sections covering the source image")
    cursor = 0
    data_segments = []
    range_index = 0
    for section in sections:
        if set(section) != {"start", "end", "alignment", "kind"}:
            raise ValueError("section keys must be start, end, alignment, kind")
        start, end, alignment, kind = (section[k] for k in ("start", "end", "alignment", "kind"))
        power_of_two(alignment, "section alignment")
        if start != cursor or end <= start or end > len(data):
            raise ValueError("sections must tile the source image in source order")
        if (base + start) % alignment:
            raise ValueError(f"section at {start:#x} is not originally aligned to {alignment}")
        if kind not in ("code", "data", "zero"):
            raise ValueError(f"unsupported section kind {kind!r}")
        while range_index < len(code_map.code_ranges) and code_map.code_ranges[range_index][1] <= start:
            range_index += 1
        overlaps = []
        index = range_index
        while index < len(code_map.code_ranges) and code_map.code_ranges[index][0] < end:
            a, b = code_map.code_ranges[index]
            overlaps.append((max(a, start), min(b, end)))
            index += 1
        if kind == "code":
            if start not in by_offset or end not in boundaries:
                raise ValueError("code section boundaries must be source instruction boundaries")
            position = start
            for a, b in overlaps:
                if a != position:
                    raise ValueError("code section must contain only declared code")
                position = b
            if position != end:
                raise ValueError("code section must be fully covered by code_ranges")
        else:
            if overlaps:
                raise ValueError("data/zero section overlaps declared code")
            data_segments.append({"input_start": start, "output_start": start, "size": end - start, "kind": "data"})
            if kind == "zero" and any(data[start:end]):
                raise ValueError(f"zero section at {start:#x} contains nonzero source bytes")
        cursor = end
    if cursor != len(data):
        raise ValueError("sections do not cover the source image")
    sites = {}
    for site in extras["alignment_sites"]:
        if set(site) != {"offset", "alignment"}:
            raise ValueError("alignment site keys must be offset and alignment")
        offset, alignment = site["offset"], site["alignment"]
        power_of_two(alignment, "alignment site alignment")
        if offset not in by_offset or (base + offset) % alignment:
            raise ValueError(f"alignment site at {offset:#x} is not an originally aligned instruction label")
        if offset in sites:
            raise ValueError(f"duplicate alignment site at {offset:#x}")
        sites[offset] = alignment
    identity = address_map(base, len(data), {offset: offset for offset in boundaries | {len(data)}}, data_segments)
    declarations = code_map.relocations
    highs = {}
    claimed: list[tuple[int, int]] = []
    direct_offsets = set()
    auipc_offsets = set()

    def instruction(offset: int, *, fmt: str | None = None, spec: str | None = None):
        inst = by_offset.get(offset)
        if inst is None or (fmt is not None and INSTRUCTION_BY_ID[inst.spec_id].format_id != fmt) or (spec is not None and inst.spec_id != spec):
            raise ValueError(f"relocation at {offset:#x} has inconsistent instruction kind/range")
        return inst

    def claim(offset: int, size: int) -> None:
        claimed.append((offset, offset + size))

    def check(inst, expected: int, target: int) -> None:
        if inst.values.get("imm") != expected:
            raise ValueError(f"relocation at {inst.offset:#x} target {target:#x} disagrees with original imm bytes")

    for record in declarations:
        kind = record.get("kind")
        if not isinstance(kind, str) or kind not in KINDS:
            raise ValueError(f"unsupported relocation kind {kind!r}")
        required = {"offset", "kind", "target"}
        if kind.startswith("pcrel_lo"):
            required.add("hi")
        if kind == "call":
            required.add("lo")
        if kind == "delta32":
            required.add("origin")
        if not required <= set(record) or set(record) - required - {"external"}:
            raise ValueError(f"incomplete or unknown fields in {kind} relocation")
        offset, target = record["offset"], record["target"]
        if type(offset) is not int or offset < 0 or type(target) is not int or not 0 <= target <= 0xffffffff:
            raise ValueError("relocation offset/target is outside the source address space")
        external = record.get("external", False)
        if type(external) is not bool:
            raise ValueError("relocation external must be boolean")
        identity.target(target, external=external)
        if kind == "delta32":
            origin = record["origin"]
            if type(origin) is not int or not 0 <= origin <= 0xffffffff:
                raise ValueError("delta32 origin must be an RV32 address")
            identity.target(origin)
        if kind in ("abs32", "delta32"):
            if not any(s["input_start"] <= offset and offset + 4 <= s["input_start"] + s["size"] for s in data_segments):
                raise ValueError(f"data relocation at {offset:#x} overlaps code or a section boundary")
            expected = target if kind == "abs32" else target - record["origin"]
            if kind == "delta32" and not -(1 << 31) <= expected < (1 << 31):
                raise ValueError(f"delta32 at {offset:#x} target {target:#x} exceeds signed32 width")
            if int.from_bytes(data[offset:offset + 4], "little") != expected & 0xffffffff:
                raise ValueError(f"{kind} relocation at {offset:#x} target {target:#x} disagrees with original bytes")
            claim(offset, 4)
            continue
        inst = instruction(offset)
        claim(offset, inst.length)
        if kind in DIRECT_KINDS.values():
            if DIRECT_KINDS.get(INSTRUCTION_BY_ID[inst.spec_id].format_id) != kind:
                raise ValueError(f"direct relocation at {offset:#x} has inconsistent instruction kind")
            check(inst, target - (base + offset), target)
            direct_offsets.add(offset)
        elif kind in ("pcrel_hi", "abs_hi", "call"):
            instruction(offset, spec="lui" if kind == "abs_hi" else "auipc")
            displacement = target if kind == "abs_hi" else target - (base + offset)
            high, low = fragments(displacement)
            check(inst, high, target)
            if kind != "abs_hi":
                auipc_offsets.add(offset)
            if kind == "pcrel_hi":
                highs[offset] = record
            if kind == "call":
                low_inst = instruction(record["lo"], spec="jalr")
                if inst.values["rd"] == 0 or low_inst.values["rs1"] != inst.values["rd"]:
                    raise ValueError(f"call at {offset:#x} has mismatched HI/LO registers")
                check(low_inst, low, target)
                claim(low_inst.offset, low_inst.length)
        elif kind.startswith("abs_lo"):
            instruction(offset, fmt="I" if kind.endswith("_i") else "S")
            check(inst, fragments(target)[1], target)
        elif kind.startswith("pcrel_lo"):
            instruction(offset, fmt="I" if kind.endswith("_i") else "S")
        else:
            raise ValueError(f"unhandled relocation kind {kind!r}")
    # Resolve low references after every HI is indexed; declaration order is immaterial.
    for record in declarations:
        if record["kind"].startswith("pcrel_lo"):
            hi = highs.get(record["hi"])
            if hi is None or hi["target"] != record["target"] or hi.get("external", False) != record.get("external", False):
                raise ValueError(f"pcrel LO at {record['offset']:#x} has missing or mismatched HI")
            inst, high_inst = by_offset[record["offset"]], by_offset[record["hi"]]
            if high_inst.values["rd"] == 0 or inst.values["rs1"] != high_inst.values["rd"]:
                raise ValueError(f"pcrel LO at {inst.offset:#x} has mismatched HI/LO registers")
            check(inst, fragments(record["target"] - (base + high_inst.offset))[1], record["target"])
    claimed.sort()
    if any(a[1] > b[0] for a, b in zip(claimed, claimed[1:])):
        raise ValueError("duplicate or overlapping relocation patches")
    discovered = []
    for inst in instructions:
        fmt = INSTRUCTION_BY_ID[inst.spec_id].format_id
        if inst.spec_id == "auipc" and inst.offset not in auipc_offsets:
            raise ValueError(f"AUIPC at {inst.offset:#x} lacks pcrel_hi/call relocation metadata")
        if fmt in DIRECT_KINDS and inst.offset not in direct_offsets:
            target = base + inst.offset + inst.values["imm"]
            identity.target(target)
            discovered.append({"offset": inst.offset, "kind": DIRECT_KINDS[fmt], "target": target})
    return (*declarations, *discovered), sites


def repair(records: tuple[dict[str, Any], ...], addresses: AddressMap) -> tuple[dict[int, int], dict[int, bytes]]:
    """Compute final semantic immediates and four-byte LE data replacements.

    Records use source offsets and absolute source addresses. Both returned dicts
    remain keyed by SOURCE file offsets, but values use final OUTPUT addresses
    after alignment. PC-relative HI and LO fragments both use the mapped HI
    instruction PC, never the LO PC, even for nonadjacent pairs. ``fragments``
    rounds the high part to leave a signed low-12 immediate.
    """
    immediates = {}
    words = {}
    for record in records:
        kind, offset = record["kind"], record["offset"]
        target = addresses.target(record["target"], external=record.get("external", False))
        if kind in DIRECT_KINDS.values():
            immediates[offset] = target - addresses.target(addresses.base + offset)
        elif kind == "abs32":
            if not 0 <= target <= 0xffffffff:
                raise ValueError(f"abs32 at {offset:#x} target {target:#x} exceeds 32-bit width")
            words[offset] = target.to_bytes(4, "little")
        elif kind == "delta32":
            delta = target - addresses.target(record["origin"])
            if not -(1 << 31) <= delta < (1 << 31):
                raise ValueError(f"delta32 at {offset:#x} target {target:#x} exceeds signed32 width")
            words[offset] = (delta & 0xffffffff).to_bytes(4, "little")
        else:
            if kind.startswith("abs_"):
                displacement = target
            else:
                high_offset = record["hi"] if kind.startswith("pcrel_lo") else offset
                displacement = target - addresses.target(addresses.base + high_offset)
            high, low = fragments(displacement)
            immediates[offset] = high if kind.endswith("_hi") or kind == "call" else low
            if kind == "call":
                immediates[record["lo"]] = low
    return immediates, words
