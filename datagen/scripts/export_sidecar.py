#!/usr/bin/env python3
"""Build-side ELF32/RISC-V exporter; no dependency on the production scrambler.

Input must be static, unstripped, non-PIE and linked with --emit-relocs --no-relax. Writes
``<elf>.bin`` and an ``ad-relocations/2`` ``<elf>.ranges.json``. Every loadable relocation is
resolved and checked against the final linked bytes; unknown relocations and ambiguous retained
alignment records fail closed (ValueError before either file is written).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection
from elftools.elf.sections import SymbolTableSection

# ELF psABI numbers, kept independent of runtime relocation code.
KINDS = {1: "abs32", 16: "branch", 17: "jal", 18: "call", 19: "call",
         23: "pcrel_hi", 24: "pcrel_lo_i", 25: "pcrel_lo_s", 26: "abs_hi",
         27: "abs_lo_i", 28: "abs_lo_s", 44: "rvc_branch", 45: "rvc_jump"}
R_ADD32, R_SUB32, R_ALIGN = 35, 39, 43


def _signed(value: int, width: int) -> int:
    return value - (1 << width) if value & (1 << (width - 1)) else value


def _direct(word: int, size: int) -> tuple[str, int] | None:
    """(kind, pc offset) of a direct branch or jump, else None."""
    if size == 4:
        if word & 0x7f == 0x63:
            bits = ((word >> 31) << 12 | ((word >> 7) & 1) << 11 |
                    ((word >> 25) & 63) << 5 | ((word >> 8) & 15) << 1)
            return "branch", _signed(bits, 13)
        if word & 0x7f == 0x6f:
            bits = ((word >> 31) << 20 | ((word >> 12) & 255) << 12 |
                    ((word >> 20) & 1) << 11 | ((word >> 21) & 1023) << 1)
            return "jal", _signed(bits, 21)
    elif word & 3 == 1:
        funct = word >> 13
        if funct in (1, 5):
            positions = (None, 3, 4, 5, 11, 2, 7, 6, 9, 10, 8, 12)
            bits = sum(((word >> p) & 1) << i for i, p in enumerate(positions) if p is not None)
            return "rvc_jump", _signed(bits, 12)
        if funct in (6, 7):
            positions = (None, 3, 4, 10, 11, 2, 5, 6, 12)
            bits = sum(((word >> p) & 1) << i for i, p in enumerate(positions) if p is not None)
            return "rvc_branch", _signed(bits, 9)
    return None


def export_elf(elf_path: str | Path) -> tuple[bytes, dict]:
    """Return materialized bytes and an ``ad-relocations/2`` source-image sidecar.

    Ranges, section bounds and patch sites are offsets from the lowest allocated address;
    relocation targets/origins are absolute source addresses. The build guarantees complete
    retained relocations and no baked-in code-address arithmetic; ELF inspection cannot prove it.
    """
    elf_path = Path(elf_path)
    with elf_path.open("rb") as stream:
        elf = ELFFile(stream)
        if (elf.elfclass != 32 or not elf.little_endian or elf["e_machine"] != "EM_RISCV"
                or elf["e_type"] != "ET_EXEC"):
            raise ValueError("expected a static little-endian RISC-V ELF32 executable")
        if any(s["p_type"] in ("PT_DYNAMIC", "PT_INTERP") for s in elf.iter_segments()):
            raise ValueError("dynamic executables are not supported")
        data, base, limit, sections, ranges, alloc_indices = _flatten(elf)
        instructions = _decode(data, ranges)
        by_name = _symbols_by_name(elf)
        raw = _raw_relocations(elf, alloc_indices, base, limit, len(data))
        records, sites = _records(raw, by_name, instructions, base)
    _check_records(records, data, instructions, ranges, base)
    metadata = dict(
        relocation_format="ad-relocations/2", relocations_complete=True, alignments_complete=True,
        base_address=base, image_sha256=hashlib.sha256(data).hexdigest(), code_ranges=ranges,
        sections=sections, relocations=sorted(records, key=lambda r: (r["offset"], r["kind"])),
        alignment_sites=[dict(offset=p, alignment=a) for p, a in sorted(sites.items())],
        provenance=dict(elf_sha256=hashlib.sha256(elf_path.read_bytes()).hexdigest(), entry=elf_path.name),
    )
    return data, metadata


def _flatten(elf: ELFFile):
    """Allocated sections by address: (data, base, limit, sections, code ranges, section indices)."""
    alloc = sorted(((i, s) for i, s in enumerate(elf.iter_sections()) if s["sh_flags"] & 2 and s["sh_size"]),
                   key=lambda row: row[1]["sh_addr"])
    if not alloc or any(s["sh_type"] not in ("SHT_PROGBITS", "SHT_NOBITS") for _, s in alloc):
        raise ValueError("missing or unsupported allocated sections")
    base = alloc[0][1]["sh_addr"]
    limit = max(s["sh_addr"] + s["sh_size"] for _, s in alloc)
    if limit > 1 << 32:
        raise ValueError("image exceeds RV32 address space")
    image = bytearray(limit - base)
    sections, ranges, cursor = [], [], 0
    for _, section in alloc:
        start, end = section["sh_addr"] - base, section["sh_addr"] - base + section["sh_size"]
        alignment = max(1, section["sh_addralign"])
        if start < cursor or alignment & (alignment - 1) or (base + start) % alignment:
            raise ValueError(f"overlapping or misaligned allocated section {section.name}")
        if cursor < start:
            sections.append(dict(start=cursor, end=start, alignment=1, kind="zero"))
        kind = "code" if section["sh_flags"] & 4 else "zero" if section["sh_type"] == "SHT_NOBITS" else "data"
        sections.append(dict(start=start, end=end, alignment=alignment, kind=kind))
        if section["sh_type"] != "SHT_NOBITS":
            image[start:end] = section.data()
        if kind == "code":
            if start % 2 or end % 2:
                raise ValueError("executable sections must contain complete 16-bit parcels")
            ranges.append([start, end])
        cursor = end
    return bytes(image), base, limit, sections, ranges, {i for i, _ in alloc}


def _decode(data: bytes, ranges: list[list[int]]) -> dict[int, tuple[int, int]]:
    """offset -> (word, size) of every instruction in the code ranges (linear decode)."""
    instructions = {}
    for start, end in ranges:
        pos = start
        while pos < end:
            half = int.from_bytes(data[pos:pos + 2], "little")
            size = 2 if half & 3 != 3 else 4
            if pos + size > end or (size == 4 and half & 31 == 31):
                raise ValueError(f"unsupported/truncated source instruction at {pos:#x}")
            instructions[pos] = (int.from_bytes(data[pos:pos + size], "little"), size)
            pos += size
    return instructions


def _symbols_by_name(elf: ELFFile) -> dict[str, set[int]]:
    symtabs = [s for s in elf.iter_sections() if isinstance(s, SymbolTableSection) and s.name == ".symtab"]
    if len(symtabs) != 1:
        raise ValueError("an unstripped .symtab is required")
    by_name: dict[str, set[int]] = {}
    for symbol in symtabs[0].iter_symbols():
        if symbol.name and symbol["st_shndx"] != "SHN_UNDEF":
            by_name.setdefault(symbol.name, set()).add(symbol["st_value"])
    if "_start" not in by_name:
        raise ValueError("missing source entry symbol")
    return by_name


def _raw_relocations(elf: ELFFile, alloc_indices: set[int], base: int, limit: int, size: int) -> list[tuple]:
    """(offset, type, target, addend, external) of every relocation of an allocated section.

    A relocation-free static program legitimately has none; AUIPC and direct transfers are
    still cross-checked later, and unknown allocated relocations are never dropped.
    """
    raw = []
    for relsec in elf.iter_sections():
        if not isinstance(relsec, RelocationSection) or relsec["sh_info"] not in alloc_indices:
            continue
        if not relsec.is_RELA():
            raise ValueError("RISC-V build must retain explicit RELA addends")
        table = elf.get_section(relsec["sh_link"])
        if not isinstance(table, SymbolTableSection):
            raise ValueError("relocation symbol table was lost")
        for relocation in relsec.iter_relocations():
            kind, off = relocation["r_info_type"], relocation["r_offset"] - base
            if kind == 0:
                continue
            if not 0 <= off < size:
                raise ValueError(f"allocated relocation outside image at {off:#x}")
            if kind == R_ALIGN:
                raw.append((off, kind, None, relocation["r_addend"], False))
                continue
            if kind not in KINDS and kind not in (R_ADD32, R_SUB32):
                raise ValueError(f"unsupported allocated relocation type {kind} at {off:#x}")
            symbol = table.get_symbol(relocation["r_info_sym"])
            if symbol["st_shndx"] == "SHN_UNDEF":
                raise ValueError(f"undefined relocation target {symbol.name!r} at {off:#x}")
            target = symbol["st_value"] + relocation["r_addend"]
            external = not base <= target <= limit
            if external and symbol["st_shndx"] != "SHN_ABS":
                raise ValueError(f"nonabsolute external target at {off:#x}")
            raw.append((off, kind, target, relocation["r_addend"], external))
    return raw


def _records(raw: list[tuple], by_name: dict[str, set[int]], instructions: dict, base: int):
    """Relocation records and alignment sites (offset -> alignment) from the raw relocations."""
    # Resolve low PC-relative labels through HI relocation addresses, not LO symbols.
    highs = {off: (target, external) for off, kind, target, _, external in raw if kind == 23}
    grouped: dict[int, list[tuple]] = {}
    for row in raw:
        grouped.setdefault(row[0], []).append(row)
    records, sites = [], {}
    for off, rows in sorted(grouped.items()):
        if sorted(r[1] for r in rows) == [R_ADD32, R_SUB32]:
            plus = next(r for r in rows if r[1] == R_ADD32)
            minus = next(r for r in rows if r[1] == R_SUB32)
            if plus[4] or minus[4]:
                raise ValueError("relative data tables must reference the image")
            records.append(dict(offset=off, kind="delta32", target=plus[2], origin=minus[2]))
            continue
        if len(rows) != 1:
            raise ValueError(f"overlapping relocation declarations at {off:#x}")
        _, kind, target, addend, external = rows[0]
        if kind == R_ALIGN:
            boundary, alignment = _align_site(off, addend, by_name, instructions, sites, base)
            sites[boundary] = max(sites.get(boundary, 1), alignment)
            continue
        if kind in (R_ADD32, R_SUB32):
            raise ValueError(f"unpaired ADD32/SUB32 at {off:#x}")
        record: dict = dict(offset=off, kind=KINDS[kind], target=target)
        if kind in (24, 25):
            hi = target - base
            if hi not in highs:
                raise ValueError(f"PC-relative LO at {off:#x} does not name a HI relocation")
            record.update(hi=hi, target=highs[hi][0])
            external = highs[hi][1]
        if kind in (18, 19):
            record["lo"] = off + 4  # ELF CALL relocates the AUIPC/JALR eight-byte pair.
        if external:
            if record["kind"] not in ("abs32", "abs_hi", "abs_lo_i", "abs_lo_s"):
                raise ValueError("only absolute external/MMIO references may remain fixed")
            record["external"] = True
        records.append(record)
    return records, sites


def _align_site(off: int, addend: int, by_name: dict, instructions: dict, sites: dict, base: int) -> tuple[int, int]:
    """The one aligned instruction boundary an R_RISCV_ALIGN at ``off`` pads up to."""
    if addend < 0:
        raise ValueError("invalid R_RISCV_ALIGN addend")
    alignment = 1 << addend.bit_length()
    candidates = {address - base for addresses in by_name.values() for address in addresses
                  if base + off <= address <= base + off + addend
                  and address % alignment == 0 and address - base in instructions}
    explicit = {p for p, a in sites.items() if p in candidates and a >= alignment}
    candidates = explicit or candidates
    if len(candidates) != 1:
        raise ValueError(f"ambiguous R_RISCV_ALIGN at {off:#x}; supply an explicit symbol site")
    return next(iter(candidates)), alignment


def _check_records(records: list[dict], data: bytes, instructions: dict, ranges: list, base: int) -> None:
    """Check every record against the linked bytes, then add the assembler-resolved direct transfers."""
    code_ends = {end for _, end in ranges}
    occupied: set[int] = set()
    direct_records = set()
    for record in records:
        off, kind, target_offset = record["offset"], record["kind"], record["target"] - base
        if (not record.get("external") and any(start <= target_offset < end for start, end in ranges)
                and target_offset not in instructions):
            raise ValueError(f"relocation targets an instruction interior at {off:#x}")
        if kind in ("branch", "jal", "rvc_branch", "rvc_jump", "call"):
            if target_offset not in instructions and target_offset not in code_ends:
                raise ValueError(f"control-flow target is outside source code at {off:#x}")
        if kind in ("abs32", "delta32"):
            spans = _check_data(record, data, instructions)
        else:
            spans = _check_instruction(record, instructions, base)
            if kind in ("branch", "jal", "rvc_branch", "rvc_jump"):
                direct_records.add(off)
        for start, size in spans:
            span = set(range(start, start + size))
            if occupied & span:
                raise ValueError(f"duplicate/overlapping patch at {start:#x}")
            occupied.update(span)
    # Assembler-resolved local branches need repair even without ELF relocations.
    for off, (word, size) in instructions.items():
        direct = _direct(word, size)
        if direct is not None and off not in direct_records:
            kind, delta = direct
            if off + delta not in instructions and off + delta not in code_ends:
                raise ValueError(f"direct target outside source code at {off:#x}")
            records.append(dict(offset=off, kind=kind, target=base + off + delta))
    covered_hi = {r["offset"] for r in records if r["kind"] in ("pcrel_hi", "call")}
    if any(size == 4 and word & 0x7f == 0x17 and off not in covered_hi for off, (word, size) in instructions.items()):
        raise ValueError("AUIPC use without retained relocation metadata")


def _check_data(record: dict, data: bytes, instructions: dict) -> list[tuple[int, int]]:
    off, kind, target = record["offset"], record["kind"], record["target"]
    if off + 4 > len(data) or any(start < off + 4 and off < start + size
                                  for start, (_, size) in instructions.items()):
        raise ValueError(f"data relocation overlaps code at {off:#x}")
    value = target if kind == "abs32" else target - record["origin"]
    if kind == "delta32" and not -(1 << 31) <= value < 1 << 31:
        raise ValueError(f"relative data overflow at {off:#x}")
    if int.from_bytes(data[off:off + 4], "little") != value & 0xffffffff:
        raise ValueError(f"linked {kind} bytes disagree with target at {off:#x}")
    return [(off, 4)]


def _check_instruction(record: dict, instructions: dict, base: int) -> list[tuple[int, int]]:
    """Check an instruction relocation's linked fragment(s); returns the patched spans."""
    off, kind, target = record["offset"], record["kind"], record["target"]
    if off not in instructions:
        raise ValueError(f"instruction relocation is not at a code boundary: {off:#x}")
    word, size = instructions[off]
    spans = [(off, size)]
    if kind in ("branch", "jal", "rvc_branch", "rvc_jump"):
        if _direct(word, size) != (kind, target - base - off):
            raise ValueError(f"linked {kind} instruction disagrees with target at {off:#x}")
        return spans
    opcode = word & 0x7f
    delta = target - base - record.get("hi", off) if kind.startswith("pcrel_") or kind == "call" else target
    high = (delta + 0x800) >> 12
    low = delta - (high << 12)
    if kind in ("pcrel_hi", "abs_hi", "call"):
        expected = 0x37 if kind == "abs_hi" else 0x17
        if size != 4 or opcode != expected or word & 0xfffff000 != (high & 0xfffff) << 12:
            raise ValueError(f"linked HI fragment disagrees with target at {off:#x}")
    if kind == "call":
        lo = record["lo"]
        lower, lo_size = instructions.get(lo, (0, 0))
        if (lo_size != 4 or lower & 0x707f != 0x67 or
                (lower >> 15) & 31 != (word >> 7) & 31 or _signed(lower >> 20, 12) != low):
            raise ValueError(f"linked CALL LO fragment disagrees at {lo:#x}")
        spans.append((lo, 4))
    elif kind.endswith("_lo_i"):
        if size != 4 or opcode not in (0x03, 0x13, 0x67) or _signed(word >> 20, 12) != low:
            raise ValueError(f"linked I LO fragment disagrees at {off:#x}")
    elif kind.endswith("_lo_s"):
        if size != 4 or opcode != 0x23 or _signed(((word >> 25) << 5) | ((word >> 7) & 31), 12) != low:
            raise ValueError(f"linked S LO fragment disagrees at {off:#x}")
    return spans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    args = parser.parse_args()
    data, metadata = export_elf(args.elf)
    args.elf.with_suffix(".bin").write_bytes(data)
    args.elf.with_suffix(".ranges.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
