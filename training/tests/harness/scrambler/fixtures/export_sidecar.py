#!/usr/bin/env python3
"""Build-side ELF32/RISC-V exporter; no dependency on the production scrambler.

Input must be static, unstripped, non-PIE and linked with --emit-relocs --no-relax.
Every loadable relocation is resolved and checked against the final linked bytes.
Unknown relocations and ambiguous retained alignment records fail closed.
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


def _signed(value: int, width: int) -> int:
    return value - (1 << width) if value & (1 << (width - 1)) else value


def _integer(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{label} must be an integer")
    return int(value, 0) if isinstance(value, str) else value


def _power_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def _direct(word: int, size: int) -> tuple[str, int] | None:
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


def export_elf(elf_path: str | Path, alignment_sites=()) -> tuple[bytes, dict]:
    """Return materialized bytes and an ``ad-relocations/2`` source-image sidecar.

    ``alignment_sites`` contains build declarations ``{symbol, alignment}``, not
    flat offsets. Symbols must resolve uniquely to aligned instruction boundaries.
    Returned ranges, section bounds and patch sites are offsets from the lowest
    allocated address; relocation targets/origins are absolute source addresses.

    The build guarantees complete retained relocations/alignment declarations and
    no baked-in code-address arithmetic; ELF inspection cannot prove that promise.
    Unsupported/undefined relocations, ambiguous alignment or mismatched linked
    instruction/data fragments raise ``ValueError`` before either output is written.
    """
    elf_path = Path(elf_path)
    with elf_path.open("rb") as stream:
        elf = ELFFile(stream)
        if (elf.elfclass != 32 or not elf.little_endian or elf["e_machine"] != "EM_RISCV"
                or elf["e_type"] != "ET_EXEC"):
            raise ValueError("expected a static little-endian RISC-V ELF32 executable")
        if any(s["p_type"] in ("PT_DYNAMIC", "PT_INTERP") for s in elf.iter_segments()):
            raise ValueError("dynamic executables are not supported")
        alloc = [(i, s) for i, s in enumerate(elf.iter_sections())
                 if s["sh_flags"] & 2 and s["sh_size"]]
        alloc.sort(key=lambda row: row[1]["sh_addr"])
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
            if start < cursor or not _power_two(alignment) or (base + start) % alignment:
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
        data = bytes(image)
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
        symtabs = [s for s in elf.iter_sections() if isinstance(s, SymbolTableSection) and s.name == ".symtab"]
        if len(symtabs) != 1:
            raise ValueError("an unstripped .symtab is required")
        symbols = list(symtabs[0].iter_symbols())
        by_name = {}
        for symbol in symbols:
            if symbol.name and symbol["st_shndx"] != "SHN_UNDEF":
                by_name.setdefault(symbol.name, set()).add(symbol["st_value"])
        if "_start" not in by_name:
            raise ValueError("missing source entry symbol")
        allocated_indices = {i for i, _ in alloc}
        raw = []
        for relsec in elf.iter_sections():
            if not isinstance(relsec, RelocationSection) or relsec["sh_info"] not in allocated_indices:
                continue
            if not relsec.is_RELA():
                raise ValueError("RISC-V build must retain explicit RELA addends")
            table = elf.get_section(relsec["sh_link"])
            if not isinstance(table, SymbolTableSection):
                raise ValueError("relocation symbol table was lost")
            for relocation in relsec.iter_relocations():
                kind = relocation["r_info_type"]
                off = relocation["r_offset"] - base
                if kind == 0:
                    continue
                if not 0 <= off < len(data):
                    raise ValueError(f"allocated relocation outside image at {off:#x}")
                if kind == 43:
                    raw.append((off, kind, None, relocation["r_addend"], False))
                    continue
                if kind not in KINDS and kind not in (35, 39):
                    raise ValueError(f"unsupported allocated relocation type {kind} at {off:#x}")
                symbol = table.get_symbol(relocation["r_info_sym"])
                if symbol["st_shndx"] == "SHN_UNDEF":
                    raise ValueError(f"undefined relocation target {symbol.name!r} at {off:#x}")
                target = symbol["st_value"] + relocation["r_addend"]
                external = not base <= target <= limit
                if external and symbol["st_shndx"] != "SHN_ABS":
                    raise ValueError(f"nonabsolute external target at {off:#x}")
                raw.append((off, kind, target, relocation["r_addend"], external))
        # A relocation-free static program legitimately has no relocation sections.
        # Completeness is a source-build guarantee; AUIPC and direct transfers are still
        # cross-checked/discovered below, and allocated unknown relocations are never dropped.

        # Resolve low PC-relative labels through HI relocation addresses, not LO symbols.
        highs = {off: (target, external) for off, kind, target, _, external in raw if kind == 23}
        grouped = {}
        for row in raw:
            grouped.setdefault(row[0], []).append(row)
        records, sites = [], {}
        for site in alignment_sites:
            if not isinstance(site, dict) or set(site) != {"symbol", "alignment"}:
                raise ValueError("alignment site must contain symbol and alignment")
            addresses = by_name.get(site["symbol"], set())
            alignment = _integer(site["alignment"], "alignment")
            if len(addresses) != 1 or not _power_two(alignment):
                raise ValueError(f"unresolved/ambiguous alignment site {site!r}")
            offset = next(iter(addresses)) - base
            if offset not in instructions or (base + offset) % alignment:
                raise ValueError(f"alignment site is not an aligned instruction: {site!r}")
            sites[offset] = max(sites.get(offset, 1), alignment)
        for off, rows in sorted(grouped.items()):
            types = sorted(r[1] for r in rows)
            if types == [35, 39]:
                plus = next(r for r in rows if r[1] == 35)
                minus = next(r for r in rows if r[1] == 39)
                if plus[4] or minus[4]:
                    raise ValueError("relative data tables must reference the image")
                records.append(dict(offset=off, kind="delta32", target=plus[2], origin=minus[2]))
                continue
            if len(rows) != 1:
                raise ValueError(f"overlapping relocation declarations at {off:#x}")
            _, kind, target, addend, external = rows[0]
            if kind == 43:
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
                boundary = next(iter(candidates))
                sites[boundary] = max(sites.get(boundary, 1), alignment)
                continue
            if kind in (35, 39):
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

    # Independent instruction equations check every declaration before either file is written.
    occupied = set()
    direct_records = {}
    for record in records:
        off, kind, target = record["offset"], record["kind"], record["target"]
        target_offset = target - base
        if (not record.get("external") and
                any(start <= target_offset < end for start, end in ranges) and
                target_offset not in instructions):
            raise ValueError(f"relocation targets an instruction interior at {off:#x}")
        if kind in ("branch", "jal", "rvc_branch", "rvc_jump", "call"):
            if target_offset not in instructions and target_offset not in {end for _, end in ranges}:
                raise ValueError(f"control-flow target is outside source code at {off:#x}")
        if kind in ("abs32", "delta32"):
            if off + 4 > len(data) or any(
                start < off + 4 and off < start + size for start, (_, size) in instructions.items()
            ):
                raise ValueError(f"data relocation overlaps code at {off:#x}")
            value = target if kind == "abs32" else target - record["origin"]
            if kind == "delta32" and not -(1 << 31) <= value < 1 << 31:
                raise ValueError(f"relative data overflow at {off:#x}")
            if int.from_bytes(data[off:off + 4], "little") != value & 0xffffffff:
                raise ValueError(f"linked {kind} bytes disagree with target at {off:#x}")
            spans = [(off, 4)]
        else:
            if off not in instructions:
                raise ValueError(f"instruction relocation is not at a code boundary: {off:#x}")
            word, size = instructions[off]
            spans = [(off, size)]
            if kind in ("branch", "jal", "rvc_branch", "rvc_jump"):
                decoded = _direct(word, size)
                if decoded != (kind, target - base - off):
                    raise ValueError(f"linked {kind} instruction disagrees with target at {off:#x}")
                direct_records[off] = record
            else:
                opcode = word & 0x7f
                delta = target - base - (record.get("hi", off)) if kind.startswith("pcrel_") or kind == "call" else target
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
                    value = ((word >> 25) << 5) | ((word >> 7) & 31)
                    if size != 4 or opcode != 0x23 or _signed(value, 12) != low:
                        raise ValueError(f"linked S LO fragment disagrees at {off:#x}")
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
            target = base + off + delta
            if target - base not in instructions and target - base not in {end for _, end in ranges}:
                raise ValueError(f"direct target outside source code at {off:#x}")
            records.append(dict(offset=off, kind=kind, target=target))
    covered_hi = {r["offset"] for r in records if r["kind"] in ("pcrel_hi", "call")}
    if any(size == 4 and word & 0x7f == 0x17 and off not in covered_hi
           for off, (word, size) in instructions.items()):
        raise ValueError("AUIPC use without retained relocation metadata")
    metadata = dict(
        relocation_format="ad-relocations/2", relocations_complete=True, alignments_complete=True,
        base_address=base, image_sha256=hashlib.sha256(data).hexdigest(), code_ranges=ranges,
        sections=sections, relocations=sorted(records, key=lambda r: (r["offset"], r["kind"])),
        alignment_sites=[dict(offset=p, alignment=a) for p, a in sorted(sites.items())],
        provenance=dict(elf_sha256=hashlib.sha256(elf_path.read_bytes()).hexdigest(),
                        entry=elf_path.name),
    )
    return data, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    parser.add_argument("--alignment-sites", type=json.loads, default=[])
    args = parser.parse_args()
    data, metadata = export_elf(args.elf, args.alignment_sites)
    args.elf.with_suffix(".bin").write_bytes(data)
    args.elf.with_suffix(".ranges.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
