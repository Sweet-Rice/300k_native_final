#!/usr/bin/env python3
"""Usage: export_sidecar.py ELF. Build-side RV32 exporter for the randomized lane (no scrambler use).

Writes ``<elf>.bin`` and an ``ad-relocations/2`` ``<elf>.ranges.json`` for a static, unstripped
ELF linked with --emit-relocs --no-relax. Every allocated relocation is resolved and checked
against the linked bytes; anything unknown or ambiguous raises ValueError before writing.
"""
import hashlib
import json
import sys
from pathlib import Path

from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection
from elftools.elf.sections import SymbolTableSection

KINDS = {1: "abs32", 16: "branch", 17: "jal", 18: "call", 19: "call", 23: "pcrel_hi", 24: "pcrel_lo_i",
         25: "pcrel_lo_s", 26: "abs_hi", 27: "abs_lo_i", 28: "abs_lo_s", 44: "rvc_branch", 45: "rvc_jump"}
R_ADD32, R_SUB32, R_ALIGN = 35, 39, 43
DIRECT = ("branch", "jal", "rvc_branch", "rvc_jump")


def _signed(value, width):
    return value - (1 << width) if value & (1 << (width - 1)) else value


def _bits(word, positions):
    return sum(((word >> p) & 1) << i for i, p in enumerate(positions) if p is not None)


def _direct(word, size):
    """(kind, pc offset) of a direct branch or jump, else None."""
    if size == 4 and word & 0x7f == 0x63:
        return "branch", _signed(_bits(word, (None, 8, 9, 10, 11, 25, 26, 27, 28, 29, 30, 7, 31)), 13)
    if size == 4 and word & 0x7f == 0x6f:
        return "jal", _signed(_bits(word, (None, *range(21, 31), 20, *range(12, 20), 31)), 21)
    if size == 2 and word & 3 == 1 and word >> 13 in (1, 5):
        return "rvc_jump", _signed(_bits(word, (None, 3, 4, 5, 11, 2, 7, 6, 9, 10, 8, 12)), 12)
    if size == 2 and word & 3 == 1 and word >> 13 in (6, 7):
        return "rvc_branch", _signed(_bits(word, (None, 3, 4, 10, 11, 2, 5, 6, 12)), 9)
    return None


def export_elf(elf_path):
    """Materialized bytes and the sidecar (offsets from the lowest allocated address; relocation
    targets/origins are absolute addresses)."""
    elf_path = Path(elf_path)
    with elf_path.open("rb") as stream:
        elf = ELFFile(stream)
        if (elf.elfclass != 32 or not elf.little_endian or elf["e_machine"] != "EM_RISCV"
                or elf["e_type"] != "ET_EXEC"):
            raise ValueError("expected a static little-endian RISC-V ELF32 executable")
        if any(s["p_type"] in ("PT_DYNAMIC", "PT_INTERP") for s in elf.iter_segments()):
            raise ValueError("dynamic executables are not supported")
        # Flatten allocated sections by address.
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
        data, alloc_indices = bytes(image), {i for i, _ in alloc}
        # Linear decode: offset -> (word, size).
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
        by_name = {}
        for symbol in symtabs[0].iter_symbols():
            if symbol.name and symbol["st_shndx"] != "SHN_UNDEF":
                by_name.setdefault(symbol.name, set()).add(symbol["st_value"])
        if "_start" not in by_name:
            raise ValueError("missing source entry symbol")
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


def _raw_relocations(elf, alloc_indices, base, limit, size):
    """(offset, type, target, addend, external) of every relocation of an allocated section."""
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


def _records(raw, by_name, instructions, base):
    """Relocation records and alignment sites (offset -> alignment)."""
    highs = {off: (target, external) for off, kind, target, _, external in raw if kind == 23}
    grouped = {}
    for row in raw:
        grouped.setdefault(row[0], []).append(row)
    records, sites = [], {}
    for off, rows in sorted(grouped.items()):
        if sorted(r[1] for r in rows) == [R_ADD32, R_SUB32]:
            plus, minus = (next(r for r in rows if r[1] == k) for k in (R_ADD32, R_SUB32))
            if plus[4] or minus[4]:
                raise ValueError("relative data tables must reference the image")
            records.append(dict(offset=off, kind="delta32", target=plus[2], origin=minus[2]))
            continue
        if len(rows) != 1:
            raise ValueError(f"overlapping relocation declarations at {off:#x}")
        _, kind, target, addend, external = rows[0]
        if kind == R_ALIGN:  # the one aligned instruction boundary the padding reaches
            if addend < 0:
                raise ValueError("invalid R_RISCV_ALIGN addend")
            alignment = 1 << addend.bit_length()
            candidates = {address - base for addresses in by_name.values() for address in addresses
                          if base + off <= address <= base + off + addend
                          and address % alignment == 0 and address - base in instructions}
            candidates = {p for p, a in sites.items() if p in candidates and a >= alignment} or candidates
            if len(candidates) != 1:
                raise ValueError(f"ambiguous R_RISCV_ALIGN at {off:#x}; supply an explicit symbol site")
            boundary = next(iter(candidates))
            sites[boundary] = max(sites.get(boundary, 1), alignment)
            continue
        if kind in (R_ADD32, R_SUB32):
            raise ValueError(f"unpaired ADD32/SUB32 at {off:#x}")
        record = dict(offset=off, kind=KINDS[kind], target=target)
        if kind in (24, 25):  # PC-relative LO resolves through its HI relocation
            hi = target - base
            if hi not in highs:
                raise ValueError(f"PC-relative LO at {off:#x} does not name a HI relocation")
            record.update(hi=hi, target=highs[hi][0])
            external = highs[hi][1]
        if kind in (18, 19):
            record["lo"] = off + 4  # CALL relocates the AUIPC/JALR pair
        if external:
            if record["kind"] not in ("abs32", "abs_hi", "abs_lo_i", "abs_lo_s"):
                raise ValueError("only absolute external/MMIO references may remain fixed")
            record["external"] = True
        records.append(record)
    return records, sites


def _check_records(records, data, instructions, ranges, base):
    """Check every record against the linked bytes, then add assembler-resolved direct transfers."""
    code_ends = {end for _, end in ranges}
    occupied, direct_records = set(), set()
    for record in records:
        off, kind, target_offset = record["offset"], record["kind"], record["target"] - base
        if (not record.get("external") and any(start <= target_offset < end for start, end in ranges)
                and target_offset not in instructions):
            raise ValueError(f"relocation targets an instruction interior at {off:#x}")
        if kind in (*DIRECT, "call") and target_offset not in instructions and target_offset not in code_ends:
            raise ValueError(f"control-flow target is outside source code at {off:#x}")
        spans = _check_data(record, data, instructions) if kind in ("abs32", "delta32") else \
            _check_instruction(record, instructions, base)
        if kind in DIRECT:
            direct_records.add(off)
        for start, size in spans:
            span = set(range(start, start + size))
            if occupied & span:
                raise ValueError(f"duplicate/overlapping patch at {start:#x}")
            occupied.update(span)
    for off, (word, size) in instructions.items():
        direct = _direct(word, size)
        if direct is not None and off not in direct_records:
            if off + direct[1] not in instructions and off + direct[1] not in code_ends:
                raise ValueError(f"direct target outside source code at {off:#x}")
            records.append(dict(offset=off, kind=direct[0], target=base + off + direct[1]))
    covered_hi = {r["offset"] for r in records if r["kind"] in ("pcrel_hi", "call")}
    if any(size == 4 and word & 0x7f == 0x17 and off not in covered_hi for off, (word, size) in instructions.items()):
        raise ValueError("AUIPC use without retained relocation metadata")


def _check_data(record, data, instructions):
    off, kind, target = record["offset"], record["kind"], record["target"]
    if off + 4 > len(data) or any(start < off + 4 and off < start + size for start, (_, size) in instructions.items()):
        raise ValueError(f"data relocation overlaps code at {off:#x}")
    value = target if kind == "abs32" else target - record["origin"]
    if kind == "delta32" and not -(1 << 31) <= value < 1 << 31:
        raise ValueError(f"relative data overflow at {off:#x}")
    if int.from_bytes(data[off:off + 4], "little") != value & 0xffffffff:
        raise ValueError(f"linked {kind} bytes disagree with target at {off:#x}")
    return [(off, 4)]


def _check_instruction(record, instructions, base):
    """Check an instruction relocation's linked fragment(s); returns the patched spans."""
    off, kind, target = record["offset"], record["kind"], record["target"]
    if off not in instructions:
        raise ValueError(f"instruction relocation is not at a code boundary: {off:#x}")
    word, size = instructions[off]
    spans = [(off, size)]
    if kind in DIRECT:
        if _direct(word, size) != (kind, target - base - off):
            raise ValueError(f"linked {kind} instruction disagrees with target at {off:#x}")
        return spans
    opcode = word & 0x7f
    delta = target - base - record.get("hi", off) if kind.startswith("pcrel_") or kind == "call" else target
    high = (delta + 0x800) >> 12
    low = delta - (high << 12)
    if kind in ("pcrel_hi", "abs_hi", "call"):
        if size != 4 or opcode != (0x37 if kind == "abs_hi" else 0x17) or word & 0xfffff000 != (high & 0xfffff) << 12:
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


if __name__ == "__main__":
    elf = Path(sys.argv[1])
    data, metadata = export_elf(elf)
    elf.with_suffix(".bin").write_bytes(data)
    elf.with_suffix(".ranges.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
