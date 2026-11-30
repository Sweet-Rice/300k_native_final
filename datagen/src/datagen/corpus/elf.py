"""ELF32/RISC-V ingest for the ordinary corpus lane: flat image, code ranges, origins.

Input is a static, unstripped RV32 ELF and its GNU ld map. The image holds every allocated
section at ``address - base`` (gaps and NOBITS are zeros). Code is the input sections the map
places in executable output sections, minus ``$d`` data spans, decoded linearly; an undecodable
instruction carves out its sized function (clipped to the input section), else the rest of the
section. Offsets are half-open file offsets into the flat image.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

from datagen.scrambler import analyze_image, decode_instruction
from datagen.scrambler.image import CodeMap

PROJECT = "project"
TOOLCHAIN = "toolchain-lib"


@dataclass(frozen=True)
class InputSection:
    output_section: str
    name: str
    address: int
    size: int
    object: str


@dataclass(frozen=True)
class Carve:
    start: int
    end: int
    object: str
    origin: str
    symbol: str | None
    reason: str


@dataclass
class IngestResult:
    data: bytes
    base_address: int
    code_ranges: list[tuple[int, int]]
    regions: list[dict]
    carves: list[Carve]
    candidate_bytes: int
    instruction_offsets: list[int]  # analyze_image(level=0) instruction offsets, in order

    @property
    def code_bytes(self) -> int:
        return sum(e - s for s, e in self.code_ranges)

    @property
    def carve_fraction(self) -> float:
        carved = sum(c.end - c.start for c in self.carves)
        return carved / self.candidate_bytes if self.candidate_bytes else 0.0

    def origin_bytes(self, origin: str) -> int:
        return sum(r["end"] - r["start"] for r in self.regions if r["origin"] == origin)


def _read_elf(elf_path: str | Path):
    """(image, base, executable (address, size, nobits) sections, symbols or None if stripped)."""
    with open(elf_path, "rb") as stream:
        elf = ELFFile(stream)
        if elf.elfclass != 32 or not elf.little_endian or elf["e_machine"] != "EM_RISCV":
            raise ValueError("expected a little-endian RISC-V ELF32 file")
        if elf["e_type"] != "ET_EXEC":
            raise ValueError("expected a statically linked executable (ET_EXEC)")
        alloc = sorted((s for s in elf.iter_sections() if s["sh_flags"] & 0x2 and s["sh_size"]),
                       key=lambda s: s["sh_addr"])
        if not alloc:
            raise ValueError("no allocated sections")
        base = alloc[0]["sh_addr"]
        limit = max(s["sh_addr"] + s["sh_size"] for s in alloc)
        if limit > 1 << 32:
            raise ValueError("image exceeds the RV32 address space")
        image, executable, cursor = bytearray(limit - base), [], base
        for s in alloc:
            addr, size = s["sh_addr"], s["sh_size"]
            if addr < cursor:
                raise ValueError(f"overlapping allocated section {s.name}")
            nobits = s["sh_type"] == "SHT_NOBITS"
            if not nobits:
                payload = s.data()
                if len(payload) != size:
                    raise ValueError(f"short section data for {s.name}")
                image[addr - base:addr - base + size] = payload
            if s["sh_flags"] & 0x4:
                executable.append((addr, size, nobits))
            cursor = addr + size
        tabs = [s for s in elf.iter_sections() if isinstance(s, SymbolTableSection) and s.name == ".symtab"]
        if len(tabs) != 1:
            return bytes(image), base, executable, None
        mapping, funcs = [], []
        for sym in tabs[0].iter_symbols():
            if sym["st_shndx"] in ("SHN_UNDEF", "SHN_ABS"):
                continue
            name = sym.name
            if name.startswith("$x"):
                mapping.append((sym["st_value"], True))
            elif name == "$d" or name.startswith("$d."):
                mapping.append((sym["st_value"], False))
            elif sym["st_info"]["type"] == "STT_FUNC" and sym["st_size"] > 0:
                funcs.append((sym["st_value"], sym["st_value"] + sym["st_size"], name))
    return bytes(image), base, executable, (sorted(mapping), sorted(funcs))


_OUT_HEAD = re.compile(r"^(\.[^\s]+|[A-Za-z_][^\s]*)(?:\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+).*)?$")
_IN_ONE = re.compile(r"^ (\.[^\s]+|COMMON)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)(?:\s+(.*\S))?\s*$")
_IN_NAME = re.compile(r"^ (\.[^\s]+|COMMON)\s*$")
_IN_REST = re.compile(r"^\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)(?:\s+(.*\S))?\s*$")


def parse_linker_map(text: str) -> list[InputSection]:
    """Input-section placements (non-empty) from the memory-map part of a GNU ld ``-Map`` file;
    a long section name may sit alone on its line."""
    marker = "Linker script and memory map"
    idx = text.find(marker)
    if idx < 0:
        raise ValueError("not a GNU ld map file (no memory map section)")
    lines = text[idx + len(marker):].splitlines()
    result: list[InputSection] = []
    output = None
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        if not line[0].isspace():
            m = _OUT_HEAD.match(line)
            output = m.group(1) if m else None
            continue
        if output is None:
            continue
        m = _IN_ONE.match(line)
        if not m:
            m = _IN_NAME.match(line)
            rest = _IN_REST.match(lines[i]) if m and i < len(lines) else None
            if not rest:
                continue
            i += 1
            m = (m.group(1), *rest.groups())
        else:
            m = m.groups()
        name, addr, size, obj = m[0], int(m[1], 16), int(m[2], 16), m[3]
        if size:
            result.append(InputSection(output, name, addr, size, obj or "<linker>"))
    return result


def object_label(path: str) -> str:
    """Strip directories from a map object path: ``/x/libc.a(libc_a-exit.o)`` -> ``libc.a(libc_a-exit.o)``."""
    head, sep, member = path.partition("(")
    return head.replace("\\", "/").rsplit("/", 1)[-1] + sep + member


def _code_spans(sec_start: int, sec_end: int, mapping: list[tuple[int, bool]]) -> list[tuple[int, int]]:
    """Split an input section by the mapping symbols at or inside it (code unless one at its start says data)."""
    state = True
    for addr, is_code in mapping:
        if addr == sec_start:
            state = is_code
    spans, cur = [], sec_start
    for addr, is_code in mapping:
        if sec_start < addr < sec_end and is_code != state:
            if state and cur < addr:
                spans.append((cur, addr))
            state, cur = is_code, addr
    if state and cur < sec_end:
        spans.append((cur, sec_end))
    return spans


def ingest_elf(elf_path: str | Path, map_path: str | Path, is_project_object: Callable[[str], bool], *,
               max_carve_fraction: float = 0.02) -> IngestResult:
    """Flatten ``elf_path`` and derive validated code ranges, carve-outs and origins.

    ``is_project_object`` gets the map's object path. Raises ValueError when analyze_image
    rejects the ranges or carve-outs exceed ``max_carve_fraction`` of the candidate bytes.
    """
    data, base, executable, symbols = _read_elf(elf_path)
    if any(nobits for _, _, nobits in executable):
        raise ValueError("executable NOBITS section")
    inputs = parse_linker_map(Path(map_path).read_text(encoding="utf-8", errors="replace"))
    sections = sorted((sec for sec in inputs if any(
        a <= sec.address and sec.address + sec.size <= a + n for a, n, _ in executable)), key=lambda sec: sec.address)
    for a, b in zip(sections, sections[1:]):
        if a.address + a.size > b.address:
            raise ValueError(f"overlapping input sections at {b.address:#x}")
    if symbols is None:
        raise ValueError("an unstripped .symtab is required")
    mapping, funcs = symbols
    pieces: list[tuple[int, int, str, str]] = []  # (start, end, origin, object)
    carves: list[Carve] = []
    candidate_bytes = 0
    for sec in sections:
        origin = PROJECT if is_project_object(sec.object) else TOOLCHAIN
        label = object_label(sec.object)
        s0, s1 = sec.address - base, sec.address + sec.size - base
        if s0 % 2 or s1 % 2:
            raise ValueError(f"input section {sec.name} in {label} is not 2-byte aligned")
        for start, end in _code_spans(sec.address, sec.address + sec.size, mapping):
            start, end = start - base, end - base
            if start % 2 or end % 2:
                raise ValueError(f"code span {start:#x}:{end:#x} in {label} is not 2-byte aligned")
            candidate_bytes += end - start
            for ps, pe, carve in _scan(data, start, end, s0, s1, funcs, base):
                if carve is None:
                    pieces.append((ps, pe, origin, label))
                else:
                    carves.append(Carve(ps, pe, label, origin, *carve))
    if not pieces:
        raise ValueError("no decodable code")
    regions: list[dict] = []
    ranges: list[tuple[int, int]] = []
    for start, end, origin, obj in pieces:  # join touching pieces
        last = regions[-1] if regions else None
        if last and last["end"] == start and last["origin"] == origin and last["object"] == obj:
            last["end"] = end
        else:
            regions.append({"start": start, "end": end, "origin": origin, "object": obj})
        if ranges and ranges[-1][1] == start:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))
    analysis = analyze_image(data, CodeMap(code_ranges=tuple(ranges), base_address=base), level=0)
    result = IngestResult(data, base, ranges, regions, carves, candidate_bytes,
                          [inst.offset for inst in analysis.instructions])
    if result.carve_fraction > max_carve_fraction:
        raise ValueError(f"carve-outs cover {result.carve_fraction:.2%} of candidate code "
                         f"(limit {max_carve_fraction:.2%})")
    return result


def _scan(data: bytes, start: int, end: int, sec_start: int, sec_end: int,
          funcs: list[tuple[int, int, str]], base: int):
    """Yield (start, end, None) code pieces and (start, end, (symbol, reason)) carve-outs."""
    cur = pos = start
    boundaries = [start]
    while pos < end:
        try:
            pos += decode_instruction(data, pos, end).length
            boundaries.append(pos)
            continue
        except ValueError as exc:
            reason = str(exc)
        symbol, cs, ce = None, sec_start, sec_end
        for fs, fe, name in funcs:
            if fs <= pos + base < fe:
                symbol, cs, ce = name, max(fs - base, sec_start), min(fe - base, sec_end)
                break
        cs, ce = max(cs, cur), min(ce, end)
        cs = max(b for b in boundaries if b <= max(cs, cur))  # an instruction boundary already reached
        if ce <= pos:
            ce = end
        if cur < cs:
            yield cur, cs, None
        yield cs, ce, (symbol, reason)
        cur = pos = ce
        boundaries = [ce]
    if cur < end:
        yield cur, end, None


def sidecar(result: IngestResult, corpus: dict) -> dict:
    """Ordinary-lane sidecar; ``corpus`` (group, project, isa, opt, randomize_ok, provenance)
    gains ``excluded_ranges`` and ``regions`` from ``result``."""
    meta = dict(corpus)
    meta["excluded_ranges"] = [[c.start, c.end] for c in result.carves]
    meta["regions"] = [dict(r) for r in result.regions]
    meta.setdefault("randomize_ok", False)
    return {"code_ranges": [f"{s:#x}:{e:#x}" for s, e in result.code_ranges],
            "base_address": result.base_address, "corpus": meta}


_OBJDUMP_LINE = re.compile(r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2,8}\s)+)\s*(\S+)")


def objdump_instruction_offsets(text: str, base: int, ranges: Iterable[tuple[int, int]]) -> list[int]:
    """File offsets of the instructions (not data directives) ``objdump -d`` prints inside ``ranges``."""
    spans = sorted(ranges)
    out = []
    for line in text.splitlines():
        m = _OBJDUMP_LINE.match(line)
        if m and not m.group(3).startswith("."):
            off = int(m.group(1), 16) - base
            if any(s <= off < e for s, e in spans):
                out.append(off)
    return out
