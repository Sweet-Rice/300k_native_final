"""ELF32/RISC-V ingest for the ordinary corpus lane: flat image, code ranges, origins.

Input is a static, unstripped RV32 ELF linked by ``scripts/build_corpus.py`` plus its
GNU ld map file. Output is what the scrambler's ordinary levels consume (a flat
``.bin`` and ``code_ranges``/``base_address``) and the corpus metadata other corpus
scripts read from the sidecar's ``corpus`` key.

Image layout (``objcopy -O binary`` semantics, extended):
  * Every allocated section with nonzero size is placed at ``address - base`` where
    ``base`` is the lowest allocated section address (``base_address`` in the sidecar).
  * Gaps between allocated sections are materialized as zero bytes.
  * ``SHT_NOBITS`` sections (``.bss``/``.sbss``) are materialized as zero bytes too,
    including trailing ones, so the image covers the program's whole static footprint.
    This matches the scrambler's reference exporter, so an ELF exported by either
    path has identical offsets.

Code ranges:
  * Candidates are the input sections the linker map places inside executable output
    sections. Linker fill between input sections (zero padding, not instructions) is
    never code.
  * Inside an input section, RISC-V mapping symbols switch between code (``$x...``)
    and data (``$d``); data spans are left out of the ranges.
  * Each candidate is decoded linearly with the scrambler's own source decoder. A
    failing instruction (CSR, F/D, A, privileged, reserved, truncated) carves out the
    enclosing function (sized ``STT_FUNC`` symbol, clipped to the input section) or,
    without one, the whole input section. Carve-outs are recorded as
    ``excluded_ranges``; images whose carve-outs exceed ``max_carve_fraction`` of the
    candidate bytes are rejected by the caller.

All offsets in results are file offsets into the flat image (half-open ``[start, end)``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

from datagen.scrambler import analyze_image, decode_instruction
from datagen.scrambler.image import CodeMap

__all__ = [
    "Carve",
    "FlatImage",
    "IngestResult",
    "InputSection",
    "flatten_elf",
    "ingest_elf",
    "object_label",
    "objdump_instruction_offsets",
    "parse_linker_map",
    "sidecar",
]

PROJECT = "project"
TOOLCHAIN = "toolchain-lib"


@dataclass(frozen=True)
class AllocSection:
    name: str
    address: int
    size: int
    nobits: bool
    executable: bool


@dataclass(frozen=True)
class FlatImage:
    data: bytes
    base_address: int
    sections: tuple[AllocSection, ...]


@dataclass(frozen=True)
class InputSection:
    """One input section placed by the linker (from the map file)."""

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
    instruction_count: int
    sections: tuple[AllocSection, ...] = field(default=())

    @property
    def code_bytes(self) -> int:
        return sum(e - s for s, e in self.code_ranges)

    @property
    def carved_bytes(self) -> int:
        return sum(c.end - c.start for c in self.carves)

    @property
    def carve_fraction(self) -> float:
        return self.carved_bytes / self.candidate_bytes if self.candidate_bytes else 0.0

    def origin_bytes(self, origin: str) -> int:
        return sum(r["end"] - r["start"] for r in self.regions if r["origin"] == origin)

    @property
    def excluded_ranges(self) -> list[list[int]]:
        return [[c.start, c.end] for c in self.carves]


# --------------------------------------------------------------------------- flatten

def _open_elf(stream) -> ELFFile:
    elf = ELFFile(stream)
    if elf.elfclass != 32 or not elf.little_endian or elf["e_machine"] != "EM_RISCV":
        raise ValueError("expected a little-endian RISC-V ELF32 file")
    if elf["e_type"] != "ET_EXEC":
        raise ValueError("expected a statically linked executable (ET_EXEC)")
    return elf


def flatten_elf(elf_path: str | Path) -> FlatImage:
    """Flatten allocated sections by address; gaps and NOBITS become zero bytes."""
    with open(elf_path, "rb") as stream:
        elf = _open_elf(stream)
        alloc = [s for s in elf.iter_sections() if s["sh_flags"] & 0x2 and s["sh_size"]]
        if not alloc:
            raise ValueError("no allocated sections")
        alloc.sort(key=lambda s: s["sh_addr"])
        base = alloc[0]["sh_addr"]
        limit = max(s["sh_addr"] + s["sh_size"] for s in alloc)
        if limit > 1 << 32:
            raise ValueError("image exceeds the RV32 address space")
        image = bytearray(limit - base)
        sections = []
        cursor = base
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
            sections.append(AllocSection(s.name, addr, size, nobits, bool(s["sh_flags"] & 0x4)))
            cursor = addr + size
        return FlatImage(bytes(image), base, tuple(sections))


# --------------------------------------------------------------------------- linker map

_OUT_HEAD = re.compile(r"^(\.[^\s]+|[A-Za-z_][^\s]*)(?:\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+).*)?$")
_IN_ONE = re.compile(r"^ (\.[^\s]+|COMMON)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)(?:\s+(.*\S))?\s*$")
_IN_NAME = re.compile(r"^ (\.[^\s]+|COMMON)\s*$")
_IN_REST = re.compile(r"^\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)(?:\s+(.*\S))?\s*$")


def parse_linker_map(text: str) -> list[InputSection]:
    """Parse input-section placements from a GNU ld ``-Map`` file.

    Only the "Linker script and memory map" part is read (discarded sections are
    listed earlier). Handles both the one-line form and the form where a long input
    section name sits alone on its line. ``*fill*`` lines are not input sections.
    """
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
        if m:
            name, addr, size, obj = m.group(1), int(m.group(2), 16), int(m.group(3), 16), m.group(4)
        else:
            m = _IN_NAME.match(line)
            if not m or i >= len(lines):
                continue
            rest = _IN_REST.match(lines[i])
            if not rest:
                continue
            i += 1
            name, addr, size, obj = m.group(1), int(rest.group(1), 16), int(rest.group(2), 16), rest.group(3)
        if size == 0:
            continue
        result.append(InputSection(output, name, addr, size, obj or "<linker>"))
    return result


def object_label(path: str) -> str:
    """Strip directories from a map object path: ``/x/libc.a(libc_a-exit.o)`` -> ``libc.a(libc_a-exit.o)``."""
    head, sep, member = path.partition("(")
    return head.replace("\\", "/").rsplit("/", 1)[-1] + sep + member


# --------------------------------------------------------------------------- symbols

def _symbols(elf_path: str | Path):
    """Return (mapping symbols [(addr, is_code)], sized functions [(start, end, name)])."""
    with open(elf_path, "rb") as stream:
        elf = _open_elf(stream)
        tabs = [s for s in elf.iter_sections() if isinstance(s, SymbolTableSection) and s.name == ".symtab"]
        if len(tabs) != 1:
            raise ValueError("an unstripped .symtab is required")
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
    mapping.sort()
    funcs.sort()
    return mapping, funcs


def _code_spans(sec_start: int, sec_end: int, mapping: list[tuple[int, bool]]) -> list[tuple[int, int]]:
    """Split [sec_start, sec_end) by mapping symbols.

    Only mapping symbols at or inside the input section count (a preceding section's
    state is not inherited); without one at the start, the section starts as code.
    """
    state = True
    for addr, is_code in mapping:
        if addr == sec_start:
            state = is_code
    spans, cur = [], sec_start
    for addr, is_code in mapping:
        if not sec_start < addr < sec_end:
            continue
        if is_code != state:
            if state and cur < addr:
                spans.append((cur, addr))
            state, cur = is_code, addr
    if state and cur < sec_end:
        spans.append((cur, sec_end))
    return spans


# --------------------------------------------------------------------------- ingest

def ingest_elf(
    elf_path: str | Path,
    map_path: str | Path,
    is_project_object: Callable[[str], bool],
    *,
    max_carve_fraction: float = 0.02,
) -> IngestResult:
    """Flatten ``elf_path`` and derive validated code ranges, carve-outs and origins.

    ``is_project_object`` receives the object path exactly as the map prints it and
    decides ``project`` versus ``toolchain-lib``. The result is validated with the
    scrambler's ``analyze_image(level=0)``; a ``ValueError`` is raised if that fails
    or the carve-out fraction exceeds ``max_carve_fraction``.
    """
    flat = flatten_elf(elf_path)
    data, base = flat.data, flat.base_address
    exec_sections = [s for s in flat.sections if s.executable]
    if any(s.nobits for s in exec_sections):
        raise ValueError("executable NOBITS section")
    inputs = parse_linker_map(Path(map_path).read_text(encoding="utf-8", errors="replace"))
    mapping, funcs = _symbols(elf_path)

    def in_exec(sec: InputSection) -> bool:
        return any(s.address <= sec.address and sec.address + sec.size <= s.address + s.size
                   for s in exec_sections)

    candidates = sorted((s for s in inputs if in_exec(s)), key=lambda s: s.address)
    for a, b in zip(candidates, candidates[1:]):
        if a.address + a.size > b.address:
            raise ValueError(f"overlapping input sections at {b.address:#x}")
    pieces: list[tuple[int, int, str, str]] = []  # (start, end, origin, object) in offsets
    carves: list[Carve] = []
    candidate_bytes = 0
    for sec in candidates:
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
                    carves.append(Carve(ps, pe, label, origin, carve[0], carve[1]))
    if not pieces:
        raise ValueError("no decodable code")

    regions: list[dict] = []
    for start, end, origin, obj in pieces:
        last = regions[-1] if regions else None
        if last and last["end"] == start and last["origin"] == origin and last["object"] == obj:
            last["end"] = end
        else:
            regions.append({"start": start, "end": end, "origin": origin, "object": obj})
    ranges: list[tuple[int, int]] = []
    for start, end, _, _ in pieces:
        if ranges and ranges[-1][1] == start:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))

    analysis = analyze_image(data, CodeMap(code_ranges=tuple(ranges), base_address=base), level=0)
    result = IngestResult(data, base, ranges, regions, carves, candidate_bytes,
                          len(analysis.instructions), flat.sections)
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
            inst = decode_instruction(data, pos, end)
        except ValueError as exc:
            reason = str(exc)
            symbol = None
            cs, ce = sec_start, sec_end
            addr = pos + base
            for fs, fe, name in funcs:
                if fs <= addr < fe:
                    symbol = name
                    cs, ce = max(fs - base, sec_start), min(fe - base, sec_end)
                    break
            cs, ce = max(cs, cur), min(ce, end)
            # Start the carve-out on an instruction boundary already reached.
            cs = max(b for b in boundaries if b <= max(cs, cur))
            if ce <= pos:
                ce = end
            if cur < cs:
                yield cur, cs, None
            yield cs, ce, (symbol, reason)
            cur = pos = ce
            boundaries = [ce]
            continue
        pos += inst.length
        boundaries.append(pos)
    if cur < end:
        yield cur, end, None


# --------------------------------------------------------------------------- outputs

def sidecar(result: IngestResult, corpus: dict) -> dict:
    """Ordinary-lane sidecar: ``code_ranges``, ``base_address`` and the ``corpus`` key.

    ``corpus`` supplies ``group``, ``project``, ``isa``, ``opt``, ``randomize_ok`` and
    ``provenance``; ``excluded_ranges`` and ``regions`` are filled in from ``result``.
    """
    meta = dict(corpus)
    meta["excluded_ranges"] = result.excluded_ranges
    meta["regions"] = [dict(r) for r in result.regions]
    meta.setdefault("randomize_ok", False)
    return {
        "code_ranges": [f"{s:#x}:{e:#x}" for s, e in result.code_ranges],
        "base_address": result.base_address,
        "corpus": meta,
    }


_OBJDUMP_LINE = re.compile(r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2,8}\s)+)\s*(\S+)")


def objdump_instruction_offsets(text: str, base: int, ranges: Iterable[tuple[int, int]]) -> list[int]:
    """File offsets of instructions ``objdump -d`` prints whose start lies in ``ranges``.

    Data directives (``.word``, ``.2byte``, ...) are not instructions.
    """
    spans = sorted(ranges)
    out = []
    for line in text.splitlines():
        m = _OBJDUMP_LINE.match(line)
        if not m or m.group(3).startswith("."):
            continue
        off = int(m.group(1), 16) - base
        if any(s <= off < e for s, e in spans):
            out.append(off)
    return out
