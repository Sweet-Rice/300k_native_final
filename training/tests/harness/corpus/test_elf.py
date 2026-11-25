"""Tests for harness.corpus.elf: map parsing, mapping-symbol spans, ELF ingest."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from harness.corpus import elf as corpus_elf
from harness.corpus.elf import (
    flatten_elf,
    ingest_elf,
    object_label,
    objdump_instruction_offsets,
    parse_linker_map,
    sidecar,
)
from harness.scrambler import analyze_image, load_code_map

REPO = Path(__file__).resolve().parents[3]
PREFIX = os.environ.get(
    "CORPUS_TOOLCHAIN_PREFIX",
    str(REPO / ".tools/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf-"),
)

MAP_TEXT = """\
Archive member included to satisfy reference by file (symbol)

Discarded input sections

 .text          0x00000000        0x8 dropped.o

Memory Configuration

Linker script and memory map

.text           0x00010000       0x40
 *(.text .text.*)
 .text          0x00010000       0x10 a.o
                0x00010000                f
 .text.a_very_long_input_section_name_that_wraps
                0x00010010       0x12 /abs/path/lib/libc.a(libc_a-memset.o)
                0x00010010                memset
 *fill*         0x00010022        0xe
 .text          0x00010030        0x0 empty.o
 .text          0x00010030       0x10 b.o

.rodata         0x00010040        0x4
 .rodata        0x00010040        0x4 a.o
"""


def test_parse_linker_map_reads_both_line_forms_and_skips_fill():
    secs = parse_linker_map(MAP_TEXT)
    assert [(s.output_section, s.name, s.address, s.size, s.object) for s in secs] == [
        (".text", ".text", 0x10000, 0x10, "a.o"),
        (".text", ".text.a_very_long_input_section_name_that_wraps", 0x10010, 0x12,
         "/abs/path/lib/libc.a(libc_a-memset.o)"),
        (".text", ".text", 0x10030, 0x10, "b.o"),
        (".rodata", ".rodata", 0x10040, 0x4, "a.o"),
    ]


def test_parse_linker_map_rejects_non_map():
    with pytest.raises(ValueError):
        parse_linker_map("hello")


def test_object_label_strips_directories_only():
    assert object_label("/x/y/libc.a(libc_a-exit.o)") == "libc.a(libc_a-exit.o)"
    assert object_label("/x/y/crt0.o") == "crt0.o"
    assert object_label("support__main.o") == "support__main.o"


def test_code_spans_follow_mapping_symbols():
    mapping = [(0x0, True), (0x10, True), (0x18, False), (0x20, True), (0x40, False)]
    # Section [0x10, 0x30): code, then data at 0x18, code again at 0x20.
    assert corpus_elf._code_spans(0x10, 0x30, mapping) == [(0x10, 0x18), (0x20, 0x30)]
    # A section that starts with $d and never switches is all data.
    assert corpus_elf._code_spans(0x40, 0x50, mapping) == []
    # No mapping symbol at the start: code by default; the earlier $d does not leak in.
    assert corpus_elf._code_spans(0x44, 0x48, [(0x40, False)]) == [(0x44, 0x48)]


def test_objdump_offsets_skip_data_directives_and_out_of_range():
    text = """\
   10000:\t1141                \taddi\tsp,sp,-16
   10002:\t00000013          \tnop
   10006:\t12345678          \t.word\t0x12345678
   1000a:\t8082                \tret
   1000c:\t8082                \tret
"""
    assert objdump_instruction_offsets(text, 0x10000, [(0, 0xC)]) == [0, 2, 0xA]


# --------------------------------------------------------------------------- toolchain fixture

FIXTURE_A = r"""
int counter;                       /* .bss */
int table[4] = {1, 2, 3, 4};       /* .data */

int add(int a, int b) { return a + b + counter; }

__attribute__((noinline)) int read_cycle(void)  /* CSR read: carved out whole */
{
    int value;
    __asm__ volatile ("csrr %0, cycle" : "=r"(value));
    return value;
}

void with_literal(void)            /* literal word in .text: marked $d by the assembler */
{
    __asm__ volatile ("j 1f\n\t.word 0xdeadbeef\n1:");
}

int main(void) { return add(table[1], read_cycle()); }
"""

FIXTURE_B = r"""
/* Section alignment 64 forces linker fill (zeros) before this input section. */
__attribute__((aligned(64))) int aligned_fn(int x) { return x * 3; }
void _start(void) { aligned_fn(1); for (;;) {} }
"""


def _tool(name: str) -> str:
    return PREFIX + name


needs_toolchain = pytest.mark.skipif(shutil.which(_tool("gcc")) is None,
                                     reason="RISC-V toolchain not available")


@pytest.fixture(scope="module")
def fixture_elf(tmp_path_factory):
    out = tmp_path_factory.mktemp("elf")
    (out / "a.c").write_text(FIXTURE_A)
    (out / "b.c").write_text(FIXTURE_B)
    flags = ["-march=rv32imc_zicsr", "-mabi=ilp32", "-mno-relax", "-fno-pic", "-fno-pie",
             "-msmall-data-limit=0", "-fno-asynchronous-unwind-tables", "-fno-unwind-tables",
             "-fno-stack-protector", "-falign-functions=2", "-ffreestanding", "-O1"]
    for name in ("a", "b"):
        subprocess.run([_tool("gcc"), *flags, "-c", f"{name}.c", "-o", f"{name}.o"], cwd=out, check=True)
    subprocess.run([_tool("gcc"), *flags, "-nostdlib", "-nostartfiles", "a.o", "b.o",
                    "-Wl,--no-relax,--emit-relocs,-Map=fx.map", "-o", "fx.elf"], cwd=out, check=True)
    return out


@needs_toolchain
def test_flatten_materializes_gaps_and_bss(fixture_elf):
    flat = flatten_elf(fixture_elf / "fx.elf")
    names = [s.name for s in flat.sections]
    assert ".text" in names and ".bss" in names
    first = flat.sections[0]
    assert flat.base_address == first.address
    last = max(flat.sections, key=lambda s: s.address + s.size)
    assert len(flat.data) == last.address + last.size - flat.base_address
    bss = next(s for s in flat.sections if s.name == ".bss")
    start = bss.address - flat.base_address
    assert flat.data[start:start + bss.size] == bytes(bss.size)
    objcopy = subprocess.run([_tool("objcopy"), "-O", "binary", "fx.elf", "fx.objcopy.bin"],
                             cwd=fixture_elf, check=True)
    assert objcopy.returncode == 0
    ref = (fixture_elf / "fx.objcopy.bin").read_bytes()
    assert flat.data[:len(ref)] == ref  # objcopy omits trailing NOBITS; prefix agrees


@needs_toolchain
def test_ingest_ranges_carves_and_origins(fixture_elf):
    result = ingest_elf(fixture_elf / "fx.elf", fixture_elf / "fx.map",
                        lambda o: o == "a.o", max_carve_fraction=0.5)
    data, base = result.data, result.base_address
    syms = _symbols(fixture_elf / "fx.elf")

    # The CSR function is carved out whole, and nothing else.
    assert [(c.symbol, c.object, c.origin) for c in result.carves] == [("read_cycle", "a.o", "project")]
    carve = result.carves[0]
    assert (carve.start, carve.end) == (syms["read_cycle"][0] - base, syms["read_cycle"][1] - base)

    # Ranges: 2-byte aligned, disjoint, never cover the carve-out, the literal or the fill.
    for s, e in result.code_ranges:
        assert s % 2 == 0 and e % 2 == 0 and s < e
        assert e <= carve.start or s >= carve.end
    literal = data.find((0xDEADBEEF).to_bytes(4, "little"))
    assert literal >= 0
    assert not any(s <= literal < e for s, e in result.code_ranges)
    aligned = syms["aligned_fn"][0] - base
    assert aligned % 64 == 0
    gap_start = max(e for s, e in result.code_ranges if e <= aligned)
    assert gap_start < aligned and data[gap_start:aligned] == bytes(aligned - gap_start)

    # Origins: a.o is project, b.o is not; regions tile exactly the code ranges.
    origins = {r["object"]: r["origin"] for r in result.regions}
    assert origins == {"a.o": "project", "b.o": "toolchain-lib"}
    covered = sorted((r["start"], r["end"]) for r in result.regions)
    merged = []
    for s, e in covered:
        if merged and merged[-1][1] == s:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    assert merged == result.code_ranges

    # objdump agrees instruction by instruction.
    dump = subprocess.run([_tool("objdump"), "-d", "fx.elf"], cwd=fixture_elf,
                          capture_output=True, text=True, check=True).stdout
    from harness.scrambler.image import CodeMap
    analysis = analyze_image(data, CodeMap(code_ranges=tuple(result.code_ranges), base_address=base), level=0)
    assert [i.offset for i in analysis.instructions] == objdump_instruction_offsets(dump, base, result.code_ranges)
    assert result.instruction_count == len(analysis.instructions)


@needs_toolchain
def test_sidecar_round_trips_through_scrambler_loader(fixture_elf, tmp_path):
    result = ingest_elf(fixture_elf / "fx.elf", fixture_elf / "fx.map",
                        lambda o: o == "a.o", max_carve_fraction=0.5)
    meta = sidecar(result, {"group": "g", "project": "p", "isa": "rv32imc", "opt": "O1",
                            "provenance": {"tag": "t", "flags": [], "toolchain": "x"}})
    assert set(meta) == {"code_ranges", "base_address", "corpus"}
    assert set(meta["corpus"]) == {"group", "project", "isa", "opt", "excluded_ranges", "regions",
                                   "randomize_ok", "provenance"}
    assert meta["corpus"]["randomize_ok"] is False
    assert meta["corpus"]["excluded_ranges"] == [[c.start, c.end] for c in result.carves]
    path = tmp_path / "fx.ranges.json"
    path.write_text(json.dumps(meta))
    code_map = load_code_map(path)
    assert code_map.base_address == result.base_address
    assert list(code_map.code_ranges) == result.code_ranges
    assert len(analyze_image(result.data, code_map, level=0).instructions) == result.instruction_count


@needs_toolchain
def test_ingest_rejects_excess_carve_outs(fixture_elf):
    with pytest.raises(ValueError, match="carve-outs"):
        ingest_elf(fixture_elf / "fx.elf", fixture_elf / "fx.map", lambda o: True,
                   max_carve_fraction=0.0)


def _symbols(path: Path) -> dict[str, tuple[int, int]]:
    from elftools.elf.elffile import ELFFile
    with path.open("rb") as fh:
        tab = ELFFile(fh).get_section_by_name(".symtab")
        return {s.name: (s["st_value"], s["st_value"] + s["st_size"])
                for s in tab.iter_symbols() if s["st_info"]["type"] == "STT_FUNC"}
