# Harness scrambler

`harness.scrambler` transforms explicitly identified RV32I/RV32IMC code into a
blind binary and a hidden, executable SLEIGH description of the transformed ISA.
Only `blind/` belongs in the reverse-engineering agent's environment. Mapping
metadata, generated languages, seeds and operator responses are ground truth.

## Current behavior

- `--level` is required. Enabled levels are **0** (little-endian RV32IMC
  baseline), **1** (seed-selected instruction-parcel byte order), **2** (shared
  global block permutation per instruction length), **3** (independent
  per-format placement of unpinned fields), and **4** (genuinely scattered
  multibit fields). `--randomize` adds corpus-specific register counts, widths
  and 16/32/48/64-bit output at levels 1–4; level 0 rejects it. Randomized
  generation requires complete relocation metadata.
- Source instructions are standard little-endian RV32I, the eight RV32M integer
  multiply/divide operations, and integer RV32C. Streams may mix 16- and 32-bit
  instructions; a 32-bit instruction may start at an address congruent to 2 mod 4.
- Valid compressed HINTs and ignored FENCE payload bits survive exact reversal.
  Reserved encodings, truncated instructions and unsupported extensions inside
  code ranges are errors, not raw-word passthrough.
- RV64, A/F/D, CSR, privileged instructions, `FENCE.I` and source instructions
  longer than 32 bits are outside the supported ISA.
- Nonrandom levels 0–4 preserve instruction lengths, code/data addresses and
  little-endian data. Only instruction encodings change. Full and compressed
  register fields refer to the same architectural registers; implicit sp/ra and
  x0 semantics are retained.
- Level 1 uses the level 0 encoding for the same seed and stores each 16-bit
  instruction parcel little- or big-endian, as recorded in the mapping's
  `parcel_endian`. Parcel order within an instruction never changes, and data
  loads/stores stay little-endian; the generated language is declared
  `endian="little"`.
- Level 2 keeps level 1's codebooks and parcel order and permutes whole source
  bit blocks (`[2..6] [7..11] [12..14] [15..19] [20..24] [25..31]` for 32-bit,
  `[2..6] [7..11] [12] [13..15]` for 16-bit) after the pinned length bits 0,1.
  All formats of one length share the permutation, so opcode, funct and
  register fields stay contiguous and share positions across formats.
- Level 3 keeps length/dispatch discriminants shared, then moves the remaining
  contiguous selector/register fields independently per format using finite
  deterministic backtracking. R/I/S register positions differ; finite-domain
  constraints distinguish overlapping compressed layouts before operands are read.
- Level 4 scatters every multibit opcode/function/register field to a
  noncontiguous destination set, not merely a reversed contiguous field.
  Length bits stay fixed; ordinary dispatch fields share one scatter map per
  length. Randomized length/format tags remain at bits 0–6 while payload fields
  scatter independently per format. Existing substitutions/masks compose once.
- Seed and level define an ordinary ISA independently of file names and input
  order. Randomized ISAs additionally depend on the corpus register union.
  Ordinary compact register fields have local codebooks; randomized full and
  compact operands share one architectural namespace.

## Inputs and code ranges

The input is a flat `.bin`, not ELF. The operator must provide exact code ranges;
there is no code detection or whole-file default. Ordinary generation copies
all out-of-code bytes unchanged. Randomized generation rebuilds the image layout,
preserves ordinary data and repairs only declared address-bearing fields/data.

Ranges use half-open byte offsets `[START, END)` from the beginning of the file:

- Both endpoints must be **2-byte aligned**, with `0 <= START < END <= size`.
- At least one range is required; ranges cannot overlap.
- Every range must end on an exact source instruction boundary. Alignment alone
  does not make a truncated 32-bit instruction valid.

Use repeated `--code-range START:END` arguments or one `--code-map FILE`, never
both. A sidecar supplies the same ranges and optionally a load address:

```json
{
  "code_ranges": ["0x0:0x34", "0x40:0x52"],
  "base_address": 4096
}
```

Unknown sidecar keys are ignored. Known numeric fields reject booleans and
nonintegral numbers. `base_address` defaults to zero; code ranges remain file
offsets rather than absolute addresses.

## Setup and generation

Install the package in your virtual environment and configure `.env` with
`GHIDRA_INSTALL_DIR` and `SLEIGH_COMPILER_PATH` pointing to Ghidra and its native
SLEIGH compiler. Generation requires the compiler; disassembly and semantic
checks also require PyGhidra and a compatible JDK.

```sh
python -m pip install -e '.[dev]'
set -a; . ./.env; set +a
scramble app.bin --seed 42 --level 0 --out out/run1 --code-map app.ranges.json
# Alternative range source:
scramble app.bin --seed 42 --level 0 --out out/run2 --code-range 0x0:0x34
```

The output is:

```text
DIR/
  blind/scrambled.bin
  truth/mapping.json
  truth/sleigh/scrambled.slaspec
  truth/sleigh/scrambled.ldefs
  truth/sleigh/scrambled.pspec
  truth/sleigh/scrambled.cspec
  truth/sleigh/scrambled.sla
```

Generation validates and analyzes inputs before staging in a temporary sibling
of `DIR`. It publishes only after the generated language compiles successfully
and its nonempty `.sla` exists. Failures remove staging and leave an absent or
empty destination unpublished. A nonempty destination is never overwritten.

## Inspecting and restoring

```sh
sleigh-disasm out/run1/blind/scrambled.bin \
  --language out/run1/truth/sleigh --mapping out/run1/truth/mapping.json --pcode
unscramble out/run1/blind/scrambled.bin \
  --mapping out/run1/truth/mapping.json --out restored.bin
cmp app.bin restored.bin
```

Disassembly uses the language's returned instruction length and an at-most-eight
byte decode window bounded by each code range. Lines show address, consumed
bytes in address order, and assembly; `--pcode` adds indented P-code. Data gaps
remain identified as gaps. A failed decode advances one two-byte parcel.

With `--mapping`, omitted `--base` uses `image.base_address`; an explicit
`--base` overrides the load/display address. Without a mapping the default is
zero and the whole file is attempted as code, including data. Supply a mapping
for code-range filtering; it is validated before its ranges or addresses are used.

`unscramble` validates the scrambled file's recorded size and SHA-256 before
inverting it, then verifies the restored size and SHA-256. It creates the output
exclusively: corruption, an inconsistent mapping or an existing output cannot
silently produce or overwrite a restored file.

## Batch generation

```sh
scramble-batch corpus/ --seed 42 --level 0 --out out/corpus
```

Inputs may be files or directories. Directories contribute their immediate
`.bin` children, not recursive descendants. Paths are deduplicated; duplicate
stems are rejected because output names must be unique. Normally each input uses
its sibling `<stem>.ranges.json`; a repeated global `--code-range` override
replaces sidecar ranges for every input in ordinary mode. Randomized mode needs
each input's complete sidecar rather than range-only overrides.

Batch generation analyzes every input before constructing one shared mapping
and compiling one language. It stages and publishes the whole batch atomically.
The manifest uses `ad-scrambler-batch/2`; per-binary truth records retain their
own hashes, ranges and image metadata.

## Randomized geometry and relocation sidecars

```sh
python tests/harness/scrambler/fixtures/build.py \
  --prefix .tools/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf- \
  --output .tools/tmp/relayout
scramble .tools/tmp/relayout/relayout.bin --seed 0 --level 2 --randomize \
  --code-map .tools/tmp/relayout/relayout.ranges.json --out out/randomized
scramble-batch .tools/tmp/relayout/ --seed 0 --level 2 --randomize --out out/randomized-batch
```

The build-side reference exporter uses the dev-only `pyelftools` dependency.
It reads a static, unstripped RV32IMC ELF built with `-mno-relax -fno-pic
-fno-pie -ffreestanding` and linked with `--emit-relocs --no-relax`, materializes
BSS/gaps, and validates every normalized relocation against linked bytes before
writing `.bin` and the single `.ranges.json`. Runtime tools never read ELF.
Generated build provenance remains alongside the fixture under the chosen output directory.

Extended sidecars require `relocation_format: "ad-relocations/2"`,
`relocations_complete: true`, `relocations`, `base_address`, `image_sha256`,
`sections`, `alignment_sites`, and `alignments_complete: true`.
Sections tile the source image with `{start,end,alignment,kind}` (`code`, `data`,
or `zero`); alignment sites are `{offset,alignment}` at source instruction labels.
Alignments must be powers of two. Empty relocation/alignment lists still require
the completeness declarations. Range-only maps are insufficient.

Relocations use source offsets and absolute source targets: direct
`branch`/`jal`/`rvc_branch`/`rvc_jump`, `pcrel_hi` and `pcrel_lo_i/s` (with `hi`),
`abs_hi` and `abs_lo_i/s`, `call` (with `lo`), `abs32`, and
`delta32` (with `origin`). External absolute/MMIO targets require `external: true`.
The exporter resolves PC-relative LO labels through their HI relocation and
normalizes static CALL/CALL_PLT and ADD32/SUB32 pairs. Unsupported allocated
relocations, undefined/dynamic targets and incomplete metadata are errors.
Source builds must not bake literal code addresses or instruction-size assumptions
into data/arithmetic that relocation metadata cannot describe.

The register union includes implicit operands and x0. With `K=max(8,len(U))`,
the seed selects `N` from K through 64 and assigns distinct codes to selected
architectural registers. Extra x32–x63 slots are independent, not aliases; omitted
registers and their implicit-register constructors are unavailable. Both full and
formerly compact operands use this same namespace.

Each format has one seed-selected length; first-parcel length/format tags stay
at logical bits 0–6. Randomized level 1 packs source-ordered fields, level 2
shares nonnumeric starts within output-length classes, level 3 places
payload fields independently, and level 4 scatters their bits. Widths never shrink to fit.

Relayout preserves section and internal-label alignment. Inserted executable
padding is a distinct 16-bit `padding.nop`; original source NOPs remain ordinary
instructions. Addresses map to instruction starts/range ends or affine data
spans, never guessed instruction interiors. Final target overflow fails without
truncation, trampolines or a different per-binary ISA. Reversal removes only
recorded padding and restores original patched operands/data before checking SHA-256.

One batch uses the whole register union and compiles once. Reordering or
duplicate paths cannot change its ISA. A single-file result equals its batch
counterpart only when the profiles match; each file records `used_registers`.

## Mapping and public APIs

Only current `ad-scrambler-mapping/2` metadata is supported. The loader validates
layouts, selector injections, register codes, disjoint constructor dispatch,
field coverage and masks, image bounds and inverse relationships. There are no
legacy schema readers or raw-word compatibility APIs.

Mapping `code_ranges` describe the **output** file; `input_code_ranges` describe
the **source** file. Both are half-open byte-offset ranges, not runtime addresses.
The `image` instruction/segment records connect these coordinate spaces. Ordinary
geometry preserves the ranges; randomized relayout can change them.

`language_id(mapping)` hashes canonical ISA-only metadata, excluding per-file
hashes and addresses. Languages use `ADScrambled:LE:32:v2-<full-sha256>`; callers
must not derive language IDs from the seed alone. `.ldefs` describes
little-endian data, and SLEIGH uses two-byte instruction alignment.

Public orchestration:

```python
from harness.scrambler import load_code_map, scramble_file

result = scramble_file(
    "app.bin", seed=42, out_dir="out/run1", level=0,
    code_map=load_code_map("app.ranges.json"),
)
```

- `scramble_file(..., *, level, randomize=False, code_map=None)` requires exactly
  one of `code_range_specs` or `code_map`.
- `scramble_batch(..., *, level, randomize=False)` shares the ISA across inputs.
- `decode_instruction(data, offset, end)` and
  `encode_instruction(spec_id, values)` handle standard source instructions.
- `encode_scrambled(...)` and `decode_scrambled(...)` handle mapped instructions.
- `analyze_image`, `transform_image` and `restore_image` own the image pipeline.
- `Decoder.decode(address, data)` takes bytes, not integer words.

`harness.scrambler.tools.TOOLS` and `call_tool` expose operator-only generation
and inspection. `scramble_binary` requires `level` and exactly one of
`code_ranges` or `code_map_path`. The dispatcher returns structured errors rather
than raising to its caller; it does not return mapping tables or SLEIGH contents.
Its responses must still never be shared with blind agents.

## Verification

Run from the repository root with real Ghidra/compiler paths exported:

```sh
set -a; . ./.env; set +a
python -m pytest -q tests/harness/scrambler
```

The suite includes exhaustive compressed source encodings, independent
hand-written RV32IMC SLEIGH and stock-Ghidra operand cross-checks, normalized
P-code comparison, arithmetic/memory/control-flow execution, stream round trips,
corruption rejection and atomic CLI/batch failure behavior. Skipped Ghidra tests
are not evidence of semantic equivalence.

The separate `accelerated_dragon.initial_pass` survey remains a stock-RISC-V
survey; it does not infer a scrambled ISA or replace the hidden truth language.
