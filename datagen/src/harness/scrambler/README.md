# Scrambler

`harness.scrambler` re-encodes RV32I/RV32IMC code in a seed-determined instruction
encoding. It writes a blind binary plus the ground truth to score against: a mapping
JSON and a compiled SLEIGH language for the scrambled ISA. Only `blind/` may reach
the agent under test; the mapping, language, seed and all operator command and tool
output are ground truth.

```sh
set -a; . ./.env; set +a
scramble app.bin --seed 42 --level 0 --out out/run1 --code-map app.ranges.json
scramble app.bin --seed 42 --level 0 --out out/run2 --code-range 0x0:0x34
scramble-batch corpus/ --seed 42 --level 0 --out out/corpus
```

Setup is in the [root README](../../../README.md). Generation needs
`SLEIGH_COMPILER_PATH`; `sleigh-disasm` also needs `GHIDRA_INSTALL_DIR` and a JDK.

## Input

A flat `.bin` image, not ELF, containing little-endian RV32I, the eight RV32M
multiply/divide instructions and integer RV32C. 16- and 32-bit instructions may mix,
and a 32-bit instruction may start at 2 mod 4. Valid compressed HINTs and ignored
FENCE payload bits survive exact reversal. Reserved, truncated or unsupported
instructions inside a code range are errors, never passed through. Unsupported:
RV64, A/F/D, CSR, privileged, `FENCE.I`, and instructions longer than 32 bits.

The scrambler does not detect code. You give it code ranges as half-open file
offsets `[START, END)`, either as repeated `--code-range START:END` or in one
`--code-map FILE`, not both. Ranges must be 2-byte aligned with
`0 <= START < END <= size`, must not overlap, and must each end on an instruction
boundary. At least one is required. Without `--randomize`, bytes outside them are
copied unchanged.

## Sidecar (`<stem>.ranges.json`)

Without `--randomize`:

```json
{"code_ranges": ["0x0:0x34", "0x40:0x52"], "base_address": 4096}
```

- `code_ranges` (required): `"START:END"` strings or `[START, END]` pairs.
- `base_address`: load address, default 0. Code ranges stay file offsets.

Numbers may be integers or integer strings such as `"0x1000"`; booleans and floats
are rejected. Unknown keys are ignored.

### Relocation sidecar (`ad-relocations/2`)

`--randomize` moves code, so it rejects a range-only sidecar and requires all of
these keys besides `code_ranges`:

| Key | Value |
|---|---|
| `relocation_format` | `"ad-relocations/2"` |
| `relocations_complete` | `true`, even if `relocations` is empty |
| `relocations` | Relocation records, below |
| `alignments_complete` | `true`, even if `alignment_sites` is empty |
| `alignment_sites` | `{offset, alignment}` at source instruction labels |
| `sections` | `{start, end, alignment, kind}` tiling the image in order; `kind` is `code`, `data` or `zero` |
| `base_address` | Load address, 2-byte aligned |
| `image_sha256` | Lowercase hex SHA-256 of the source `.bin` |

Alignments are powers of two. Every relocation record has `offset` (source file
offset), `kind` and `target` (absolute source address); a target outside the image,
such as MMIO, also needs `external: true`.

| `kind` | Extra key |
|---|---|
| `branch`, `jal`, `rvc_branch`, `rvc_jump`, `pcrel_hi`, `abs_hi`, `abs_lo_i`, `abs_lo_s`, `abs32` | none |
| `pcrel_lo_i`, `pcrel_lo_s` | `hi`: offset of the matching `pcrel_hi` |
| `call` | `lo`: offset of the paired JALR |
| `delta32` | `origin`: address subtracted from `target` |

Source builds must not bake code addresses or instruction sizes into data or
arithmetic that these records cannot describe.

The reference exporter `tests/harness/scrambler/fixtures/export_sidecar.py` (needs
`pyelftools` from the dev extra) turns a static, unstripped RV32IMC ELF, compiled
with `-mno-relax -fno-pic -fno-pie -ffreestanding` and linked with
`--emit-relocs --no-relax`, into a `.bin` and `.ranges.json` beside it. `build.py`
compiles a test program and runs it:

```sh
python tests/harness/scrambler/fixtures/build.py \
  --prefix .tools/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf- \
  --output .tools/tmp/relayout
scramble .tools/tmp/relayout/relayout.bin --seed 0 --level 2 --randomize \
  --code-map .tools/tmp/relayout/relayout.ranges.json --out out/randomized
```

## Levels

`--level` is required.

| Level | Encoding |
|---|---|
| 0 | Fields stay in their source bits; values are re-coded through seeded codebooks and immediate bits reordered. Parcels little-endian. |
| 1 | Level 0, with each 16-bit parcel stored little- or big-endian by seed (`parcel_endian` in the mapping). Parcel order within an instruction and data stay little-endian. |
| 2 | Level 1, plus one permutation of bit blocks per instruction length, shared by all formats: `[2..6] [7..11] [12..14] [15..19] [20..24] [25..31]` (32-bit), `[2..6] [7..11] [12] [13..15]` (16-bit). Length bits 0–1 stay. Fields stay contiguous and share positions across formats. |
| 3 | Level 2, then each format moves its non-dispatch fields independently (R/I/S register positions differ). Length and dispatch fields stay shared. |
| 4 | Every multibit opcode, function and register field is scattered to noncontiguous bits. Length bits fixed; dispatch fields share one scatter map per length; other fields scatter per format. |

Without `--randomize`, seed and level alone define the ISA (file names and input
order do not), and every level keeps instruction lengths, addresses and
little-endian data. Full and compressed register fields name the same registers;
implicit sp/ra and x0 semantics are kept.

### `--randomize`

Levels 1–4 only. Needs the relocation sidecar. It also derives the ISA from the
input's register set `U` (all registers used, including implicit operands and x0):

- **Registers.** With `K = max(8, len(U))`, the seed picks a count `N` from `K` to 64
  and assigns distinct codes. x32–x63 are independent registers, not aliases.
  Unselected registers, and constructors that use them implicitly, do not exist.
  Full and compressed operands share one namespace.
- **Lengths.** Each format gets a seed-selected length of 16, 32, 48 or 64 bits, with
  length/format tags at logical bits 0–6 of the first parcel. Fields never shrink.
  Level 1 packs fields in source order, level 2 shares nonnumeric field starts per
  output length, level 3 places payload fields per format, level 4 scatters them.
- **Relayout.** The image is rebuilt, keeping data and section and label alignment,
  and only declared address-bearing fields and data are repaired. Inserted padding
  is a distinct 16-bit `padding.nop`. Addresses map only to instruction starts,
  range ends or data, never into an instruction. A target that no longer fits fails
  the run (no truncation or trampolines). `unscramble` removes the padding and
  restores the original operands and data.
- **Batches.** A batch uses the union of all inputs' registers; input order and
  duplicates do not change it. A single-file run with the same seed matches it only
  if its register set is the same; each mapping records `used_registers`.

## Output

`--out DIR` must be absent or empty; it is never overwritten. Output is staged next
to it and published only once the language compiles to a nonempty `.sla`.

```text
# scramble
DIR/blind/scrambled.bin
DIR/truth/mapping.json
DIR/truth/sleigh/scrambled.{slaspec,ldefs,pspec,cspec,sla}

# scramble-batch: one language for the batch, published as a whole
DIR/blind/<stem>.bin
DIR/truth/manifest.json            # ad-scrambler-batch/2
DIR/truth/mappings/<stem>.json     # ad-scrambler-mapping/2, one per input
DIR/truth/sleigh/scrambled.{slaspec,ldefs,pspec,cspec,sla}
```

Batch output keeps the input stems, so give inputs neutral names: no blind file name
may reveal the seed or language ID.

`scramble-batch` takes files and directories (immediate `.bin` children only).
Repeated paths are deduplicated; duplicate stems are rejected. Each input uses its
sibling `<stem>.ranges.json`, unless `--code-range` is given, which applies to every
input and cannot be combined with `--randomize`.

## Inspecting and restoring

```sh
sleigh-disasm out/run1/blind/scrambled.bin \
  --language out/run1/truth/sleigh --mapping out/run1/truth/mapping.json --pcode
unscramble out/run1/blind/scrambled.bin \
  --mapping out/run1/truth/mapping.json --out restored.bin
cmp app.bin restored.bin
```

`sleigh-disasm` reads ground truth and is operator-only. With `--mapping` it decodes
only the code ranges, shows the rest as data, and uses `image.base_address` unless
`--base` is given. Without it, the base is 0 and the whole file is decoded as code. A
failed decode advances 2 bytes.

`unscramble` checks the scrambled file's size and SHA-256 against the mapping before
inverting and the restored file's after, and never overwrites an existing output.

## Mapping format

Only `ad-scrambler-mapping/2` is read or written. The loader validates the whole
record.

- `code_ranges` are byte offsets in the **output** file, `input_code_ranges` in the
  **source** file; the `image` records map one to the other. They differ only with
  `--randomize`.
- The language ID is `ADScrambled:LE:32:v2-<sha256>` from `language_id(mapping)`, a
  hash of ISA-only metadata. Do not derive it from the seed.
- The language declares little-endian data and 2-byte instruction alignment.

## Python API

```python
from harness.scrambler import load_code_map, scramble_file

result = scramble_file(
    "app.bin", seed=42, out_dir="out/run1", level=0,
    code_map=load_code_map("app.ranges.json"),
)
```

- `scramble_file(..., *, level, randomize=False, code_map=None)` needs exactly one of
  `code_range_specs` or `code_map`; `scramble_batch(..., *, level, randomize=False)`
  shares one ISA across inputs.
- `decode_instruction` / `encode_instruction` handle source instructions;
  `decode_scrambled` / `encode_scrambled` handle scrambled ones.
- `analyze_image`, `transform_image` and `restore_image` are the image pipeline.
- `ghidra_lang.Decoder.decode(address, data)` takes bytes, not integer words.

`harness.scrambler.tools` (`TOOLS`, `call_tool`) wraps generation as the
`scramble_binary` operator tool: `bin_path`, `seed`, `out_dir`, `level`, optional
`randomize`, and exactly one of `code_ranges` or `code_map_path`. It returns
`{"error": ...}` instead of raising. Its result (seed, ranges, hashes, paths) must
never reach the blind agent.

## Tests

```sh
python -m pytest -q tests/harness/scrambler
```

The Ghidra tests compare against the hand-written `workspace/rv32/rv32imc.slaspec`
and stock Ghidra, including normalized P-code and execution.
