# How the existing corpus was generated

Collected 2026-11-24 from the working folders on acl-msi-ws02. Everything needed is inside
`300k_native_final` (large items are hard links on the same disk, so they cost no extra space):

| Path (in this folder unless noted) | Contents |
|---|---|
| `images/base`, `images/corpus2`, `images/corpus2b` | the three parts' images (`.bin` + `.ranges.json`) |
| `images/combined` | the merged set (= `corpus3/images`), rebuilt by `make_combined.sh` |
| `corpus2/_work`, `corpus2b/_work` | downloaded archives and extracted sources for corpus2/2b |
| `../toolchains` (and the `.tools` link here) | xPack GCC 15.2.0, LLVM 19.1.1, and their tarballs in `dl/` |
| `tools/`, `base/`, `corpus2/`, `corpus2b/`, `corpus3/`, `scramble/` | builder scripts, manifests, profiles, splits, checksums |
| **missing** | the base corpus's source archives (see "Sources and pinning") |

Rebuild with `datagen/scripts/build_corpus.py` (see `tools/SCRIPTS.md`): the profiles' `.tools/...`
driver paths resolve through `datagen/.tools`. The base profiles' Clang path was changed from matchaBox's `/usr/bin/clang-19` to
the bundled Clang 19.1.1 (same version), so all three parts now use identical profiles.

## The corpus in one table

| Part | Projects | Images | Tier | Manifest (copied) | Images live in |
|---|---|---|---|---|---|
| Base | 35 | 13,834 | all 7 benchmark projects + 28 utility | `base/sources.toml` | `gen/corpus/images` |
| corpus2 (libraries) | 30 | 1,302 | utility | `corpus2/sources.toml` | `corpus2/images` |
| corpus2b (OS-using programs) | 20 | 1,050 | utility | `corpus2b/sources.toml` | `corpus2b/images` |
| **corpus3 (combined)** | **85** | **16,186** | | (none: a merge) | `corpus3/images`, hard links to the three above |

Each image is `<stem>.bin` (raw code) plus `<stem>.ranges.json` (sidecar: tier, project, group,
ISA, opt, profile, compiler, code ranges, `randomize_ok`). `images.sha256` per part lists every
image's hash (copied).

## Tools

| What | Where it is | Copied here |
|---|---|---|
| Corpus builder | `gen/scripts/build_corpus.py` (identical copy in `native_final/datagen/scripts/`) | `tools/SCRIPTS.md` (in git, commit 26bb120) |
| Scrambler driver (template trees) | `gen/scripts/scramble_corpus.py` | `tools/SCRIPTS.md` (in git, commit 26bb120) |
| GCC | `gen/.tools/xpack-riscv-none-elf-gcc-15.2.0-1` (xPack GNU RISC-V Embedded GCC 15.2.0) | version + sha256 in `tools/` |
| Clang | `gen/.tools/LLVM-19.1.1-Linux-X64` (clang 19.1.1) | version + sha256 in `tools/` |
| Toolchain tarballs | `gen/.tools/dl/` | sha256 in `tools/toolchain-sha256.txt` |
| Environment | `gen/.env` (Ghidra/SLEIGH paths on matchaBox, used by the relocation/decoder tooling) | `base/gen.env` |

The two toolchains reproduce matchaBox's images byte for byte (HANDOFF.md).

## Build settings

- **Profiles** (`*/profiles.toml`): every program is built 42 ways, 2 ISAs (rv32i, rv32imc) x 21
  compiler/opt combinations: GCC O0/O1/O2/O3/Os; Clang O0/O1/O2/O3/Os/Oz; and five Clang variants at
  O2 and Os (no jump tables, no inlining, machine outliner, save-restore, frame pointer).
  Embench also gets a `-nolibc` lane. Common flags include `-mno-relax -fno-pic -fno-pie
  -msmall-data-limit=0`; linking uses `--specs=nosys.specs -Wl,--no-relax,--emit-relocs`
  (toolchain crt0, newlib, libgcc).
- **Only difference between parts' profiles:** the base profiles call `/usr/bin/clang-19` (matchaBox),
  corpus2/corpus2b call `.tools/LLVM-19.1.1-Linux-X64/bin/clang`. Same Clang version.
- **Command** (base, from `base/gen-handoff.md`): `set -a; . ./.env; set +a` then
  `scripts/build_corpus.py --jobs 14`; corpus2/2b used the same builder with `--manifest` and
  `--profiles-file` pointing at their own files.

## Sources and pinning

- Every project is a pinned upstream release archive with a sha256 in its manifest. The builder
  downloads it (`fetch()` in `build_corpus.py`), checks the hash and extracts it.
- **Rules** (manifest headers): upstream releases dated before 2022-06; archives only from the
  project's official location; no upstream build systems; no code written by us and no generated
  code (only `defines`, `include_dirs`, `exclude` globs); image stems unique across all manifests.
- **On disk:** corpus2 and corpus2b keep their archives, extracted sources and build trees under
  `corpus2/_work/` and `corpus2b/_work/` (`downloaded-archives.txt` lists the per-project download
  folders). **The base corpus's archives and sources are not on this machine** (built on matchaBox;
  only old build trees survived in `Accelerated-Dragon/corpus/_work/build`). Rebuilding the base
  part means re-downloading from the pinned URLs in `base/sources.toml`.

## Splits and hold-outs

- `base/splits/`: held-out projects (6) and seeds, and the seed lists for the older Stage A/B
  datasets.
- `corpus3/heldout_projects.txt`: the 9 held-out projects for the combined corpus (bzip2, fatfs,
  http-parser, libyaml, lzfse, monocypher, mujs, multimon-ng, wren). Held-out program groups are drawn
  by the dataset builder (`--heldout-programs 0.2 --heldout-programs-tiers pretraining --split-seed 1`).
- `corpus3/train_seeds.txt`: template seeds used for the combined template tree.

## Scrambling (template trees, now retired)

`scramble/run_scramble_v3.sh` built `data/scrambled-v3` (identity lane + 64 template seeds at all
levels) for the old template-based dataset builder. The template-free builder
(`300k_native_final/datagen/scripts/build_dataset.py --corpus`) plans directly from
`corpus3/images` and no longer needs it.

## Not found

- No original script created `corpus3/images` (a hard-link merge made by hand); `make_combined.sh`
  now reproduces it exactly (same 16,186 names, same files).
- The base corpus's original build logs (matchaBox).
