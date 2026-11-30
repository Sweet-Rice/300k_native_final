# corpus

Everything the training corpus is made from, in one place. The compiled images are in
`../build_corpus/images`. The datasets built from them are in `../build_datagen`.

| Path | What it is |
|---|---|
| `make_combined.sh` | The one corpus script. It builds every project in `sources.toml` with every profile in `profiles.toml` into `../build_corpus/images`, then checks the images against `images.sha256`. |
| `sources.toml` | The manifest: 89 pinned upstream releases, each with its URL, sha256, licence, tag date and per-program sources and defines. It merges four parts, in order: base (35 projects), corpus2 libraries (30), corpus2b OS-using programs (20) and the 300k pretraining additions (4). |
| `profiles.toml` | Build profiles: 21 compiler and optimisation combinations × 2 ISAs (rv32i, rv32imc), so 42 builds per program. Uses the bundled xPack GCC 15.2.0 and LLVM Clang 19.1.1 (`../toolchains`, through `datagen/.tools`). |
| `images.sha256` | sha256 of every image the datasets were built from (19,610 `.bin` files). `make_combined.sh` never rewrites it. |
| `heldout_projects.txt` | The 9 projects held out for eval (bzip2, fatfs, http-parser, libyaml, lzfse, monocypher, mujs, multimon-ng, wren). |
| `splits/` | `heldout_seeds.txt` (seeds no training encoding may use), `stage-b-extra.heldout-groups` (the 49 held-out program groups used by the stage-b-extra and cosine200k datasets), plus older lists: the base part's 6 held-out projects and the template-seed lists of the retired template trees. |
| `records/` | Each part's original records: rendered `SOURCES.md`, image hashes, the base handoff notes and environment, download lists, the additions' manifest generator (`records/additions/make_manifest.py`, removed after ae6885b; see git history), toolchain versions and hashes, and the 2026-11-24 provenance notes. |
| `_sources/` | Downloaded archives (`downloads/`) and extracted sources (`src/`). Not in git. The base part's archives were never on this machine: the first full build downloads them from the pinned URLs. |

## Rebuilding

```bash
corpus/make_combined.sh                                  # everything: several hours
corpus/make_combined.sh --projects coremark --opt O2     # a subset
OUT=/tmp/x/images WORK=/tmp/x/_work corpus/make_combined.sh --projects machsuite   # to a scratch folder
```

- **Where things go:** build trees and per-image build records go to `../build_corpus/_work`, and the rendered `SOURCES.md` and hash list to `../build_corpus/`.
- **Exit status:** 4 means some images failed to compile. Some always fail: cbench has no images at all, and a few machsuite programs fail at some settings. Those have no recorded hash.
- **Not every image matches its recorded hash.** The base part was built on matchaBox with Ubuntu's `clang-19`, and programs that embed the compiler version string differ in that string. For example, coremark's base Clang images say "Ubuntu Clang 19.1.1" instead of "Clang 19.1.1 (…)". GCC images and the corpus2, corpus2b and additions images match exactly in the samples checked.

## Rules for adding projects

These are the rules in the manifest header:
- Use only upstream releases dated before 2022-06, downloaded from the project's official location.
- Don't use upstream build systems.
- Don't link code written by us or generated code. A project may only set `defines`, `include_dirs` and `exclude` globs.
- Image stems must be unique.

After adding a project, run `make_combined.sh --projects NAME` and append the new hashes from `../build_corpus/images.sha256` to `images.sha256`.
