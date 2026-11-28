# Handoff: training corpus plan

Written 2026-11-14 for the next chat, which does the corpus work. Updated later on 2026-11-14:
that chat carried the work out on branch `corpus/two-tier`. The plan below is kept as written,
with short corrections where it is now false. Current state, decisions and rejected sources are
in the last sections.

## Goal

Grow the corpus so the planned training run does not repeat its data. The design docs
(`../ad-vit-encoder-design.zip`, read with `unzip -p`; treat them as the spec) schedule
Stage A (masked patch modeling, 20K steps) and Stage B (supervised, 20K steps) at 64 windows
per step. One window is 1,024 bytes = 2,048 tokens, so:

| | Windows | Tokens |
|---|---:|---:|
| Stage A | 1.28M | 2.62B |
| Stage B | 1.28M | 2.62B |
| Total | 2.56M | 5.24B |

The dataset on disk has 161,165 windows (330M tokens; 191.5M in train), so the schedule would
pass over train about 27 times. Train sees 3 scrambler seeds and 17 program groups.

## The owner's direction

- **Two tiers.** Benchmark and test suites (Embench-IoT now, other suites to be added) are the
  pretraining corpus: they teach the "language". Purposeful images (real software) come after,
  as post-training.
- **Target about 5 billion tokens** in total.
- **Breadth of encodings matters**: more seeds, not more passes.
- Standing rules, unchanged:
  - Human-written upstream source only, pinned to a release dated before 2022-06.
  - No code written for the corpus in any image.
  - Provenance in `corpus/SOURCES.md` (generated).
  - Exactly one parameterized script source → scrambled and one scrambled → labeled data.
  - Images are gitignored and rebuildable.
  - Ronald's `src/harness/scrambler/` is used as-is; requests go to him. (Current exception: a
    C++ port of its hot path, PR #16, awaits his review and is applied uncommitted in the main
    checkout for generation; see State.)

My reading, to confirm with the owner: pretraining tier feeds Stage A, purposeful tier feeds
Stage B, about 2.62B tokens each. (Not chosen: the owner picked a weighted mix of both tiers in
both stages; see Decisions.)

## Sizing

With non-overlapping windows, tokens = 2 × (eligible project code bytes) × (encodings).
One pass of 2.62B tokens needs code × encodings ≈ 1,310 MB·encodings in train.

| Tier | Code today (all build variants) | Seeds for one pass at today's size | If the tier grows |
|---|---|---|---|
| Pretraining | 3.0 MB (Embench 2.94, CoreMark 0.10) | about 80 | about 25 seeds at 15 MB |
| Purposeful | 6.7 MB (SQLite only) | about 55, all on one program | partial coverage at 50 MB |

These are estimates: 4.5 usable plain encodings per seed (level 1 duplicates level 0 for
seeds that pick little-endian), 80% of programs in train, randomized lane ignored except for
Embench. Measure before relying on them.

For a fixed token budget, spend it on more seeds and more programs, never on covering the same
bytes again. Once a tier is large, sample part of it per seed (`--images-per-seed` in Script 1)
across many seeds. Suggested floor, not decided: 64 train seeds and 16 held-out seeds.

Measured after the build: pretraining 58.66 MB of project code in 10,852 images, purposeful
231.49 MB in 2,982 images, across seven build profiles. Decided: 32 train seeds per stage and
16 held-out seeds (see Decisions).

## What must change in the pipeline

1. **Tier in the manifest.** `corpus/sources.toml` entries get a tier; `SOURCES.md` shows it;
   Script 2 can select or separate by tier.
2. **Hold-outs by project.** Evaluation must be on held-out purposeful projects under held-out
   seeds. Today hold-outs are by program group, and all four held-out groups are Embench.
3. **Balance.** With full coverage SQLite is 69% of all code bytes; with 16 windows per image
   Embench was 95% of windows. Script 2 needs a per-project cap or weighting.
4. **Leakage and duplicates.**
   - Embench is largely derived from BEEBS, and its program names match the Mälardalen set.
   - Projects vendor each other's code (zlib and miniz especially).
   - Embench's picojpeg, nettle and slre overlap likely purposeful projects.
   - `-nolibc` images duplicate the hosted build of the same program in the plain lanes.
   - So: deduplicate, and keep anything related to a held-out project out of pretraining.
5. **Disk.** Mapping JSON is about 66 times the image bytes (0.66 GB per plain encoding of the
   9.7 MB corpus). A 60 MB corpus at 80 seeds is terabytes. Subset per seed, or compress or
   delete mappings once labeled, or ask Ronald for a compact mapping.
6. **Config headers.** lwIP, FreeRTOS, FatFs and Mbed TLS need a config header or port stub.
   Under the no-code-by-us rule these must come from upstream examples or `-D` defines.

Status: items 1 to 5 are implemented on `corpus/two-tier` (manifest `tier` and `related`,
`--heldout-projects`, quarantine of groups `related` to a held-out project, source-hash
deduplication, `--tier-weights`, `--project-cap`, `--level-weights`, `--disjoint-from`,
`--skip-nolibc-twins`, per-tier `--images-per-seed`, gzip mappings by default). Item 6 was
settled as "in-archive files plus `-D` only"; lwIP and FreeRTOS were rejected on it, FatFs and
Mbed TLS use in-archive configs.

## Research to do first

Done since: Sonnet agents researched both tiers, and each archive was checked when its pilot
build ran. What was kept is in `corpus/sources.toml` and `corpus/SOURCES.md`; what was not is in
"Rejected and dropped sources" below. Original text follows.

Not done. Use Sonnet 5.5 agents; an earlier Haiku pass left most licences and several dates
unverified, so treat everything below as leads. For each source confirm from primary pages:
release and date before 2022-06-01, licence text, official archive URL, what it needs to
build bare-metal, size, and whether any of it is machine-generated.

**Pretraining tier leads**
- BEEBS beyond Embench's 19 (GPL-3).
- MiBench 1.0 (2001; licences per program).
- TACLeBench (no licence stated on the repo).
- PolyBench/C 4.2.1-beta in integer mode (2016).
- CHStone v1.11 (2015).
- LLVM test-suite SingleSource/MultiSource.
- GCC `gcc.c-torture`.
- The `riscv-tests` and `riscv-arch-test` ISA suites: assembly, partly script-generated,
  privileged instructions in the harness, one instruction at a time.

**Purposeful tier leads** (release dates as reported, licences unverified)

| Kind | Project and release |
|---|---|
| Interpreters | Lua 5.4.4 (Jan 2022), Duktape 2.7.0 (Feb 2022) |
| Crypto | Mbed TLS 2.28.0 (Dec 2021), BearSSL 0.6 (Aug 2018), Monocypher 3.1.3 (Apr 2022), micro-ecc v1.1, libtomcrypt 1.18.2 |
| Compression | zlib 1.2.12 (Mar 2022), bzip2 1.0.8, lz4 1.9.3, zstd 1.5.2 (Jan 2022), miniz 2.2.0 |
| Network, OS, filesystem | lwIP 2.1.3 (Nov 2021), FreeRTOS-Kernel V10.4.6 portable C (Nov 2021), FatFs R0.14b (Apr 2021), littlefs (tag dates unconfirmed) |
| Parsers, other | PCRE2 10.40, expat 2.4.8, cJSON 1.7.15, libyaml 0.2.5, FLAC 1.3.4 |

**Rejected so far**
- wolfSSL, Mongoose, picoTCP, mJS: GPL or commercial.
- MicroPython: needs its build system for generated headers.
- Device firmware (grbl, TinyUSB, bootloaders, OpenSBI): needs a hardware port or privileged
  instructions.

**What prior work is judged on**: several projects from different domains, splits by project,
more than one compiler, deduplication, and per-project breakdowns. Everything here is built
with one GCC; Clang as a second compiler is untested and may not pass Ronald's exporter.
(Now false: Clang 19.1.1 is the primary compiler in six profiles beside `gcc-base`. Clang
`-nolibc` images pass the exporter except those of slre and sglib-combined.)

## Caveats on the two-tier idea

- Benchmark suites stress performance, not instruction coverage. They are dense in tight
  arithmetic loops and thin in call-heavy, branchy, table-driven code. Check instruction and
  operand coverage per tier before assuming the pretraining tier covers the "language".
- Whether post-training on purposeful images forgets the pretraining tier is an experiment,
  not a given. Keeping a small share of pretraining data in the later stage is the cheap hedge.
- No model code exists yet (no loader, model, losses; PyTorch not installed). The corpus is not
  what blocks a first run.

## Order of work

1. Research and verify sources for both tiers; settle the open questions below with the owner.
2. Add the tier field, project-level hold-outs, balancing and deduplication to the pipeline.
3. Add sources one at a time: manifest entry, pilot build, check that the scrambler's decoder
   accepts the image, then the rest.
4. Measure code bytes per tier, then choose seeds and coverage to hit the token budget.
5. Scramble, build training data, `--verify`, and report composition by tier, project and level.

Steps 1 to 4 are done. Step 5 is in progress (see State).

## Decisions and open questions

The six questions first asked here have been answered by the owner:

| # | Question | Decision |
|---|---|---|
| 1 | Tier-to-stage mapping | Weighted mix: both stages draw from both tiers. Stage A 80% pretraining / 20% purposeful, Stage B 20% / 80%. No continued-pretraining stage, no RL |
| 2 | Script-generated code | Not allowed. ISA test suites and Csmith are dropped |
| 3 | GPL sources | Any licence is acceptable (images are never distributed) |
| 4 | Config headers | Only files inside the pinned upstream archive, plus `-D` defines |
| 5 | Clang | Clang is the primary compiler. Builds are named profiles in `corpus/profiles.toml`: `gcc-base` (the existing GCC build, unchanged) and six Clang 19.1.1 profiles (`clang-base`, `clang-nojt`, `clang-noinline`, `clang-outline`, `clang-saverestore`, `clang-fp`). The owner approved the plan that kept GCC as one profile but did not separately confirm keeping it |
| 6 | Seeds | 32 train seeds for Stage A (0–31), 32 for Stage B (32–63), 16 held out (64–79) |

Also decided at the second checkpoint:

- Held-out purposeful projects: mujs, libyaml, bzip2, monocypher, fatfs, multimon-ng
  (`corpus/splits/heldout_projects.txt`).
- The identity (L0, real RISC-V) lane is shared between both stages (`--share-identity`; seed
  `-1` in both train-seed lists).
- 20% of programs are held out, drawn from the pretraining tier only
  (`--heldout-programs 0.2 --heldout-programs-tiers pretraining`), so single-program purposeful
  projects stay in training.
- Project cap 25% of its tier; level weights from the spec (Stage A 10/20/20/25/25 for L0–L4,
  Stage B 14/29/30/19.5/7.5).

Still open for the owner:

1. **Per-program compiler flags, `cstd`, `allow_undefined` and `link` in the manifest.** They
   would recover about ten dropped programs: multimon-ng FLEX, codec2 COHPSK, BEEBS miniz, five
   LLVM programs that need `-fcommon`, and LLVM bison and assembler (`-Wno-int-conversion`). It
   loosens the "defines and include dirs only" rule, so it was left out.
2. **Pin Clang under `.tools/`.** Builds use the system `/usr/bin/clang-19` (19.1.1), so Clang
   images are not yet rebuildable the way GCC images are.
3. **Clang `-nolibc` images of slre and sglib-combined** are rejected by the relocation exporter
   ("AUIPC use without retained relocation metadata", 64 images over all Clang profiles). The
   hosted builds of both are in the corpus. `-mrelax` might avoid it but is untested; otherwise
   this is a request to Ronald. (The other 4 of the 68 rejected images are the older GCC slre
   O2/O3 `-nolibc` rejects.)
4. **RTKLIB:** `rtkcmn.c` cannot compile against newlib (`<dirent.h>`), so its 93 symbols are
   bound to 0. Call sites into it remain; its own code is not in the corpus.
5. **MuJS is built from its shipped `one.c`** (26 `#include` lines that upstream's Makefile
   generates; the individual files do not compile on their own). If `one.c` counts as generated
   code, MuJS has to go, and with it one held-out project.

Raised in the session with no owner answer recorded (the current build follows the choice in
brackets):

- PolyBench kernel headers were written by upstream's `header-gen.pl` but hold only size and
  type macros (treated as data; otherwise all 30 kernels go).
- speexdsp builds with `-DCONFIG_TI_C6X`, which pretends to be another platform (not taken;
  speexdsp rejected).
- multimon-ng `BCHCode.c` has a non-commercial notice (left out; only FLEX uses it, and FLEX is
  dropped anyway).
- FLAC has an integer-only define upstream exposes no option for (not used; normal float build).
- Restrictive licences kept under "any licence": TACLeBench `epic` (education and research only)
  and `fmref` (no licence statement); LLVM Olden (9 programs), MallocBench cfrac, McCat 18-imp
  and Fhourstones (not for profit).

## Rejected and dropped sources

"Research" means rejected or not carried forward from the source research; "build" means
dropped when the archive was checked or built. Programs left out of kept projects are listed
too. Reasons come from the research and build reports of the corpus session.

| Candidate | Tier / group | When | Reason |
|---|---|---|---|
| `riscv-tests`, `riscv-arch-test` | Pretraining | Research | Partly script-generated (owner ruled generated code out); assembly with privileged instructions in the harness |
| Csmith programs | Pretraining | Research | Generated code |
| MiBench 1.0 | Pretraining | Research | No dated release found; most programs read input files and would need `main` rewrites. The LLVM suite's MiBench copy was also skipped |
| Mälardalen WCET | Pretraining | Research | No licence or copyright stated; all 35 programs are already in BEEBS and TACLeBench |
| GCC `gcc.c-torture` (gcc-12.1.0) | Pretraining | Research | Left for a second wave that was not taken up: tests need per-test flags, and the tag date and count were unverified |
| CHStone v1.11 | Pretraining | Research | Left for a second wave that was not taken up: mirror only, per-program licences unclear, about 5 new programs |
| TACLeBench powerwindow | Pretraining / TACLeBench | Build | Generated by Simulink Embedded Coder |
| TACLeBench test3 | Pretraining / TACLeBench | Build | Judged script-generated (a 10×10 grid of near-identical functions); nothing in the archive says so |
| TACLeBench susan | Pretraining / TACLeBench | Build | Fails to compile under gcc-base and clang-base (`wcclibm.h` `size_t` macro clash, implicit `sqrtf`/`expf`); licence is research-only |
| TACLeBench minver, st, ludcmp, statemate, petrinet | Pretraining / TACLeBench | Build | Duplicates of Embench code (statemate and petrinet are also generated) |
| BEEBS stringsearch1 | Pretraining / BEEBS | Build | Needs `fast.*.c`, which its headers say was generated by `gen` |
| BEEBS miniz | Pretraining / BEEBS | Build | Upstream builds it with `-fno-strict-aliasing`, which the manifest cannot express |
| BEEBS template | Pretraining / BEEBS | Build | Placeholder, not a benchmark |
| BEEBS duplicates (25 of Embench, 14 of TACLeBench) | Pretraining / BEEBS | Build | Skipped so each program appears once (the TACLeBench copy is kept) |
| LLVM Ptrdist bc, MallocBench gawk, perl, gs, Prolangs cdecl, VersaBench ecbdes | Pretraining / LLVM test-suite | Build | Generated code: yacc/lex output, `awk.tab.c`, `perly.c`, `arch.h` written by `genarch.c`, `des_locl.h` generated from `des_locl.org` |
| LLVM olden-bh, prolangs-compiler, prolangs-loader, prolangs-simulator, TimberWolfMC | Pretraining / LLVM test-suite | Build | Need `-fcommon` (multiple-definition link errors); no per-program flags |
| LLVM p2c | Pretraining / LLVM test-suite | Build | Clang 19 error even under gnu89: redefinition of `logf` |
| LLVM bison, assembler | Pretraining / LLVM test-suite | Build | Clang 19 `-Wint-conversion` errors even under gnu89 |
| LLVM make, unix-smail, netbench-url, archie-client | Pretraining / LLVM test-suite | Build | Need headers newlib lacks: `<dirent.h>`, `sys/utsname.h`, `sys/socket.h`, `netinet/in.h` |
| LLVM duplicates (CoyoteBench huffbench, Misc whetstone, BenchmarkGame n-body and fasta, Ptrdist anagram, flops-1 to flops-8, fldry, RealMM) and the suite's PolyBench, MiBench, mediabench and gcc-c-torture copies | Pretraining / LLVM test-suite | Build | Copies or near-copies of programs already in the corpus or of suites not taken |
| LLVM npb-is, versabench-bmm | Pretraining / LLVM test-suite | Build (after merge) | Images too large: 277 MB and 12.7 MB per image, mostly data; together 12.2 GB of a 14 GB `corpus/images` |
| wolfSSL, Mongoose, picoTCP, mJS | Purposeful | Research (first pass) | GPL or commercial; rejected before the owner allowed any licence and not researched again. picoTCP also showed no in-archive port or config |
| MicroPython | Purposeful | Research (first pass) | Needs its build system for generated headers |
| grbl, TinyUSB, bootloaders, OpenSBI | Purposeful | Research (first pass) | Need a hardware port or privileged instructions |
| Duktape 2.7.0 | Purposeful / interpreters | Research | `duktape.c` and `duk_config.h` are generated by Python tooling |
| PCRE2 10.40 | Purposeful / parsers | Research | No `config.h` or `pcre2.h` in the archive, only `.generic` templates that would have to be copied |
| expat 2.4.8 | Purposeful / parsers | Research | No `expat_config.h` ships; only `winconfig.h`, which includes `<windows.h>` |
| lwIP 2.1.3 | Purposeful / network | Research | `arch/cc.h` lives in the separate contrib archive, not the release |
| FreeRTOS-Kernel V10.4.6 | Purposeful / OS | Research | No `FreeRTOSConfig.h` in the archive; the RISC-V port's critical sections use privileged CSR instructions |
| nanopb | Purposeful / network | Research | No pre-2022-06 tag could be verified (dates look re-tagged); examples ship generated `.pb.c` |
| spandsp | Purposeful / modems | Research | No release or tag before 2022-06; autotools-generated headers |
| minimodem | Purposeful / modems | Research | Float; needs FFTW and audio I/O |
| libfec | Purposeful / modems | Research | `config.h` is generated by configure and does not ship |
| libcsp | Purposeful / comms | Research | waf build generates `csp_autoconfig.h` |
| ODAS | Purposeful / beamforming | Research | No tags; needs ALSA, FFTW and threads |
| Spatial_Audio_Framework | Purposeful / beamforming | Research | Float; depends on BLAS/LAPACK |
| srsRAN, libosmocore, libswiftnav | Purposeful / cellular, GNSS | Research | Not assessed. Research notes: srsRAN has CMake-generated headers and an FFTW dependency; libosmocore showed no pre-cutoff tag and generates `config.h` |
| csdr, libsamplerate, Dire Wolf, libacars, libcorrect, linmodem | Purposeful / SDR, modems | Research | Not carried into the candidate table; the reason was not recorded. Research notes: csdr and libsamplerate float-only (libsamplerate's `config.h` not shipped); Dire Wolf tied to ALSA, sockets and threads; libacars bundles asn1c-generated C and a CMake `config.h`; libcorrect has no pre-cutoff commit found; no linmodem source found |
| Radar code | Purposeful / radar | Research | Nothing qualified: no open C radar library from before 2022-06. The nearest are LLVM VersaBench `beamformer` and TACLeBench `audiobeam` (both kept, pretraining) |
| liquid-dsp v1.4.0 | Purposeful / DSP | Build | `liquid.internal.h` includes a configure-generated `config.h` (about 270 sources); not in the tag or release assets |
| speexdsp 1.2.0 | Purposeful / DSP | Build | Needs configure-generated `speexdsp_config_types.h`; the `-DCONFIG_TI_C6X` workaround was not taken (1.2.1 is 2022-06-16, past the cutoff) |
| ft8_lib 0.1 | Purposeful / radio | Build | The FT8 code is C++; the only C is the bundled KISS FFT |
| dump1090 v7.2 | Purposeful / radio | Build (at merge) | `dump1090.h` includes `<sys/ioctl.h>`, which the toolchain lacks, blocking all Mode S decode and demodulation; `dsp/generated` is generated; only the CPR test program was left |
| codec2 COHPSK modem | Purposeful / codec2 | Build | `rx_filter_coh()` is C99 plain `inline` with no external definition, so 12 of 42 images (O0, Os, Oz, clang-noinline) fail to link; needs `-fgnu89-inline`, and `cstd = "gnu89"` breaks other files |
| multimon-ng FLEX (`demod_flex.c`, `BCHCode.c`) | Purposeful / multimon-ng | Build | `demod_flex.c` is an incompatible-pointer-types error under GCC 15 with no flag to relax it; `BCHCode.c` is only used by FLEX and has a non-commercial notice |

Files left out of kept projects (reasons in each project's notes in `corpus/SOURCES.md`): RTKLIB
`rtkcmn.c`, `stream.c`, `rtksvr.c`, `streamsvr.c`, `postpos.c`, `convrnx.c`; codec2 `codec2.c`,
`freedv_*.c`, `newamp2.c`, `phi0.c`; BearSSL's generated files and TLS engine; Mbed TLS TLS
(built with the in-archive `config-no-entropy.h`); rtl_433's Mongoose-based files; FatFs's
`diskio.c` template; Lua `luac.c`.

## State on 2026-11-14 (end of the corpus session)

- **Remote:**
  - PR #15 "README changes" was merged into `main` during the session (from the session log).
  - PR #16 (https://github.com/Sweet-Rice/Accelerated-Dragon/pull/16, branch
    `scrambler/cpp-port`): C++ port of the scrambler hot path, byte-identical to the Python
    reference. Merged into `main`.
- **Local checkout:** branch `corpus/two-tier` (off `docs/concise-readmes`). Everything is
  uncommitted, including this file; the owner commits only on request. The C++ port files in
  this checkout are identical to `main`. `scripts/scramble_corpus.py` and `.gitignore` differ
  from `main` and need a hand merge when this branch moves onto it.
- **Corpus:** 35 projects (7 pretraining, 28 purposeful), 13,834 images, 290,148,062 bytes of
  project code.

  | Tier | Projects | Images | Project code |
  |---|---:|---:|---:|
  | Pretraining (embench-iot, coremark, tacle-bench, beebs, polybench, llvm-test-suite, llvm-test-suite-gnu89) | 7 | 10,852 | 58.66 MB |
  | Purposeful | 28 | 2,982 | 231.49 MB |

  - Profiles: `gcc-base` plus six Clang 19.1.1 profiles; the original 396 GCC images keep their
    names and hashes.
  - 68 images are rejected by the relocation exporter: 64 Clang `-nolibc` images of slre and
    sglib-combined, and the 4 GCC slre O2/O3 `-nolibc` images.
  - 730 images are eligible for the randomized lane.
  - Splits are in `corpus/splits/`: `heldout_projects.txt`, `heldout_seeds.txt`,
    `train_seeds_stage_a.txt`, `train_seeds_stage_b.txt`.
- **Data:**
  - Old generated data (`scrambled`, `pilot`, `train-4seed`) was moved, not deleted, to
    `data/_old-2026-11-14/` (37 GB).
  - Generation finished on 2026-11-14 with the C++ backend (`AD_SCRAMBLER_BACKEND=native`).
    `data/v2-logs/run_full.sh` scrambled seeds 0–79 into `data/scrambled-v2` (301 GB, 721
    encodings); `data/v2-logs/run_datasets.sh` built the three datasets with `--verify`. Both
    scripts are re-runnable and skip steps that left a `done-*` marker.

    | Dataset | Windows | Tokens | Splits | Tier mix (pretraining / purposeful) |
    |---|---:|---:|---|---|
    | `data/stage-a` | 1,348,000 | 2.76B | train 1,280,865; seen 67,135 | 80.0% / 20.0% |
    | `data/stage-b` | 1,348,000 | 2.76B | train 1,280,280; seen 67,720 | 20.0% / 80.0% |
    | `data/eval` | 924,756 | 1.89B | heldout_programs 531,605; heldout_encodings 322,728; heldout_both 70,423 | 81.5% / 18.5% |

  - All three report `verify: ok`, shortfall 0 and no warnings. A separate check of the shards
    found no held-out seed or program group on the train side, no window shared between the
    evaluation set and either stage, and 62,571 windows shared between the stages, all in the
    real-RISC-V lane (shared by decision).
  - Stage A holds 5.6% L0 windows against a requested 10%: the pretraining tier has too little
    real-RISC-V code for its share, and the rest went to L1–L4.
  - The evaluation set takes 4 windows per held-out (encoding, image) pair. 40,937 of its
    windows come from the six held-out purposeful projects (16,947 of them under held-out
    seeds).
  - The 20% held-out program draw covers the pretraining tier only
    (`--heldout-programs-tiers pretraining`); in the purposeful tier only the six listed
    projects are held out.

## Commands and gotchas

The commands below are the pre-v2 ones and write to old paths. The current Script 1 and
Script 2 runs are `data/v2-logs/run_full.sh` and `data/v2-logs/run_datasets.sh`; the build
command is unchanged (`--profiles` selects build profiles).

```sh
set -a; . ./.env; set +a
.venv/bin/python scripts/build_corpus.py --jobs 14
.venv/bin/python scripts/scramble_corpus.py --corpus corpus/images --out data/scrambled --seeds 0:16 --levels 0,1,2,3,4 --randomize both --include-identity --jobs 14 --force
.venv/bin/python scripts/make_training_data.py --scrambled data/scrambled --out data/train --windows-per-image 16 --max-chunks 4 --exclude-origin toolchain-lib --heldout-seeds 0.25 --heldout-programs 0.2 --split-seed 1 --rng-seed 1 --jobs 14 --verify
```

- `make_training_data.py` needs an empty `--out` and has no `--force`. Use `--stride` in place
  of `--windows-per-image` for coverage-based sampling.
- The 4-seed dataset used `--split-seed 1 --rng-seed 1`; the defaults are 0.
- Only `-nolibc` images pass Ronald's relocation exporter, so only they can use `--randomize`.
  They are built with `-fno-section-anchors` (GCC only; Clang rejects the flag and does not need
  it). The exporter rejects `R_RISCV_RELAX`, so prebuilt
  toolchain libraries cannot be in randomized images.
- Functions with instructions outside RV32IMC (the toolchain's `_start` CSR write) are carved
  out of code ranges; toolchain library regions are tagged and excluded from windows.
- Tests: `pytest` with `.env` loaded; 115 in `tests/harness/corpus`, 1,270 overall on the PR #15
  branch. On `corpus/two-tier`, before the C++ port was applied: 210 corpus tests and 1,365
  overall (from the session log; not rerun since). `pyproject.toml` now sets
  `testpaths = ["tests"]`, because extracted upstream archives under `corpus/_work/src` contain
  their own `test_*.py` files.
- Working mode the owner set: the main session coordinates; Opus subagents do the work; Sonnet
  5.5 for research. Commit or push only when asked. No attribution lines in commits or PRs.
