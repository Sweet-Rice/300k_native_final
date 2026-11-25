# Refactor plan (branch `refactor`, from tag `compress-2`)

Goal: a structure the owner can explain and maintain. Outputs (losses, shards, dataset.json, corpus
images, checkpoint format) stay identical; Ronald's scrambler logic is not edited.

## Audit (10 min, from `compress-2`)

| # | Problem | Where | Severity |
|---|---------|-------|----------|
| A1 | Two packages both named `harness`, joined by `__path__.append(...)` in `training/src/harness/__init__.py`; both pyprojects claim the same project name `accelerated-dragon` | `training/src/harness`, `datagen/src/harness` | high |
| A2 | `build_corpus.py` puts `datagen/src` on `sys.path`; trainer tests load `scripts/train_encoder.py` via `importlib.util.spec_from_file_location` | `datagen/scripts/build_corpus.py`, `training/tests/.../test_stage_{a,b}.py`, `test_muon.py` | high |
| A3 | Monolithic scripts mixing CLI, planning, I/O, logic: `build_dataset.py` 2,318 lines, `train_encoder.py` 1,263 (two ~250/360-line loop functions), `build_corpus.py` 1,100, `vit/data.py` 1,045 | | high |
| A4 | Absolute `/home/ptran/...` paths in run, launch, probe and recipe scripts | `runs/*.sh`, `lr-tune-stage-a/run_probe.sh`, `datagen/recipes/*.sh`, `corpus/*.sh` | medium |
| A5 | LR tuning copy-pasted per stage (`run_probe.sh`, `halving.py`, `read_range.py`); stage A/B copies differ only in data, ratio, metric | `lr-tune-stage-a/`, untracked `lr-tune-stage-b/` | medium |
| A6 | Exit code 1 means both "non-finite loss" (trainer) and "uncaught exception" (Python) | `train_encoder.py` | medium |
| A7 | A test cache (`training/runs/cache/ds-base/*.npy`, 250K lines) is committed | `training/runs/cache` | low, trivial |
| A8 | C++ scrambler module keeps process-global `State g`, `OrdinaryState go`, `UnitsState gu` with owned `PyObject*` | `scrambler/native/module.cpp` | low (single-threaded CPython use) |
| A9 | Magic numbers (AdamW/Muon ratios 0.025 / 0.06, tie gap 0.01, EMA 0.8) live only in shell/py one-offs | LR-tune scripts | low |

## Plan (highest value first; stop at the time box)

1. Package layout (A1, A2): `datagen/src/harness` -> `datagen/src/datagen` (subpackages `scrambler`
   [Ronald's, moved whole], `corpus`); `training/src/harness/vit` -> `training/src/vit`. Distinct
   project names; training declares datagen as a dependency. pytest gets `pythonpath` from
   pyproject; no `sys.path`/`__path__` edits; no importlib loading of scripts.
2. Trainer split (A3, A6): `train_encoder.py` -> package `vit.trainer` (`config`, `schedule`,
   `checkpoint`, `stage_a`, `stage_b`, `cli`); thin script; named exit codes.
3. Hard-coded paths (A4): scripts derive the repo from their own location; data/venv roots from
   `AD_ROOT` / `AD_DATA` / `AD_PYTHON` env vars with the current values as defaults.
4. One LR-tuning tool (A5, A9): `tools/lr_tune/` with `probe.sh STAGE`, `halving.py --stage`,
   `read_range.py`; one run script per stage.
5. `build_dataset.py` split into `datagen.dataset` modules (plan / fresh / shards / verify / cli).
6. A7: untrack the committed cache. A8: document, leave (see below).

## Done (see `git log compress-2..refactor`)

```
env.sh                      locations (AD_DATA, AD_CORPUS, AD_PYTHON, AD_CACHE_ROOT) + PYTHONPATH
runs/run_stage_a.sh, launch_stage_a.sh
tools/lr-tune/              probe.sh A|B, halving.py A|B, read_range.py (one tool, both stages)
datagen/  (project accelerated-dragon-datagen, package datagen)
  scripts/                  build_dataset.py, build_corpus.py: thin entry points; export_sidecar.py
  src/datagen/scrambler/    Ronald's scrambler (moved whole; only import paths/docstrings touched) + native/
  src/datagen/corpus/       elf, labels, windows (shared with training)
  src/datagen/dataset/      common, cli, plan, budget, sampling, fresh, tasks, build, document, verify
  src/datagen/corpus_build/ common, manifest, profiles, fetch, image, jobs, render, cli
  tests/scrambler/
training/ (project accelerated-dragon-vit, depends on datagen; package vit)
  scripts/train_encoder.py  thin entry point
  src/vit/trainer/          config, schedule, checkpoint, loop (shared by both stages), stage_a, stage_b, cli
  src/vit/data/             common, curriculum, loading, compact, batches, sampling, monitor, checks
  src/vit/                  model, losses, muon, train (step + eval), metrics (+ native/)
  tests/
```

Exit codes: 1 is now only Python's uncaught exception. Trainer: 0/2 usage/3 stopped/4 non-finite.
Dataset builder: 0/2 usage/3 fresh-encoding rule/4 verify errors. Corpus builder: 0/2 bad
input (was SystemExit=1 from library code)/4 images failed.

Also: untracked the committed test cache; dropped metrics.py.python-only (unreferenced copy);
fixed a --data-feed bug (with one --data and no --cache-root, feed datasets were opened from
--data's cache and always refused).

## Still poor (left on purpose or for lack of time)
- Long functions: run_stage_b (275 lines), render_markdown (240), the two parse_args (218/101),
  datagen.dataset.build.build (175), allocate (151). The stage loops share their machinery now
  (vit.trainer.loop) but each loop body is still one function.
- render_markdown reads REPO/corpus/profiles.toml itself instead of the --profiles-file given.
- datagen.corpus_build.common.REPO points into the source tree (default manifest/outputs and the
  exporter script), so that package only works from a checkout, not from a wheel.
- export_sidecar.py stays a script (it is run as a subprocess) and a test loads it with importlib.
- training tests share fixtures by importing test_stage_a (`from .test_stage_a import ...`)
  instead of a conftest.py.
- No run_stage_b.sh: the Stage B recipe (data list, schedule, steps) is not in the repo yet.
- Two dataset.json notes still say `harness.scrambler` (kept for byte-identical output).

## Not changed, on purpose
- C++ globals (A8): moving them into module state touches every entry point of a 1,850-line
  binding file; byte-identical output is easy to break and hard to verify in the time box. The
  state is documented in module.cpp's header instead.
