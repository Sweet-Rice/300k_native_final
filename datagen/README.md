# datagen

Builds the corpus images and the training windows.

- `scripts/build_corpus.py`: thin entry point of package `datagen.corpus_build` (modules
  `image` (fetch, compile, ingest, sidecars), `cli` (manifest, profiles, jobs), `render`), which compiles the pinned upstream sources (`../corpus/sources.toml`,
  profiles in `../corpus/profiles.toml`; run it through `../corpus/make_combined.sh`) into flat RV32 images plus `<stem>.ranges.json` sidecars.
  `scripts/export_sidecar.py` is the relocation exporter it runs for the randomized lane.
- `scripts/build_dataset.py`: thin entry point of package `datagen.dataset`, which plans splits,
  hold-outs and quotas over a flat corpus directory and writes labeled windows, one fresh
  scrambler encoding per scrambled window (modules: `cli` (arguments,
  memory guard, segments), `plan` (index, hold-outs, quotas), `work` (worker side), `build` (pool,
  encodings, dataset.json); the native scrambler is required). Recipes:
  `recipes/stage-b-ext100k.sh` (6.6M windows; `--plan-only` for the plan alone),
  `recipes/stage-b-extra.sh` and `recipes/stage-b-cosine200k.sh`.
- `src/datagen/scrambler/`: Ronald's reference scrambler (do not edit the `.py` files) and our
  C++ accelerator in `native/` (`datagen.scrambler._native`, selected by
  `AD_SCRAMBLER_BACKEND=native`). Every native entry point returns exactly the reference result
  or declines, in which case the Python reference runs.
- `src/datagen/corpus/`: ELF ingest (`elf.py`), per-bit labels (`labels.py`) and window
  sampling (`windows.py`), shared with `training/`.

Package `datagen` (project `accelerated-dragon-datagen`): `pip install -e .`, or run from source
with `PYTHONPATH=src` (the recipes source `../env.sh`, which sets it). Build the extension once:
`python setup.py build_ext --inplace`.
