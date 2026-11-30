# training

ViT encoder training for the scrambled-ISA field decoder.

- `scripts/train_encoder.py`: entry point. The trainer is `vit.trainer`: `config` (arguments,
  provenance stamp), `checkpoint` (file formats, resume rules), `evaluate` (monitor sets and eval
  lines), `loop` (one training loop for both stages, `main`).
- `src/vit/`: `model.py`, `losses.py`, `metrics.py`, `optim.py` (Muon + AdamW, learning-rate
  schedules), `data/` (dataset loading, compact label cache, batches, level sampler);
  `native/metrics_native.cpp` is the C++ eval scorer (`vit._native_metrics`).
- Build the scorer once: `python setup.py build_ext --inplace` (Stage B eval needs it).
- Package `vit` depends on `datagen` (`../datagen`). Install both with
  `pip install -e ../datagen -e .`, or run from source with `PYTHONPATH=src:../datagen/src`.
- Tests: `python -m pytest`.

## train_encoder.py

On ROCm, fused attention needs TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 set before torch starts;
the run header says whether it is.

Both stages use one loop and differ only in objective, data and final file:

- Stage A (`--stage A`): masked patch modeling on the `train` split of one dataset (bytes and level
  in RAM). Span masks depend only on (`--seed`, step). Monitor: fixed windows and masks of
  `seen`; best.pt has the lowest monitor loss. The end writes `OUT/encoder.pt` (encoder weights).
- Stage B (`--stage B`): `L_type + L_group + L_start + L_len + 0.5 L_SupCon` on the `train` splits
  of one or more `--data` datasets (a folder with `segments.json` stands for its segments), labels
  memory-mapped from a cache under `--cache-root/<dataset name>`. Starts from `--encoder` (Stage A
  weights, fresh heads) or `--init-model` (full weights). Eval sets: `seen` plus each of
  `--eval-splits` of `--eval-data`; best.pt has the highest exact-format rate on the last one.
  The end writes `OUT/model.pt`.

Optimizer: Muon on the encoder blocks' attention and MLP matrices (q, k and v orthogonalised
separately), AdamW on everything else. Each parameter group keeps its own peak rate (`--lr` for
AdamW, `--muon-lr` for Muon) and every step sets `lr = peak * factor(step)`.

Schedule (`--schedule`): linear warmup over `--warmup` steps (default 1000 for Stage A, 500 for
Stage B), then
- `wsd`: flat at the peak, half cosine to `--final-ratio` over the last `--decay-frac` of steps
  (or `--decay-steps`);
- `cosine`: half cosine to `--final-ratio` over the whole run;
- `constant`: flat.
A new schedule is one function in `vit/optim.py` and one entry in `SCHEDULES`.

Level mix (`--shares`): fixed shares `10,10,10,35,35`, or a curriculum by absolute step,
`0:50,50,0,0,0;2000:10,40,50,0,0;...` (each entry holds until the next). Each step's levels and
windows depend only on (`--seed`, step), so a resume draws the same batches.

Every `--log-every` steps a "train" record goes to `OUT/log.jsonl` and a line to stdout; every
`--eval-every` steps one "eval" record per monitor set. Checkpoints every `--ckpt-every` steps
(the last `--keep` are kept, plus best.pt). SIGINT or SIGTERM finishes the step, checkpoints and
exits 3; `--resume auto` continues the run in `--out` and refuses changed trajectory settings.

Exit status: 0 done, 2 bad arguments or inputs, 3 stopped by a signal, 4 non-finite loss or
gradient norm.
