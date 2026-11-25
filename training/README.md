# training

ViT encoder training for the scrambled-ISA field decoder.

- `scripts/train_encoder.py`: thin entry point for Stage A (masked patch modeling) and Stage B
  (supervised fine-tuning); the trainer itself is the package `vit.trainer`:
  `config` (arguments), `schedule` (rates, level shares, sampler), `checkpoint` (formats, resume
  rules), `loop` (what both loops share: exit codes, signals, run log, interval stats),
  `stage_a`, `stage_b`, `cli`.
- `src/vit/`: data loading (package `data`: constants, curriculum, loading, compact cache,
  batches, sampling, monitor, checks; everything re-exported from `vit.data`), model (`model.py`), losses, Muon, train step and
  evaluation (`train.py`), metrics; `native/metrics_native.cpp` is the C++ eval scorer
  (`vit._native_metrics`).
- Package `vit` depends on package `datagen` (`../datagen`: window records and labels). Install
  both into the venv with `pip install -e ../datagen -e .`, or run from source with
  `PYTHONPATH=src:../datagen/src`.
- Build the scorer once: `python setup.py build_ext --inplace`.
- Tests: `python -m pytest` (pyproject puts `src` and `../datagen/src` on the path).

## train_encoder.py

On a ROCm device, PyTorch's fused attention needs TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 in
the environment before torch starts; without it the attention scores are materialized. The
script reports whether it is set and does not set it.

Stage A (training.md "Stage A", "Optimizer settings", "Monitoring"): masked patch modeling on
the `train` split, of which only `bytes` and `level` are loaded (raw bytes stay in host
memory; bits are unpacked on the device). Each step draws `--batch` windows with the level
mix 10/20/20/25/25% (`LevelSampler`, with replacement; `--shares` or `--curriculum`
change the mix, see `level_shares`) and a 15% span mask; both depend only
on (`--seed`, step), so a resumed run follows the same trajectory. AdamW at peak 5e-4, 1,000
warmup steps, cosine to 10% at step 20,000, clip 1.0, dropout 0, bf16 autocast. Every
`--log-every` steps (100) a "train" record: loss and masked accuracy averaged over the
training batches since the last record, learning rate, gradient norm before clipping (mean and
max), patches per second, elapsed training time. Every `--eval-every` steps (2,000), at the
last step and before the first step of a fresh run, an "eval" record on the monitor set: up to
`--monitor-per-level` fixed windows per level of `--monitor-split` (default `seen`, which
shares encodings and programs with train; use a held-out split when the dataset has one), each
with a fixed mask; loss and masked accuracy overall and per level, and per-bit accuracy per
field type and per level x field type. Checkpoints (`OUT/step-NNNNNNNN.pt`) every
`--ckpt-every` steps (2,000), on stop and at the end; the last `--keep` (3) are kept, plus
`OUT/best.pt` at the lowest monitor loss (the docs' "best by exact-format rate" needs Stage B
outputs, so Stage A uses the monitor loss). At the end `OUT/encoder.pt` holds the embedding
and encoder weights only (no heads) for Stage B (`vit.train.load_encoder_weights`).
SIGINT or SIGTERM finishes the current step, checkpoints and exits 3; `--resume auto`
continues. All files are written to a temporary name and renamed.

Optimizer (both stages): AdamW by default, as the docs specify. `--optimizer muon` trains the
encoder blocks' attention and MLP matrices with Muon (`vit.muon`; query, key and value
orthogonalised separately unless `--muon-qkv stacked`) and everything else with AdamW at
`--lr`. Both rates follow the same warmup and cosine from their own peaks (`--muon-lr` for
Muon) and both are logged ("lr", "lr_muon"). The gradient clip stays one global norm. A Muon
checkpoint records "optimizer_kind" and the Muon settings, and a resume must pass the same
ones; a checkpoint without "optimizer_kind" is an AdamW checkpoint.

Speed (both stages): `--attention sdpa --compile` runs the encoder blocks as a hand-written
pre-norm block with scaled_dot_product_attention and compiles the embedding and blocks
(`vit.model`). Neither
flag changes the parameters, the state dict or the mathematics (results differ by float
rounding only), so they are recorded in the start and resume records but a resume may change
them. `--compile` applies to training steps only; evaluation runs uncompiled (see
`ViTEncoder.compile_encoder`).

Stage B (training.md "Stage B", "Optimizer settings", "Monitoring"; model.md "Decisions"):
`L_type + L_group + L_start + L_len + 0.5 L_SupCon` with the cut-instruction rule, on the `train` split. Starts from `--encoder` (a Stage A
`encoder.pt`: embedding and encoder weights) with fresh heads and a fresh optimizer; without
`--encoder` from random init (the no-pretraining baseline B2); the log says which. All
labels are read from a compact, memory-mapped cache (`vit.data.open_compact_split`,
built once under `--cache`, default `runs/cache/<dataset name>`; 12.2 GiB for 1.28M
windows instead of 37 GB), so RAM holds only what the batches touch. Each step draws
`--batch` windows by level with the curriculum shares of its step (`curriculum_shares`:
the table's 20,000-step ranges, stretched when `--steps` differs), with replacement,
depending only on (`--seed`, step); a background thread prepares the next step's batch.
`--shares` fixes the mix; `--curriculum` gives a table with absolute step boundaries.
AdamW group peak 3e-4, 500 warmup steps, cosine to 10% (`--schedule wsd`: flat at the peak,
then cosine over the last `--decay-steps`), clip 1.0, bf16. Every `--log-every`
steps a "train" record: each term averaged since the last record, learning rate(s), gradient
norm (mean and max), the curriculum shares and windows drawn per level, patches per second,
resident memory, GPU peak. Every `--eval-every` steps, at the last step and (unless
`--no-eval-at-start`) before the first, one "eval" record per monitor set: `--monitor-split`
of `--data` (default `seen`) and each of `--eval-splits` of `--eval-data` (default
`heldout_encodings`; a level the split lacks, L0 here, comes from that dataset's
`heldout_programs`), up to `--monitor-per-level` fixed windows per level; each loss term and
the metrics that need no segmentation decoder (field-type macro-F1, field F1, exact-format rate,
length accuracy, clustering ARI), computed with TRUE starts and lengths, overall and per level;
exact-format and field F1 also at field-decoder threshold 1.5. `OUT/best.pt` keeps the step
with the highest overall exact-format rate on the last eval split, or on `--monitor-split`
when there is no `--eval-data`. Checkpoints, `--keep`, `--stop-at`, signals and
`--resume auto` as Stage A; a resume must keep the trajectory settings plus `--encoder`,
`--eval-data` and `--eval-splits`. At the end `OUT/model.pt` holds the full weights for
inference. Accumulation: `L_type` and `L_start` are exact; `L_len`, `L_group` and
`L_SupCon` average micro-batch means (see `vit.train`).

The dataset directory is `--data` or `$AD_TRAIN_DATA`.

Exit status: 0 when the run finished (or reached `--stop-at`), 2 on bad arguments or inputs,
3 when stopped by a signal, 4 when the loss or gradient norm became non-finite (no checkpoint
written). 1 is Python's own status for an uncaught exception.
