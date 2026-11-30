# repro: the current model from scratch

`run_all.sh` runs `steps/NN-*.sh` in order, from downloads to the final model. Each step runs once:
when it exits 0 it is marked done in `state/` and skipped on a later run. The first step that fails
stops the chain, with no retries. Logs go to `logs/` (`chain.log` plus one log per step).

```bash
systemd-run --user --unit=repro300k -p MemoryMax=26G repro/run_all.sh
```

| Step | What it makes | Reproduces |
|---|---|---|
| 01 toolchains | xPack GCC 15.2.0 and LLVM 19.1.1, from their release pages, sha256-checked | the corpus toolchains |
| 02 native | the C++ scrambler and eval-scorer extensions | |
| 03 corpus | `build_corpus/images` from the pinned upstream archives (`corpus/make_combined.sh`) | corpus4 |
| 04 data-eval | `build_datagen/eval`, 400K windows (`--emit eval`) | `eval` |
| 05 data-stage-a | `build_datagen/stage-a`, 1.348M windows | `stage-a-fresh` |
| 06 data-stage-b | `build_datagen/stage-b`, 13.1M windows, plus its label cache | `stage-b-fresh`, `-ext`, `-ext40k`, `-ext100k`, `-extra` |
| 07 data-cosine | `build_datagen/cosine`, 13.2M windows, plus its label cache | `stage-b-cosine200k` |
| 08 train-stage-a | `runs/stage-a`: 20K steps, WSD | `runs/stage-a` |
| 09 train-stage-b | `runs/stage-b`: 60,972 steps at full peak with the curriculum | `runs/stage-b` |
| 10 train-stage-b2 | `runs/stage-b2`: the peak shift to half, 139,028 steps WSD | `runs/stage-b2` |
| 11 train-cosine | `runs/cosine200k`: 200K steps of cosine at 10% of the Stage B peak | `runs/cosine200k` (exact-format 0.620) |

Seeds, sizes, tier and level mixes, learning rates, warmups and step counts are the originals', read
from each dataset's `dataset.json` and each run's `log.jsonl`. Fresh-encoding seed ranges never
overlap:

| Dataset | Seed range |
|---|---|
| stage-a | 200M to 286.3M |
| cosine | 300M to 722.4M |
| eval | 800M to 812.8M |
| stage-b | 1.0e9 to 1.42e9 |

## Where it differs from the original history, and why

- **Corpus.** The original datasets came from three corpus versions; this chain builds today's
  corpus4 once from the pinned upstream archives and uses it everywhere.
  - Rebuilt images that differ from `corpus/images.sha256` are listed in
    `logs/corpus-hash-mismatches.txt` and accepted. The known cause is base-part Clang images that
    embed the compiler version string.
  - Recorded images that weren't built are listed in `logs/corpus-missing-images.txt`.
- **Eval set.** The original eval came from an older builder that wrote pre-scrambled template
  encodings. This one comes from `--emit eval`, which writes:
  - **`heldout_both`:** held-out programs, each window in its own fresh encoding.
  - **`heldout_programs`:** held-out programs in the identity encoding, which the trainer uses for L0.
  - **`heldout_encodings`:** every other program in fresh encodings.

  Scores are on new windows, so they compare to the original 0.620 only roughly.
- **Hold-outs.** Every dataset uses the same hold-outs: the 49 groups in
  `corpus/splits/stage-b-extra.heldout-groups` plus the 9 projects in `corpus/heldout_projects.txt`.
  The original Stage A and early Stage B sets drew a 20% hold-out instead and restricted training to
  `train_seeds` lists, an option the builder no longer has.
- **Stage B data.** One dataset replaces the original five. It has the same total and their combined
  level mix, and it is all present from step 0; the original `stage-b-extra` joined at step 14,000,
  which the trainer no longer supports.
- **Stage B part 1.** The original was a 200K-step WSD run, stopped by hand at step 60,972 while
  still flat. Here it is a `constant` schedule (same 500-step warmup) of exactly 60,972 steps, so
  its weights match that stopping point.
- **Batch order.** The original Stage B runs read a precomputed batch-order file (`--data-feed`,
  since removed), and were stopped and resumed a few times. Here batches come from the level sampler
  with the run's seed. GPU training is not bit-deterministic, so expect close scores, not equal
  weights.
