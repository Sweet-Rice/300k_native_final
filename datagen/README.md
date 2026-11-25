# pipeline: template-free training-set builder

`scripts/build_dataset.py` builds training windows straight from a flat corpus directory
(`<stem>.bin` + `<stem>.ranges.json`), with no pre-scrambled template tree:

    corpus  ->  plan (splits, hold-outs, dedup, quotas; capacity measured once per image)
            ->  one window slot per scrambled window, one fresh seed per slot
            ->  scrambled windows (ordinary: only the window's instructions are scrambled;
                randomized: whole image in the slot's layout, one window sampled)

It is gen-native's `make_training_data.py` (all C++ ports in `src/`, every builder fix: window-only
scrambling, FRESH_PART job splitting with the "part beyond the realised positions writes nothing"
fix, 8,000-window in-flight bound, gc.freeze before fork, dead-worker detection via
`_get_or_raise`/`WorkerDied`, workers capped at hardware threads) plus a `--corpus` mode. With
`--corpus` the template index is synthesised in memory: the identity lane plus, for each of
`--passes N` passes, one *virtual template* per scrambler lane (l0, l1, l1-r, l2, l2-r, l3, l3-r,
l4, l4-r) holding every image (randomized lanes: `randomize_ok` images; plain lanes and identity
drop nolibc twins, as `scramble_corpus.py --skip-nolibc-twins` did); the identity lane (L0) also
gets one placement per pass (`p<k>-identity`), else L0 is capacity-bound at 6.6M (8.7 %). A virtual template is never
scrambled: like the real templates under `AD_FRESH_WINDOW_ONLY=1` it only supplies (image, level,
layout lane, capacity) and the task key that places windows. So `--passes N` = how many
independent placements per image and lane are allowed. Splits, hold-outs, quotas
(`--target-windows --tier-weights --project-cap --level-weights --profile-weights`), dedup, seeds
(`--seed-base`, alias of `--fresh-seed-base`; slot s tries base + 64 s + r) and the record format
are the builder's own, unchanged. `--corpus` implies `--fresh-encodings`.

The draft that was here (a separate rewrite, never tested) is kept in `_draft/`.

## Commands

    cd pipeline
    export PYTHONPATH=src AD_SCRAMBLER_BACKEND=native AD_FRESH_WINDOW_ONLY=1
    ../.venv-train/bin/python scripts/build_dataset.py --corpus ../corpus3/images --passes 12 \
        --out OUT --emit train,seen --target-windows N ... [--plan-only] [--verify]
    recipes/stage-b-ext100k.sh                 # the 6.6M-window set (JOBS=16 PASSES=12 by default)
    recipes/stage-b-ext100k.sh --plan-only     # plan + budget only (a few minutes)

Rebuild the native module if needed: `../.venv-train/bin/python setup.py build_ext --inplace`
(`src/` is a copy of gen-native/src with the built `.so`).

New options (everything else as in gen-native):

| option | meaning |
|---|---|
| `--corpus DIR` | plan from a flat corpus directory (exclusive with `--scrambled`) |
| `--passes N` | virtual templates per lane (default 4) |
| `--no-skip-nolibc-twins` | keep nolibc twins in plain lanes and identity |
| `--disjoint-encodings-from DIR` | fresh seeds/language_ids must not appear in DIR (any split, templates included); unlike `--disjoint-from` the hold-out fingerprint need not match. Re-checked by `--verify` |
| `--heldout-superset-of DIR` | fail unless every `holdout_sets.groups`/`projects` of DIR is held out here |
| `--plan-only` | stop after the budget; log placed/shortfall/levels |
| `--seed-base N` | alias of `--fresh-seed-base` |

`AD_FRESH_PACK` must stay on (default) for `--corpus`: an image's tasks (identity + passes x 9
lanes) are ordered together and packed into one job (up to 128 tasks / 256 windows, zero-count
tasks included) so its source image is loaded and analysed once per job. Without packing the
100K smoke ran at ~200 windows/s.

## Measured (2026-11-23, combined corpus 16,186 images, 12 workers, nothing else running)

See `_test/` (`smoke.sh`, `checks.py`, `validity.py`, logs `j12.log`, `v12.log`, ...).

| check | result |
|---|---|
| planning (read corpus, plan, capacity once for 13,534 train-side images, budget) | ~40 s (corpus 1.7-3.3 s, capacity 17.4 s, 281,224 tasks) |
| 100K smoke (10/10/10/35/35, tiers 0.2/0.8, cap 0.25, passes 4) | 100,000 written, shortfall 0; build pass 264.5 s = 378 windows/s; peak PSS (all processes) 2.45 GB |
| level / tier shares achieved | L0 10.02, L1 10.00, L2 9.99, L3 35.00, L4 34.99 %; pretraining 20.0 / purposeful 80.0 % |
| fresh encodings | 89,982 scrambled windows, 89,982 unique language_ids and seeds, one window each; seeds 1,200,000,000-1,205,758,784 |
| disjointness | 0 shared seeds / language_ids with data/eval and data/stage-b-ext40k |
| hold-outs | 60 groups / 9 projects held out, superset of eval's 57 / 6; 0 train/seen windows from a held-out group or project (this run's or eval's) |

| decode check (`_test/validity.py OUT CORPUS 100`: decode every labeled start with the window's mapping rebuilt from its seed, compare with the source instruction; identity chunks == source bytes; ordinary lanes only) | 500 windows (100 per level), 102,143 instructions matched, 0 bad windows; negative control (next window's mapping) flags 80/80 scrambled windows |
| `--verify` | 5,000-window build on the same plan settings: ok (46 records/s at 12 workers). Not run to completion on the 100K build: at that rate it takes ~36 min (it re-derives every encoding, randomized ones on the whole image); on 6.6M it would take ~40 h, so verify a sample, not the full set |
| determinism | 5,000-window builds with `--jobs 4` and `--jobs 12`: all shards and encodings.npz sha256-identical |

Projection for `recipes/stage-b-ext100k.sh` (6.6M windows): at the measured 378 windows/s (12
workers) ~4.9 h; scaled to 16 workers ~3.6-3.8 h. The 100K smoke has ~7 windows per image, so
per-image costs (source analysis, identity loads) are amortised far less than in the 6.6M build;
the real rate should be at least this. Watch the first 10 minutes of the real build. The
template builder did 2.66M in 51 min (~870 windows/s at 15 workers).

6.6M recipe, `--plan-only` (12 workers): 30-32 s wall, 2.1-2.9 GB RSS, shortfall 0. Level shares
by passes: 4 -> (identity single-placement) L0 8.7 / L3 33.8 %; 8 -> 10.8/10.9/10.9/33.7/33.7;
12 -> 10.03/10.03/10.03/34.96/34.96 (recipe default); 16 -> 10.0/10.0/10.0/35.0/35.0.
Seeds for 6.6M slots: 1,200,000,000 .. 1,622,399,999 max (int32 limit 2,147,483,647); encoding_id
<= ~6.6M. Virtual template seeds are 2,140,000,000 + pass (stored only in template_encodings).
