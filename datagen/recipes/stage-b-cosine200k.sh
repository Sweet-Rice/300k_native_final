#!/bin/bash
# Builds data/stage-b-cosine200k: fresh data for a 200K-step Stage B run with cosine decay the whole way.
# 200,000 steps x 64 = 12.8M train draws; target 13,200,000 windows (margin for seen-frac 0.02).
# Levels fixed at the final mix 10/10/10/35/35 for the whole run (no curriculum).
# Corpus: $AD_CORPUS (build_corpus/images: all 88 built projects). Tiers pretraining 0.2 / purposeful 0.8,
#   project cap 0.25. Hold-outs as stage-b-extra: its fixed group list + corpus/heldout_projects.txt;
#   --heldout-superset-of data/eval checks eval's hold-outs.
# Seeds: base 300,000,000 x 32 per slot: 13.2M slots end below 722,400,000. Clear of every earlier
#   range (eval 64-79, b-fresh 1M-75.3M, a-fresh 200M-281.4M, b-ext 900M+, ext40k 1.0e9+, ext100k
#   1.2e9-1.58e9, extra 1.7e9-1.77e9, seen 2.14e9); encodings checked disjoint from eval + all Stage B sets.
# Memory: kept under MEMORY_GB (default 20): planned in segments if needed, checked while running.
# Usage: [JOBS=12] [MEMORY_GB=20] [PASSES=N] recipes/stage-b-cosine200k.sh [extra builder args, e.g. --plan-only]
source "$(dirname "$0")/../../env.sh"
cd "$AD_REPO/datagen" || exit 1
export AD_FRESH_WINDOW_ONLY=1 AD_SCRAMBLER_BACKEND=native PYTHONDONTWRITEBYTECODE=1
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
D=$AD_DATA
OUT=${OUT:-$D/stage-b-cosine200k}
exec /usr/bin/time -v -o ${TIMEFILE:-$AD_DATA/logs/$(basename $OUT).time} "$AD_PYTHON" scripts/build_dataset.py \
  --corpus $AD_CORPUS --passes ${PASSES:-40} \
  --heldout-seeds $AD_CORPUS_SRC/splits/heldout_seeds.txt \
  --heldout-projects $AD_CORPUS_SRC/heldout_projects.txt --heldout-programs $AD_CORPUS_SRC/splits/stage-b-extra.heldout-groups \
  --split-seed 1 --exclude-origin toolchain-lib --max-chunks 4 \
  --rng-seed 3 --share-identity --project-cap 0.25 --target-windows 13200000 --seen-frac 0.02 \
  --jobs ${JOBS:-12} --memory-limit-gb ${MEMORY_GB:-20} --out $OUT --emit train,seen --stage B-cosine200k \
  --tier-weights pretraining=0.2,purposeful=0.8 --level-weights L0=0.1,L1=0.1,L2=0.1,L3=0.35,L4=0.35 \
  --seed-base 300000000 --seed-retries 32 \
  --disjoint-encodings-from $D/eval --disjoint-encodings-from $D/stage-b-fresh \
  --disjoint-encodings-from $D/stage-b-ext --disjoint-encodings-from $D/stage-b-ext40k \
  --disjoint-encodings-from $D/stage-b-ext100k --disjoint-encodings-from $D/stage-b-extra \
  --heldout-superset-of $D/eval "$@"
