#!/bin/bash
# Builds data/stage-b-ext100k WITHOUT a template tree: plans directly from the combined corpus
# (corpus3/images, 16,186 images), one fresh encoding per scrambled window.
# 100,000 steps x 64 = 6.4M train draws; target 6,600,000 windows (a margin for seen-frac 0.02).
# Shares 10/10/10/35/35, tiers pretraining 0.2 / purposeful 0.8, project cap 0.25.
# Hold-outs: corpus3/heldout_projects.txt + 20% of pretraining program groups (split seed 1);
#   --heldout-superset-of data/eval fails the build unless every eval held-out group/project is held out.
# Encodings: disjoint from data/eval and data/stage-b-ext40k (seeds and language_ids).
# Seeds: base 1,200,000,000 (the 40K set used 1,000,000,000-1,153,984,640); slot s tries
#   base + 64 s .. base + 64 s + 63, so 6.6M slots end at 1,622,400,000 < 2^31-1 (int32 seed);
#   encoding_id = 1 + slot <= 6,600,001 (int32). The builder refuses a plan that would overflow.
# Plan (--plan-only): ~32 s, 2.6 GB RSS; 12 passes give L0-L4 10.03/10.03/10.03/34.96/34.96 %, shortfall 0.
# Paths ($AD_DATA, $AD_CORPUS, $AD_PYTHON): see env.sh.
# Usage: [JOBS=16] [PASSES=12] recipes/stage-b-ext100k.sh [extra builder args, e.g. --plan-only]
# Built 2026-11-24 from corpus3 (the corpus before llvm-ms, llvm-ms-gnu89 and machsuite were added); $AD_CORPUS
#   now holds those too, so running this again plans a different dataset.
source "$(dirname "$0")/../../env.sh"
cd "$AD_REPO/datagen" || exit 1
export AD_FRESH_WINDOW_ONLY=1 AD_SCRAMBLER_BACKEND=native PYTHONDONTWRITEBYTECODE=1
D=$AD_DATA
OUT=${OUT:-$D/stage-b-ext100k}
exec /usr/bin/time -v -o ${TIMEFILE:-$AD_DATA/logs/$(basename $OUT).time} "$AD_PYTHON" scripts/build_dataset.py \
  --corpus $AD_CORPUS --passes ${PASSES:-12} \
  --heldout-seeds $AD_CORPUS_SRC/splits/heldout_seeds.txt \
  --heldout-projects $AD_CORPUS_SRC/heldout_projects.txt --heldout-programs 0.2 \
  --heldout-programs-tiers pretraining --split-seed 1 --exclude-origin toolchain-lib --max-chunks 4 \
  --rng-seed 1 --share-identity --project-cap 0.25 --target-windows 6600000 --seen-frac 0.02 \
  --jobs ${JOBS:-16} --out $OUT --emit train,seen --stage B-ext100k \
  --tier-weights pretraining=0.2,purposeful=0.8 --level-weights L0=0.10,L1=0.10,L2=0.10,L3=0.35,L4=0.35 \
  --seed-base 1200000000 \
  --disjoint-encodings-from $D/eval --disjoint-encodings-from $D/stage-b-ext40k \
  --heldout-superset-of $D/eval "$@"
