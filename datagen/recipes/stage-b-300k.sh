#!/bin/bash
# Builds data/300k-stage-b: template-free (--corpus corpus3/images), one fresh encoding per
# scrambled window, over the stage-B program groups only (stage A's groups are excluded).
# 200,000 steps x 64 = 12.8M train draws; target 13,200,000 windows (margin for seen-frac 0.02).
# Tiers pretraining 0.2 / purposeful 0.8; levels L0..L4 10.4/11.9/12.0/33.5/32.2; project cap 0.25.
# Hold-outs: identical to stage-b-ext100k (corpus3/heldout_projects.txt + 20% of pretraining
#   program groups, split seed 1); --heldout-superset-of data/eval checks eval's hold-outs.
# Program split: splits/300k-stage-{a,b}.groups from scripts/split_programs.py (see
#   recipes/split-300k.sh); disjoint at the linked-component level. This stage excludes A's list.
# Seeds: base 1,600,000,000, 32 seeds per slot (--seed-retries 32): 13.2M slots end below
#   2,022,400,000 < 2^31-1. Free of eval (64-79), stage-b-fresh (1M-75.3M), stage-a-fresh (200M-281.4M),
#   stage-b-ext (900M-923.7M), ext40k (1.0e9-1.154e9), ext100k (1.2e9-1.58e9) and 300k-stage-a
#   (300M-511.2M). Only level-1 parcel-endian rejections occur (~50%/seed): P(slot fails) = 2^-32.
# Paths ($AD_DATA, $AD_CORPUS, $AD_PYTHON): see env.sh.
# Usage: [JOBS=16] [PASSES=N] recipes/stage-b-300k.sh [extra builder args, e.g. --plan-only]
source "$(dirname "$0")/../../env.sh"
cd "$AD_REPO/datagen" || exit 1
export AD_FRESH_WINDOW_ONLY=1 AD_SCRAMBLER_BACKEND=native PYTHONDONTWRITEBYTECODE=1
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
D=$AD_DATA; C3=$AD_CORPUS
OUT=${OUT:-$D/300k-stage-b}
exec /usr/bin/time -v -o ${TIMEFILE:-$OUT.time} "$AD_PYTHON" scripts/build_dataset.py \
  --corpus $C3/images --passes ${PASSES:-40} \
  --heldout-seeds corpus/splits/heldout_seeds.txt \
  --heldout-projects $C3/heldout_projects.txt --heldout-programs 0.2 \
  --heldout-programs-tiers pretraining --split-seed 1 --exclude-origin toolchain-lib --max-chunks 4 \
  --exclude-groups splits/300k-stage-a.groups \
  --rng-seed 1 --share-identity --project-cap 0.25 --target-windows 13200000 --seen-frac 0.02 \
  --jobs ${JOBS:-16} --out $OUT --emit train,seen --stage 300k-B \
  --tier-weights pretraining=0.2,purposeful=0.8 --level-weights L0=0.104,L1=0.119,L2=0.120,L3=0.335,L4=0.322 \
  --seed-base 1600000000 --seed-retries 32 \
  --disjoint-encodings-from $D/eval \
  --heldout-superset-of $D/eval "$@"
