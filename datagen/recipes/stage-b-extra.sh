#!/bin/bash
# Builds data/stage-b-extra: ~2.1M extra Stage B windows fed live into the running Stage B run.
# Corpus: corpus3 + the new benchmark images (llvm-ms, llvm-ms-gnu89, machsuite), then called corpus4
#   (now build_corpus/images). New programs share no names or algorithm tags with held-out programs.
# Hold-outs: ext100k's 49 held-out groups as a fixed list (splits/stage-b-extra.heldout-groups),
#   so adding programs does not change the draw; plus corpus3/heldout_projects.txt; checked against eval.
# Seeds: base 1,700,000,000 x 32 per slot: 2.15M slots end below 1,768,800,000. Clear of every earlier
#   range (ext100k 1.2e9-1.58e9, 300k-stage-b plan 1.6e9+, seen 2.14e9); disjoint from eval + all 4 datasets.
# Levels 10/10/10/35/35, tiers pretraining 0.2 / purposeful 0.8, project cap 0.25 (as ext100k).
source "$(dirname "$0")/../../env.sh"
cd "$AD_REPO/datagen" || exit 1
export AD_FRESH_WINDOW_ONLY=1 AD_SCRAMBLER_BACKEND=native PYTHONDONTWRITEBYTECODE=1
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
D=$AD_DATA
OUT=${OUT:-$D/stage-b-extra}
exec /usr/bin/time -v -o ${TIMEFILE:-$AD_DATA/logs/$(basename $OUT).time} "$AD_PYTHON" scripts/build_dataset.py \
  --corpus $AD_CORPUS --passes ${PASSES:-12} \
  --heldout-seeds $AD_CORPUS_SRC/splits/heldout_seeds.txt \
  --heldout-projects $AD_CORPUS_SRC/heldout_projects.txt --heldout-programs $AD_CORPUS_SRC/splits/stage-b-extra.heldout-groups \
  --split-seed 1 --exclude-origin toolchain-lib --max-chunks 4 \
  --rng-seed 2 --share-identity --project-cap 0.25 --target-windows 2150000 --seen-frac 0.02 \
  --jobs ${JOBS:-12} --out $OUT --emit train,seen --stage B-extra \
  --tier-weights pretraining=0.2,purposeful=0.8 --level-weights L0=0.1,L1=0.1,L2=0.1,L3=0.35,L4=0.35 \
  --seed-base 1700000000 --seed-retries 32 \
  --disjoint-encodings-from $D/eval --disjoint-encodings-from $D/stage-b-fresh \
  --disjoint-encodings-from $D/stage-b-ext --disjoint-encodings-from $D/stage-b-ext40k \
  --disjoint-encodings-from $D/stage-b-ext100k \
  --heldout-superset-of $D/eval "$@"
