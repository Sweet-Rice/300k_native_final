# Shared by the repro steps; source it. Paths come from env.sh (data in $AD_DATA, runs in $RUNS).
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
RUNS=$AD_REPO/runs
C=$AD_CORPUS_SRC
export PYTHONDONTWRITEBYTECODE=1
# Hold-outs shared by every dataset: the 49 fixed program groups and the 9 eval projects.
HOLDOUTS="--heldout-seeds $C/splits/heldout_seeds.txt --heldout-projects $C/heldout_projects.txt
  --heldout-programs $C/splits/stage-b-extra.heldout-groups --split-seed 1"

build() {  # build NAME [builder args]: one dataset into $AD_DATA/NAME (CPU only, memory-checked, segmented if needed)
  local name=$1; shift
  ( cd "$AD_REPO/datagen" && AD_FRESH_WINDOW_ONLY=1 AD_SCRAMBLER_BACKEND=native HIP_VISIBLE_DEVICES= \
    CUDA_VISIBLE_DEVICES= "$AD_PYTHON" scripts/build_dataset.py --corpus "$AD_CORPUS" --passes 40 $HOLDOUTS \
    --exclude-origin toolchain-lib --max-chunks 4 --share-identity --project-cap 0.25 --jobs 8 \
    --memory-limit-gb 20 --stage "$name" --out "$AD_DATA/$name" "$@" )
}

cache() {  # cache NAME: the Stage B label cache of every dataset (or segment) under $AD_DATA/NAME
  ( cd "$AD_REPO/training" && HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= "$AD_PYTHON" -c "
from pathlib import Path
from vit.data.compact import open_compact_split
from vit.data.loading import expand_segments
for d in expand_segments([Path('$AD_DATA/$1')]):
    open_compact_split(d, 'train', Path('$AD_CACHE_ROOT') / d.name, workers=8, progress=None)
    print('cache ok', d.name)" )
}

train() {  # train [trainer args]: one training run on the GPU
  ( cd "$AD_REPO/training" && TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 TORCHINDUCTOR_CACHE_DIR="$RUNS/.compile-cache" \
    TRITON_CACHE_DIR="$RUNS/.compile-cache/triton" "$AD_PYTHON" scripts/train_encoder.py \
    --device cuda --batch 64 --attention sdpa --compile --optimizer muon --muon-wd 0.01 --sampling shuffle \
    --ckpt-every 1000 "$@" )
}

# A step runs once even with two runners going (say, training while the last data step builds): it takes the
# step's lock, exits 0 if another runner already finished it, exits 1 if one failed it, and marks the outcome.
if [[ $0 == */steps/[0-9][0-9]-*.sh ]]; then
  STEP=$(basename "$0" .sh); STATE=$AD_REPO/repro/state; mkdir -p "$STATE"
  exec 9>"$STATE/$STEP.lock"; flock 9
  [ -f "$STATE/$STEP.failed" ] && { echo "$STEP failed in another runner"; exit 1; }
  [ -f "$STATE/$STEP.done" ] && { echo "$STEP already done by another runner"; exit 0; }
  trap 'exit 143' TERM INT HUP  # a stopped step is not done
  trap 'rc=$?; [ $rc -eq 0 ] && touch "$STATE/$STEP.done" || touch "$STATE/$STEP.failed"' EXIT
fi
