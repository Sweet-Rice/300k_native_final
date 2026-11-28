#!/bin/bash
# One learning-rate probe: a short run of STEPS steps at Muon peak MUON_LR, AdamW peak scaled
# with it (Stage A x 0.025, the old 5e-4 / 0.02; Stage B x 0.06, the old 3e-4 / 0.005). Seed 1,
# evaluated at the last step. Output: $OUT/NAME (default OUT: <repo>/runs/lr-tune-stage-a|b).
#   Stage A: fresh weights on $AD_DATA/stage-a-fresh, monitor loss on 'seen'.
#   Stage B: from <repo>/runs/stage-a/encoder.pt on the four Stage B datasets, fixed shares
#            10/10/10/35/35, eval on $AD_DATA/eval heldout_encodings + heldout_both.
# Usage: probe.sh A|B NAME MUON_LR STEPS [extra trainer args, e.g. --lr-range-test 0.01 --log-every 10]
source "$(dirname "$0")/../../env.sh"
STAGE=${1:?stage A or B} NAME=${2:?name} MUON=${3:?Muon peak} STEPS=${4:?steps}; shift 4
case $STAGE in
  A) RATIO=0.025
     STAGE_ARGS=(--data "$AD_DATA/stage-a-fresh") ;;
  B) RATIO=0.06
     STAGE_ARGS=(--data "$AD_DATA/stage-b-fresh,$AD_DATA/stage-b-ext,$AD_DATA/stage-b-ext40k,$AD_DATA/stage-b-ext100k"
                 --cache-root "$AD_CACHE_ROOT" --eval-data "$AD_DATA/eval"
                 --eval-splits heldout_encodings heldout_both --encoder "$AD_REPO/runs/stage-a/encoder.pt"
                 --shares 10,10,10,35,35 --no-eval-at-start) ;;
  *) echo "stage must be A or B" >&2; exit 2 ;;
esac
OUT=${OUT:-$AD_REPO/runs/lr-tune-stage-${STAGE,,}}
ADAMW=$(python3 -c "print(f'{$MUON * $RATIO:.6g}')")
cd "$AD_REPO/training" || exit 1
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
exec "$AD_PYTHON" scripts/train_encoder.py --stage "$STAGE" "${STAGE_ARGS[@]}" \
  --steps "$STEPS" --lr "$ADAMW" --muon-lr "$MUON" --device cuda --batch 64 --attention sdpa --compile \
  --optimizer muon --muon-wd 0.01 --sampling shuffle --seed 1 --eval-every "$STEPS" --ckpt-every "$STEPS" \
  --keep 1 --out "$OUT/$NAME" "$@"
