#!/bin/bash
# Final cosine run ON TOP of the main Stage B run: starts from runs/stage-b2/model.pt (all weights, step
# 139,028; optimizer and schedule fresh). 200K steps, cosine decay the whole way (500 warmup, to 10% of peak
# at the last step), fixed shares 10/10/10/35/35, fresh data build_datagen/stage-b-cosine200k (segments).
# Usage: run_cosine200k.sh [MUON_PEAK]   (default 0.002 = 10% of the Stage B peak 0.02; AdamW peak = 0.06 x Muon peak)
source "$(dirname "$(readlink -f "$0")")/../../env.sh"
cd "$AD_REPO/training" || exit 1
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
MUON=${1:-0.002}; ADAMW=$("$AD_PYTHON" -c "print(f'{$MUON * 0.06:.6g}')")
exec "$AD_PYTHON" scripts/train_encoder.py --stage B \
  --data $AD_DATA/stage-b-cosine200k --cache-root "$AD_CACHE_ROOT" \
  --eval-data $AD_DATA/eval --eval-splits heldout_encodings heldout_both --init-model "$AD_REPO/runs/stage-b2/model.pt" \
  --shares 10,10,10,35,35 \
  --steps 200000 --warmup 500 --schedule cosine --lr $ADAMW --muon-lr $MUON \
  --device cuda --batch 64 --attention sdpa --compile --optimizer muon --muon-wd 0.01 --sampling shuffle \
  --seed 0 --eval-every 5000 --ckpt-every 1000 --keep 60 --no-eval-at-start --resume auto --out "$AD_REPO/runs/cosine200k"
