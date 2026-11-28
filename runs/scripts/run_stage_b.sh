#!/bin/bash
# Stage B: 200K steps, WSD (flat, last 20K cosine to 10% of peak), curriculum, 4 datasets + live feed.
# Usage: run_stage_b.sh MUON_PEAK   (AdamW peak = 0.06 x Muon peak)
source "$(dirname "$(readlink -f "$0")")/../../env.sh"
cd "$AD_REPO/training" || exit 1
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
MUON=${1:?Muon peak}; ADAMW=$("$AD_PYTHON" -c "print(f'{$MUON * 0.06:.6g}')")
exec "$AD_PYTHON" scripts/train_encoder.py --stage B \
  --data $AD_DATA/stage-b-fresh,$AD_DATA/stage-b-ext,$AD_DATA/stage-b-ext40k,$AD_DATA/stage-b-ext100k \
  --cache-root "$AD_CACHE_ROOT" --data-feed "$AD_REPO/runs/stage-b.feed" \
  --eval-data $AD_DATA/eval --eval-splits heldout_encodings heldout_both --encoder "$AD_REPO/runs/stage-a/encoder.pt" \
  --curriculum "0:50,50,0,0,0;2000:10,40,50,0,0;8000:10,20,30,40,0;14000:10,20,20,25,25;20000:10,10,10,35,35" \
  --steps 200000 --warmup 500 --schedule wsd --decay-steps 20000 --lr $ADAMW --muon-lr $MUON \
  --device cuda --batch 64 --attention sdpa --compile --optimizer muon --muon-wd 0.01 --sampling shuffle \
  --seed 0 --eval-every 5000 --ckpt-every 1000 --keep 60 --no-eval-at-start --resume auto --out "$AD_REPO/runs/stage-b"
