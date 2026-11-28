#!/bin/bash
# Stage B continuation at Muon 0.01 (AdamW 0.0006): weights from stage-b step 60,972 (Muon 0.02 flat),
# fresh optimizer, 139,028 steps (to 200K total), shares 10/10/10/35/35, flat then cosine over the last 20,000.
source "$(dirname "$(readlink -f "$0")")/../../env.sh"
cd "$AD_REPO/training" || exit 1
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
D=$AD_DATA
exec "$AD_PYTHON" scripts/train_encoder.py --stage B \
  --data $D/stage-b-fresh,$D/stage-b-ext,$D/stage-b-ext40k,$D/stage-b-ext100k,$D/stage-b-extra \
  --cache-root "$AD_CACHE_ROOT" --data-feed "$AD_REPO/runs/stage-b2.feed" \
  --init-model "$AD_REPO/runs/stage-b2/init-60972.pt" \
  --eval-data $D/eval --eval-splits heldout_encodings heldout_both --shares 10,10,10,35,35 \
  --steps 139028 --warmup 100 --schedule wsd --decay-steps 20000 --lr 0.0006 --muon-lr 0.01 \
  --device cuda --batch 64 --attention sdpa --compile --optimizer muon --muon-wd 0.01 --sampling shuffle \
  --seed 1 --eval-every 5000 --ckpt-every 1000 --keep 60 --no-eval-at-start --resume auto --out "$AD_REPO/runs/stage-b2"
