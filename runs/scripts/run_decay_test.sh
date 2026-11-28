#!/bin/bash
# Decay test: step-60000 Stage B weights, 5,000 steps cosine from Muon 0.02 to 10%, fixed shares 10/10/10/35/35.
source "$(dirname "$(readlink -f "$0")")/../../env.sh"
cd "$AD_REPO/training" || exit 1
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
D=$AD_DATA
exec "$AD_PYTHON" scripts/train_encoder.py --stage B \
  --data $D/stage-b-fresh,$D/stage-b-ext,$D/stage-b-ext40k,$D/stage-b-ext100k,$D/stage-b-extra \
  --cache-root "$AD_CACHE_ROOT" --init-model "$AD_REPO/runs/decay-test-60k/init-60000.pt" \
  --eval-data $D/eval --eval-splits heldout_encodings heldout_both --shares 10,10,10,35,35 \
  --steps 5000 --warmup 1 --schedule cosine --lr 0.0012 --muon-lr 0.02 \
  --device cuda --batch 64 --attention sdpa --compile --optimizer muon --muon-wd 0.01 --sampling shuffle \
  --seed 7 --eval-every 5000 --ckpt-every 5000 --keep 1 --no-eval-at-start --out "$AD_REPO/runs/decay-test-60k/run"
