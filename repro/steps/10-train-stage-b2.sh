#!/bin/bash
# Stage B part 2 as runs/stage-b2 (the peak shift): from part 1's weights, half peak (Muon 0.01 / AdamW 0.0006),
# warmup 100, 139,028 steps flat then cosine to 10% over the last 20,000, fixed shares 10/10/10/35/35, seed 1.
source "$(dirname "$0")/../lib.sh"
train --stage B --data "$AD_DATA/stage-b" --cache-root "$AD_CACHE_ROOT" --init-model "$RUNS/stage-b/model.pt" \
  --eval-data "$AD_DATA/eval" --eval-splits heldout_encodings heldout_both --shares 10,10,10,35,35 \
  --steps 139028 --warmup 100 --schedule wsd --decay-steps 20000 --lr 0.0006 --muon-lr 0.01 --seed 1 \
  --eval-every 5000 --keep 60 --no-eval-at-start --resume auto --out "$RUNS/stage-b2"
