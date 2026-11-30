#!/bin/bash
# The final run as runs/cosine200k: from part 2's weights, 10% of the Stage B peak (Muon 0.002 / AdamW 0.00012),
# warmup 500, cosine to 10% of that over 200,000 steps, fixed shares 10/10/10/35/35, on the cosine data.
source "$(dirname "$0")/../lib.sh"
train --stage B --data "$AD_DATA/cosine" --cache-root "$AD_CACHE_ROOT" --init-model "$RUNS/stage-b2/model.pt" \
  --eval-data "$AD_DATA/eval" --eval-splits heldout_encodings heldout_both --shares 10,10,10,35,35 \
  --steps 200000 --warmup 500 --schedule cosine --lr 0.00012 --muon-lr 0.002 --seed 0 \
  --eval-every 5000 --keep 60 --no-eval-at-start --resume auto --out "$RUNS/cosine200k"
