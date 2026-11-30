#!/bin/bash
# Stage B part 1 as runs/stage-b: from the Stage A encoder, full peak (Muon 0.02 / AdamW 0.0012), warmup 500,
# flat for 60,972 steps (where the original was stopped), with the level curriculum.
source "$(dirname "$0")/../lib.sh"
train --stage B --data "$AD_DATA/stage-b" --cache-root "$AD_CACHE_ROOT" --encoder "$RUNS/stage-a/encoder.pt" \
  --eval-data "$AD_DATA/eval" --eval-splits heldout_encodings heldout_both \
  --shares '0:50,50,0,0,0;2000:10,40,50,0,0;8000:10,20,30,40,0;14000:10,20,20,25,25;20000:10,10,10,35,35' \
  --steps 60972 --warmup 500 --schedule constant --lr 0.0012 --muon-lr 0.02 --seed 0 \
  --eval-every 5000 --keep 60 --no-eval-at-start --resume auto --out "$RUNS/stage-b"
