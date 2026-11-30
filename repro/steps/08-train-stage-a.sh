#!/bin/bash
# Stage A as runs/stage-a: fresh weights, 20K steps, Muon 0.02 / AdamW 0.0005, warmup 1,000, flat, cosine to
# 10% over the last 2,000 (wsd).
source "$(dirname "$0")/../lib.sh"
train --stage A --data "$AD_DATA/stage-a" --steps 20000 --warmup 1000 --schedule wsd --decay-steps 2000 \
  --lr 0.0005 --muon-lr 0.02 --seed 0 --eval-every 2000 --keep 30 --resume auto --out "$RUNS/stage-a"
