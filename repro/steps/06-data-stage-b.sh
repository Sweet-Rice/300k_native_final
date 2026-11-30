#!/bin/bash
# Stage B data: one dataset in place of the original five (fresh, ext, ext40k, ext100k, extra; 12.84M
# train windows together). Same total, utilities 80 / benchmarks 20, and the five's combined level mix
# (10.3/11.9/12.0/33.5/32.3 %). Seeds from 1,000,000,000 (32 retries). All of it is there from step 0.
source "$(dirname "$0")/../lib.sh"
build stage-b --target-windows 13100000 --rng-seed 2 --seed-base 1000000000 --seed-retries 32 --seen-frac 0.02 \
  --tier-weights pretraining=0.2,purposeful=0.8 --level-weights L0=0.103,L1=0.119,L2=0.120,L3=0.335,L4=0.323 \
  --disjoint-encodings-from "$AD_DATA/eval" --disjoint-encodings-from "$AD_DATA/stage-a" \
  --heldout-superset-of "$AD_DATA/eval" && cache stage-b
