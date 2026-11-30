#!/bin/bash
# Stage A data as stage-a-fresh: 1,348,000 windows (20K steps x 64 + seen), benchmarks 80 / utilities 20,
# levels 10/20/20/25/25, seen 5%, seeds from 200,000,000 (64 retries).
source "$(dirname "$0")/../lib.sh"
build stage-a --target-windows 1348000 --rng-seed 1 --seed-base 200000000 --seed-retries 64 --seen-frac 0.05 \
  --tier-weights pretraining=0.8,purposeful=0.2 --level-weights L0=0.1,L1=0.2,L2=0.2,L3=0.25,L4=0.25 \
  --disjoint-encodings-from "$AD_DATA/eval" --heldout-superset-of "$AD_DATA/eval"
