#!/bin/bash
# Cosine data as stage-b-cosine200k: 13,200,000 windows, utilities 80 / benchmarks 20, levels 10/10/10/35/35,
# rng seed 3, seeds from 300,000,000 (32 retries), disjoint from every earlier set.
source "$(dirname "$0")/../lib.sh"
stage_b=()  # stage-b is segmented: one --disjoint-encodings-from per segment
for d in "$AD_DATA"/stage-b/*/; do stage_b+=(--disjoint-encodings-from "${d%/}"); done
build cosine --target-windows 13200000 --rng-seed 3 --seed-base 300000000 --seed-retries 32 --seen-frac 0.02 \
  --tier-weights pretraining=0.2,purposeful=0.8 --level-weights L0=0.1,L1=0.1,L2=0.1,L3=0.35,L4=0.35 \
  --disjoint-encodings-from "$AD_DATA/eval" --disjoint-encodings-from "$AD_DATA/stage-a" \
  "${stage_b[@]}" --heldout-superset-of "$AD_DATA/eval" && cache cosine
