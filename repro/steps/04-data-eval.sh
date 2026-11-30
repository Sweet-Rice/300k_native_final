#!/bin/bash
# The eval set: held-out programs in unseen encodings (heldout_both, identity in heldout_programs) and every
# other program in unseen encodings (heldout_encodings). ~400K windows like the original eval's scored splits.
source "$(dirname "$0")/../lib.sh"
build eval --emit eval --target-windows 400000 --rng-seed 1 --seed-base 800000000 --seed-retries 32 \
  --tier-weights pretraining=0.2,purposeful=0.8 --level-weights L0=0.1,L1=0.225,L2=0.225,L3=0.225,L4=0.225
