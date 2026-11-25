#!/bin/bash
# Scrambles the combined corpus (original 13,834 images + corpus2 + corpus2b = 16,186) into
# data/scrambled-v3 on this machine: identity lane plus 64 template seeds (32-63, 80-111) at all
# levels, Stage B recipe with the purposeful per-seed subset raised from 265 to 475 images
# (the same ~9% of the larger purposeful pool).
cd /home/ptran/Projects/training/gen || exit 1
export AD_SCRAMBLER_BACKEND=native PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
D=/home/ptran/Projects/training/data
exec /usr/bin/time -v -o $D/scramble-v3.time ../.venv-train/bin/python scripts/scramble_corpus.py \
  --corpus ../corpus3/images --out $D/scrambled-v3 --levels 0,1,2,3,4 --randomize both \
  --skip-nolibc-twins --seeds 32:64,80:112 --images-per-seed pretraining=1340,purposeful=475 \
  --include-identity --jobs ${JOBS:-15}
