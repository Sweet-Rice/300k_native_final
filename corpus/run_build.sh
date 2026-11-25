#!/bin/bash
# Full pretraining-tier build for the 300k corpus (92 programs x 42 variants).
cd /home/ptran/Projects/training/300k_native_final/corpus
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
/home/ptran/Projects/training/.venv-train/bin/python tool/scripts/build_corpus.py \
  --manifest sources.toml --profiles-file profiles.toml \
  --out images --work _work --sources-md SOURCES.md --jobs 12
echo "EXIT $?"
