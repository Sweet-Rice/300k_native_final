#!/bin/bash
# Full pretraining-tier build for the 300k corpus (92 programs x 42 variants).
# Uses the one corpus builder, datagen/scripts/build_corpus.py; the profiles' `.tools/...` paths
# resolve through datagen/.tools -> ../toolchains.
cd "$(dirname "$0")" || exit 1
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
/home/ptran/Projects/training/.venv-train/bin/python ../datagen/scripts/build_corpus.py \
  --manifest sources.toml --profiles-file profiles.toml \
  --out images --work _work --sources-md SOURCES.md --jobs 12
echo "EXIT $?"
