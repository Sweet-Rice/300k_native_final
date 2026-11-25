#!/bin/bash
# Full pretraining-tier build for the 300k corpus (92 programs x 42 variants).
# Uses the one corpus builder, datagen/scripts/build_corpus.py; the profiles' `.tools/...` paths
# resolve through datagen/.tools -> ../toolchains.
source "$(dirname "$0")/../env.sh"
cd "$AD_REPO/corpus" || exit 1
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
"$AD_PYTHON" ../datagen/scripts/build_corpus.py \
  --manifest sources.toml --profiles-file profiles.toml \
  --out images --work _work --sources-md SOURCES.md --jobs 12
echo "EXIT $?"
