#!/bin/bash
# Rebuild of project llvm-ms only (Rodinia fix: add in-archive Rodinia/Common/glibc_compat_rand.c), then re-render SOURCES.md/images.sha256 for the full manifest.
source "$(dirname "$0")/../env.sh"
cd "$AD_REPO/corpus" || exit 1
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
"$AD_PYTHON" ../datagen/scripts/build_corpus.py --manifest sources.toml --profiles-file profiles.toml \
  --out images --work _work --sources-md SOURCES.md --jobs 12 --projects llvm-ms
echo "EXIT $?"
"$AD_PYTHON" ../datagen/scripts/build_corpus.py --manifest sources.toml --profiles-file profiles.toml \
  --out images --work _work --sources-md SOURCES.md --render-only
echo "RENDER EXIT $?"
