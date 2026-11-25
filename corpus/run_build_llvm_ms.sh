#!/bin/bash
# Rebuild of project llvm-ms only (Rodinia fix: add in-archive Rodinia/Common/glibc_compat_rand.c), then re-render SOURCES.md/images.sha256 for the full manifest.
cd /home/ptran/Projects/training/300k_native_final/corpus
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
PY=/home/ptran/Projects/training/.venv-train/bin/python
$PY ../datagen/scripts/build_corpus.py --manifest sources.toml --profiles-file profiles.toml \
  --out images --work _work --sources-md SOURCES.md --jobs 12 --projects llvm-ms
echo "EXIT $?"
$PY ../datagen/scripts/build_corpus.py --manifest sources.toml --profiles-file profiles.toml \
  --out images --work _work --sources-md SOURCES.md --render-only
echo "RENDER EXIT $?"
