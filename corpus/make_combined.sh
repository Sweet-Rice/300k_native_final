#!/bin/bash
# Builds every project in corpus/sources.toml x profile in corpus/profiles.toml into $OUT (<stem>.bin +
# <stem>.ranges.json), then checks the images against corpus/images.sha256 (never rewritten).
# Archives/sources: corpus/_sources; build trees and records: $WORK; SOURCES.md + images.sha256: dirname $OUT.
# Pinned archives are downloaded (sha256-checked) if missing; a full build takes several hours.
# Usage: [JOBS=12] [OUT=dir] [WORK=dir] corpus/make_combined.sh [build_corpus.py args, e.g. --projects coremark]
set -uo pipefail
source "$(dirname "$0")/../env.sh"
export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
C=$AD_CORPUS_SRC
OUT=${OUT:-$AD_CORPUS}; WORK=${WORK:-$AD_REPO/build_corpus/_work}; RENDER=$(dirname "$OUT")
mkdir -p "$OUT" "$WORK"
"$AD_PYTHON" "$AD_REPO/datagen/scripts/build_corpus.py" \
  --manifest "$C/sources.toml" --profiles-file "$C/profiles.toml" --sources "$C/_sources" \
  --work "$WORK" --out "$OUT" --sources-md "$RENDER/SOURCES.md" --jobs "${JOBS:-12}" "$@"
rc=$?
# exit 4: some images failed (some always do: cbench, some machsuite options; corpus/README.md). They have
# no recorded hash, so the check below still decides.
[ $rc -eq 0 ] || [ $rc -eq 4 ] || { echo "make_combined: build_corpus.py exit $rc"; exit $rc; }
[ $rc -eq 4 ] && echo "make_combined: some images failed to build (see [failed] lines above)"
n=$(ls "$OUT" | grep -c '\.bin$')
echo "make_combined: $n images in $OUT; checking them against $C/images.sha256"
bad=$(cd "$OUT" && sha256sum --ignore-missing -c "$C/images.sha256" 2>/dev/null | grep -c ': FAILED' || true)
if [ "$bad" -gt 0 ]; then
  echo "make_combined: $bad images differ from their recorded hash. Known cause: base-part Clang images of"
  echo "  programs that embed the compiler version string (e.g. coremark) were built with Ubuntu's clang-19;"
  echo "  the bundled Clang 19.1.1 names itself differently. Compare the rest before using this corpus."
  (cd "$OUT" && sha256sum --ignore-missing -c "$C/images.sha256" 2>/dev/null | grep ': FAILED' | head -20)
  exit 1
fi
echo "make_combined: every built image matches its recorded hash"
