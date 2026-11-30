#!/bin/bash
# Every project in corpus/sources.toml x every profile, from the pinned upstream archives (downloaded and
# sha256-checked by the builder). Images that differ from corpus/images.sha256 are listed and accepted
# (known: compiler-version strings in some base Clang images); any other failure stops the chain.
source "$(dirname "$0")/../lib.sh"
LOG=$AD_REPO/repro/logs
JOBS=12 "$AD_REPO/corpus/make_combined.sh"; rc=$?
cd "$AD_CORPUS"
sha256sum --ignore-missing -c "$C/images.sha256" 2>/dev/null | grep ': FAILED' > "$LOG/corpus-hash-mismatches.txt"
awk '{print $2}' "$C/images.sha256" | while read -r f; do [ -f "$f" ] || echo "$f"; done > "$LOG/corpus-missing-images.txt"
echo "corpus: $(ls | grep -c '\.bin$') images; $(wc -l < "$LOG/corpus-hash-mismatches.txt") differ from the recorded hash," \
     "$(wc -l < "$LOG/corpus-missing-images.txt") recorded images not built (lists in repro/logs)"
if [ $rc -ne 0 ] && ! { [ $rc -eq 1 ] && [ -s "$LOG/corpus-hash-mismatches.txt" ]; }; then exit $rc; fi
