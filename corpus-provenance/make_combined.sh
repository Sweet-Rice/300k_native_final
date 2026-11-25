#!/bin/bash
# Rebuilds images/combined (the "corpus3" image set the dataset builder plans from) as hard links to
# the three parts' images. Fails on any stem present in two parts. Run from this folder.
set -euo pipefail
cd "$(dirname "$0")"
out=images/combined; rm -rf "$out"; mkdir -p "$out"
dups=$(ls images/base images/corpus2 images/corpus2b | grep -v ':$' | grep -v '^$' | sort | uniq -d | head -5)
[ -z "$dups" ] || { echo "duplicate image names across parts: $dups"; exit 1; }
for part in base corpus2 corpus2b; do cp -al images/$part/. "$out"/; done
echo "$(($(ls "$out" | wc -l) / 2)) images in $out"
