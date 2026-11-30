#!/bin/bash
# Builds build_datagen/stage-b-cosine200k (kept under 20 GB by the builder: segments planned up front,
# memory checked while it runs), pre-builds the label cache of each dataset it wrote, then runs
# run_cosine200k.sh (retrying after a crash: exit other than 0 / 2 usage / 3 clean stop, up to 4 tries).
# Start it outside the Claude app with a hard cap, so an out-of-memory kill cannot take the app with it:
#   systemd-run --user --unit=cosine200k -p MemoryMax=26G runs/scripts/launch_cosine200k.sh
source "$(dirname "$(readlink -f "$0")")/../../env.sh"
F=$AD_REPO; L=$F/runs/launch_cosine200k.log; D=$AD_DATA; OUT=$D/stage-b-cosine200k
echo "$(date -Is) build start (code: $(git -C $F log --oneline -1))" >> $L
"$F/datagen/recipes/stage-b-cosine200k.sh" > $D/logs/ds-stage-b-cosine200k.out 2> $D/logs/ds-stage-b-cosine200k.err; rc=$?
echo "$(date -Is) build exit $rc" >> $L; [ $rc -eq 0 ] || exit $rc
cd "$F/training"
"$AD_PYTHON" -c "
from pathlib import Path
from vit.data.compact import open_compact_split
from vit.trainer.config import expand_segments
for d in expand_segments([Path('$OUT')]):
    open_compact_split(d, 'train', Path('$AD_CACHE_ROOT') / d.name, workers=8, progress=print)
    print('cache ok', d.name)
" >> $L 2>&1; rc=$?
echo "$(date -Is) cache exit $rc" >> $L; [ $rc -eq 0 ] || exit $rc
for attempt in 1 2 3 4; do
  $F/runs/scripts/run_cosine200k.sh >> $F/runs/cosine200k.out 2>&1; rc=$?
  echo "$(date -Is) train attempt $attempt exit $rc" >> $L
  case $rc in 0|2|3) exit $rc;; esac
  sleep 60
done
