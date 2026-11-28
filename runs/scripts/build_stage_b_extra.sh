#!/bin/bash
# Build data/stage-b-extra, pre-build its label cache under $AD_CACHE_ROOT, then add it to the Stage B feed.
source "$(dirname "$(readlink -f "$0")")/../../env.sh"
OUT=$AD_DATA/stage-b-extra; LOG=$AD_REPO/runs/build_stage_b_extra.log
echo "$(date -Is) build start" >> $LOG
"$AD_REPO/datagen/recipes/stage-b-extra.sh" > $AD_DATA/ds-stage-b-extra.out 2> $AD_DATA/ds-stage-b-extra.err; rc=$?
echo "$(date -Is) build exit $rc" >> $LOG; [ $rc -eq 0 ] || exit $rc
cd "$AD_REPO/training"
"$AD_PYTHON" -c "
from pathlib import Path; from vit.data.compact import open_compact_split
s=open_compact_split('$OUT','train',Path('$AD_CACHE_ROOT')/'stage-b-extra',workers=8,progress=print); print('cache ok')
" >> $LOG 2>&1; rc=$?
echo "$(date -Is) cache exit $rc" >> $LOG; [ $rc -eq 0 ] || exit $rc
echo "$OUT" >> "$AD_REPO/runs/stage-b.feed"
echo "$(date -Is) added to feed" >> $LOG
