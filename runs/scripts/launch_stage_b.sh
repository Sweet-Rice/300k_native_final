#!/bin/bash
# Waits for the Stage B tune to finish, then for runs/stage-b.hold to be removed (set while the refactor is
# reviewed/merged; ignored after 02:45), then runs Stage B at the recommended Muon peak. Retries after a
# crash (exit code other than 0 / 2 usage / 3 clean stop) up to 3 times, resuming from the last checkpoint.
F=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd); S=$F/runs/lr-tune-stage-b/summary.json; LOG=$F/runs/stage-b.out
while pgrep -f 'halving.py 2000 3000' >/dev/null || [ ! -f $S ]; do sleep 30; done
deadline=$(date -d '02:45' +%s); [ $deadline -lt $(date +%s) ] && deadline=$(( $(date +%s) + 1800 ))
while [ -f $F/runs/stage-b.hold ] && [ $(date +%s) -lt $deadline ]; do sleep 30; done
while pgrep -f '^/home/ptran/Projects/training/.venv-train/bin/python scripts/train_encoder' >/dev/null; do sleep 10; done
MUON=$(python3 -c "import json; print(json.load(open('$S'))['recommended_muon_lr'])")
echo "$(date -Is) tune recommends Muon $MUON; starting Stage B (code: $(git -C $F log --oneline -1))"
for attempt in 1 2 3 4; do
  $F/runs/scripts/run_stage_b.sh $MUON >> $LOG 2>&1; rc=$?
  echo "$(date -Is) attempt $attempt exit $rc"
  case $rc in 0|2|3) exit $rc;; esac
  sleep 60
done
