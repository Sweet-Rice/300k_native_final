#!/bin/bash
# Runs run_stage_b2.sh, retrying after a crash (exit other than 0 / 2 usage / 3 clean stop) up to 3 times.
F=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd); LOG=$F/runs/stage-b2.out
echo "$(date -Is) starting Stage B continuation at Muon 0.01 (code: $(git -C $F log --oneline -1))" >> $F/runs/launch_stage_b2.log
for attempt in 1 2 3 4; do
  $F/runs/scripts/run_stage_b2.sh >> $LOG 2>&1; rc=$?
  echo "$(date -Is) attempt $attempt exit $rc" >> $F/runs/launch_stage_b2.log
  case $rc in 0|2|3) exit $rc;; esac
  sleep 60
done
