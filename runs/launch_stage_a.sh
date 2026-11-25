#!/bin/bash
# Waits for the Stage A learning-rate tune to finish, then starts Stage A at the recommended Muon peak.
F=/home/ptran/Projects/training/300k_native_final; S=$F/lr-tune-stage-a/summary.json
while pgrep -f "lr-tune-stage-a/halving.py|halving.py 2000 6000" >/dev/null && [ ! -f $S ]; do sleep 30; done
while pgrep -f '^/home/ptran/Projects/training/.venv-train/bin/python scripts/train_encoder' >/dev/null; do sleep 10; done
[ -f $S ] || { echo "$(date -Is) no summary.json; not starting"; exit 1; }
MUON=$(python3 -c "import json; print(json.load(open('$S'))['recommended_muon_lr'])")
echo "$(date -Is) tune recommends Muon $MUON; starting Stage A"
exec $F/runs/run_stage_a.sh $MUON >> $F/runs/stage-a.out 2>&1
