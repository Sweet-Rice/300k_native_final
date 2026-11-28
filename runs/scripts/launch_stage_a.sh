#!/bin/bash
# Waits for the Stage A learning-rate tune (tools/lr-tune/halving.py A ...) to finish and for any
# running trainer to exit, then starts Stage A at the recommended Muon peak (run_stage_a.sh).
source "$(dirname "$(readlink -f "$0")")/../../env.sh"
S=$AD_REPO/lr-tune-stage-a/summary.json
while pgrep -f "lr-tune/halving.py A" >/dev/null && [ ! -f "$S" ]; do sleep 30; done
while pgrep -f "scripts/train_encoder.py" >/dev/null; do sleep 10; done
[ -f "$S" ] || { echo "$(date -Is) no summary.json; not starting"; exit 1; }
MUON=$(python3 -c "import json; print(json.load(open('$S'))['recommended_muon_lr'])")
echo "$(date -Is) tune recommends Muon $MUON; starting Stage A"
exec "$AD_REPO/runs/scripts/run_stage_a.sh" "$MUON" >> "$AD_REPO/runs/stage-a.out" 2>&1
