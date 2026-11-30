#!/bin/bash
# Runs repro/steps/NN-*.sh in order, each once: a step that exits 0 gets repro/state/NN-name.done and is
# skipped on a later run; the first step that fails stops the chain (no retries). Logs: repro/logs/.
# Start it outside the Claude app with a memory cap:
#   systemd-run --user --unit=repro300k -p MemoryMax=26G repro/run_all.sh
R=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$R/state" "$R/logs"
echo "$(date -Is) chain start at $(git -C "$R/.." log --oneline -1)" >> "$R/logs/chain.log"
for step in "$R"/steps/[0-9][0-9]-*.sh; do
  name=$(basename "$step" .sh)
  [ -f "$R/state/$name.done" ] && { echo "$(date -Is) $name already done" >> "$R/logs/chain.log"; continue; }
  echo "$(date -Is) $name start" >> "$R/logs/chain.log"
  "$step" > "$R/logs/$name.log" 2>&1; rc=$?
  echo "$(date -Is) $name exit $rc" >> "$R/logs/chain.log"
  [ $rc -eq 0 ] || { echo "$(date -Is) chain stopped at $name" >> "$R/logs/chain.log"; exit $rc; }
  touch "$R/state/$name.done"
done
echo "$(date -Is) chain done" >> "$R/logs/chain.log"
