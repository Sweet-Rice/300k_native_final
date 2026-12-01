#!/bin/bash
# Runs training steps 08-10 while step 07 still builds the cosine data (they don't need it), stopping at the
# first failure. The main chain reaches these steps later, waits on their locks, and finds them done.
#   systemd-run --user --unit=repro300k-train -p MemoryMax=8G repro/train_ahead.sh
R=$(cd "$(dirname "$0")" && pwd); mkdir -p "$R/logs/train-ahead"
for s in "$R"/steps/0[89]-*.sh "$R"/steps/10-*.sh; do
  name=$(basename "$s" .sh)
  echo "$(date -Is) train-ahead $name start" >> "$R/logs/chain.log"
  "$s" > "$R/logs/train-ahead/$name.log" 2>&1; rc=$?
  echo "$(date -Is) train-ahead $name exit $rc" >> "$R/logs/chain.log"
  [ $rc -eq 0 ] || exit $rc
done
