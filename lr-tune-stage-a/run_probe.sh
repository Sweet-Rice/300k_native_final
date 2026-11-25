#!/bin/bash
# Stage A learning-rate probe from fresh (random-init) weights on data/stage-a-fresh (same level mix
# 10/20/20/25/25 and 80/20 benchmark/utility split as the planned 300k Stage A set).
# Usage: run_probe.sh NAME MUON_LR STEPS [extra trainer args]. AdamW peak = MUON_LR x 0.025 (the old
# Stage A ratio, 5e-4 / 0.02). Seed 1; monitor loss on the 'seen' split at the last step.
T=/home/ptran/Projects/training; cd $T/vit-encoder || exit 1
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 PYTHONPATH=src
NAME=$1 MUON=$2 STEPS=$3; shift 3
ADAMW=$(python3 -c "print(f'{$MUON * 0.025:.6g}')")
exec $T/.venv-train/bin/python scripts/train_encoder.py --stage A --data $T/data/stage-a-fresh \
  --steps $STEPS --lr $ADAMW --muon-lr $MUON --device cuda --batch 64 --attention sdpa --compile \
  --optimizer muon --muon-wd 0.01 --sampling shuffle --seed 1 --eval-every $STEPS --ckpt-every $STEPS \
  --keep 1 --out $T/300k_native_final/lr-tune-stage-a/$NAME "$@"
