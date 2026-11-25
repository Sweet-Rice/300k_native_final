#!/bin/bash
# Stage A (masked-patch pretraining) for 300k_native_final: fresh weights, data/stage-a-fresh
# (1,280,865 windows = 20K steps x 64, levels 10/20/20/25/25, 80/20 benchmark/utility).
# Warmup-stable-decay: 1,000 warmup steps, flat at the tuned peak, cosine to 10% over the last 2,000.
# Usage: run_stage_a.sh MUON_LR (AdamW peak = MUON_LR x 0.025, the ratio used in the tune). Re-run to resume.
T=/home/ptran/Projects/training; F=$T/300k_native_final
cd $F/training || exit 1
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 PYTHONPATH=src
MUON=${1:?Muon peak}; ADAMW=$(python3 -c "print(f'{$MUON * 0.025:.6g}')")
exec $T/.venv-train/bin/python scripts/train_encoder.py --stage A --data $T/data/stage-a-fresh \
  --steps 20000 --warmup 1000 --schedule wsd --decay-steps 2000 --lr $ADAMW --muon-lr $MUON \
  --device cuda --batch 64 --attention sdpa --compile --optimizer muon --muon-wd 0.01 --sampling shuffle \
  --seed 0 --eval-every 2000 --ckpt-every 1000 --keep 30 --resume auto --out $F/runs/stage-a
