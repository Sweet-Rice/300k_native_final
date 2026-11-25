"""The trainer behind scripts/train_encoder.py.

  config      command-line arguments: parsing, validation, header descriptions
  schedule    learning rates and level shares by step; the batch sampler
  checkpoint  checkpoint formats, resume validation, step checkpoints
  loop        what both training loops share: exit codes, signals, run log, interval stats
  stage_a     Stage A (masked-patch pretraining)
  stage_b     Stage B (supervised fine-tuning, several datasets, --data-feed)
  cli         main(): dispatch and exit status
"""
