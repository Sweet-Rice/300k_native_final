#!/usr/bin/env python3
"""Train the ViT encoder: Stage A (masked patch modeling) and Stage B (supervised fine-tuning).

See training/README.md for the stages, logging, checkpoints, optimizer and resume rules, and
vit.trainer.cli for the exit status.
"""
import sys

from vit.trainer.cli import main

if __name__ == "__main__":
    sys.exit(main())
