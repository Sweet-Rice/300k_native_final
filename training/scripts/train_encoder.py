#!/usr/bin/env python3
"""Train the ViT encoder (training/README.md); exit status in vit.trainer.loop."""
import sys

from vit.trainer.loop import main

if __name__ == "__main__":
    sys.exit(main())
