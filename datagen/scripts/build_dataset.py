#!/usr/bin/env python3
"""Build a training dataset from a flat corpus (datagen.dataset)."""
import sys

from datagen.dataset.cli import main

if __name__ == "__main__":
    sys.exit(main())
