#!/usr/bin/env python3
"""Build a training dataset from a flat corpus; see the package docstring of datagen.dataset."""
import sys

from datagen.dataset.cli import main

if __name__ == "__main__":
    sys.exit(main())
