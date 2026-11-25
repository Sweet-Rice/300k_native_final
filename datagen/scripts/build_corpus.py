#!/usr/bin/env python3
"""Build the corpus images; see the package docstring of datagen.corpus_build."""
import sys

from datagen.corpus_build.cli import main

if __name__ == "__main__":
    sys.exit(main())
