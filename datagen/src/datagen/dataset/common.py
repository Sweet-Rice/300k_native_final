"""Dataset formats, fixed numbers and errors shared by the dataset builder's modules."""
from __future__ import annotations

import sys


# Exit status of the builder. 1 is left to Python (uncaught exception).
EXIT_OK = 0
EXIT_USAGE = 2    # bad arguments or inputs
EXIT_FRESH = 3    # a fresh-encoding rule was violated
EXIT_VERIFY = 4   # --verify found errors
EXIT_MEMORY = 5   # measured memory went over --memory-limit-gb; the build stopped (output incomplete)

DATASET_FORMAT = "ad-training-windows/1"
INDEX_FORMAT = "ad-corpus-scrambled/1"
SPLITS = ("train", "seen", "heldout_encodings", "heldout_programs", "heldout_both")
IDENTITY_DIR = "identity"


class UsageError(Exception):
    """Invalid arguments or inputs (exit code 2)."""


class FreshEncodingError(Exception):
    """A fresh-encoding uniqueness rule was violated or a slot found no usable seed (exit code 3)."""


class MemoryLimitExceeded(Exception):
    """The build's measured memory went over --memory-limit-gb (exit code 5)."""


FRESH_SEED_BASE = 1_000_000
FRESH_RETRIES = 64      # seeds per window slot: slot s owns base + s * FRESH_RETRIES + r, r < FRESH_RETRIES
ENCODINGS_FILE = "encodings.npz"
FRESH_REJECT_REASONS = ("heldout_seed", "disjoint_from_seed", "level1_little_endian",
                        "randomized_transform_error", "randomized_capacity_0")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


UNTIERED = "untiered"
