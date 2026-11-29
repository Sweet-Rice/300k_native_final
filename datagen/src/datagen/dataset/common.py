"""Constants, errors and logging shared by the dataset builder."""
from __future__ import annotations

import sys

EXIT_OK, EXIT_USAGE, EXIT_FRESH, EXIT_MEMORY = 0, 2, 3, 5  # 1 is an uncaught exception

DATASET_FORMAT = "ad-training-windows/1"
INDEX_FORMAT = "ad-corpus-scrambled/1"
SPLITS = ("train", "seen", "heldout_encodings", "heldout_programs", "heldout_both")
IDENTITY_DIR = "identity"
IDENTITY_SEED = -1
UNTIERED = "untiered"
ENCODINGS_FILE = "encodings.npz"

# Fixed window geometry and shard size (recorded in dataset.json).
WINDOW_BYTES = 1024
ALIGN = 8
MIN_CODE_ROWS = 0.5
SHARD_SIZE = 4096

FRESH_RETRIES = 64  # default seeds per window slot: slot s owns base + s * retries + r
FRESH_REJECT_REASONS = ("heldout_seed", "disjoint_from_seed", "level1_little_endian",
                        "randomized_transform_error", "randomized_capacity_0")


class UsageError(Exception):
    """Bad arguments or inputs (exit 2)."""


class FreshEncodingError(Exception):
    """A fresh-encoding rule was violated or a slot found no usable seed (exit 3)."""


class MemoryLimitExceeded(Exception):
    """Measured memory went over --memory-limit-gb (exit 5)."""


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
