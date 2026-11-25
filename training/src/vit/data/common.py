"""Dataset constants shared by the vit.data modules (format names, keys, levels, curriculum table)."""
from __future__ import annotations


DATA_ENV = "AD_TRAIN_DATA"
DATASET_FORMAT = "ad-training-windows/1"
SPLITS = ("train", "seen", "heldout_encodings", "heldout_programs", "heldout_both")
LEVELS = 5
ROWS = 512
WINDOW_BYTES = 1024
MONITOR_PER_LEVEL = 2000
L0_FALLBACK_SPLIT = "heldout_programs"
MODEL_KEYS = ("bits", "patch_value", "field_type", "field_id", "start", "length", "instr_class",
              "chunk_id", "instr_row", "cut", "level")
STAGE_A_KEYS = ("bytes", "level")
REPORT_KEYS = ("level", "encoding_id", "seed", "scrambler_level", "randomize", "image_id", "offset",
               "head_rows")
# Stage B curriculum (training.md): (first step, end step, L0..L4 shares). Stage A uses the last row.
STAGE_B_CURRICULUM: tuple[tuple[int, int, tuple[float, ...]], ...] = (
    (0, 2_000, (0.50, 0.50, 0.00, 0.00, 0.00)),
    (2_000, 8_000, (0.10, 0.40, 0.50, 0.00, 0.00)),
    (8_000, 14_000, (0.10, 0.20, 0.30, 0.40, 0.00)),
    (14_000, 20_000, (0.10, 0.20, 0.20, 0.25, 0.25)),
)
STAGE_A_SHARES: tuple[float, ...] = STAGE_B_CURRICULUM[-1][2]
