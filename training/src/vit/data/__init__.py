"""Training windows for the ViT encoder: split loading, model batches, level sampling, checks.

A dataset directory is in ``ad-training-windows/1`` format (``scripts/make_training_data.py``):
``dataset.json`` plus ``<split>/shard-NNNNN.npz``. Record arrays are documented in
``datagen.corpus.windows``. A split is loaded whole into RAM in its stored dtypes, or only the
arrays named in ``keys`` (Stage A needs just ``bytes`` and ``level``; npz members decompress one
key at a time, so the others are never read).

Model batch (``make_batch``), B windows, R = 512 rows, token index 4r + c:

=================  ==================  ====================================================
key                shape, dtype        meaning
=================  ==================  ====================================================
``bits``           B×R×4×4 float32     bit b of patch (r, c) is parcel bit 4c+b; +1 set, -1 clear
``patch_value``    B×R×4 int64         4-bit value of each patch (0..15)
``field_type``     B×R×4×4 int64       per bit, aligned with ``bits``
``field_id``       B×R×4×4 int64       per bit, aligned with ``bits``; -1 for not-code
``start``          B×R int64           1 on instruction start rows
``length``         B×R int64           parcels (1..4) on start rows, else 0
``instr_class``    B×R int64           class on start rows, else -1
``chunk_id``       B×R int64           chunk of each row
``instr_row``      B×R int64           start row of the owning instruction; -1 on not-code and head rows
``cut``            B×R bool            head rows, and every row of an instruction running past its chunk
``level``          B int64             ladder level (sampling and reporting only)
=================  ==================  ====================================================

A row is a 16-bit parcel read little-endian from 2 bytes; the stored per-bit arrays are flat with
index ``16 * row + grid bit`` and column c holds grid bits 4c+3:4c, so a reshape to R×4×4 aligns
them with ``bits``. Head rows are the leading rows of a chunk that belong to an instruction begun
before the chunk (``head_rows`` per chunk). Encoding metadata (``encoding_id``, ``seed``,
``scrambler_level``, ``randomize``, ``image_id``, ``offset``, ``head_rows``) never enters a batch;
``WindowSet.report`` returns it.

Stage B needs every label of a split too large for RAM (37 GB for 1.28M windows). A
``CompactSplit`` packs the arrays ``make_batch`` needs into 10.25 KB per window (field type and
field id in one byte per bit, start, length and chunk in one byte per row, class as int8;
``compact_records``, range-checked) and ``open_compact_split`` keeps it as memory-mapped files
under a cache directory, built once from the shards. Its ``batch`` equals ``make_batch``.

Modules: common (constants), curriculum (level shares by step), loading (WindowSet, splits,
make_batch), compact (CompactSplit cache), batches (batch arrays), sampling (level samplers,
MultiSplit), monitor (monitor windows), checks (batch consistency).
"""
from __future__ import annotations

from .common import (
    DATA_ENV, DATASET_FORMAT, SPLITS, LEVELS, ROWS, WINDOW_BYTES, MONITOR_PER_LEVEL,
    L0_FALLBACK_SPLIT, MODEL_KEYS, STAGE_A_KEYS, REPORT_KEYS, STAGE_B_CURRICULUM,
    STAGE_A_SHARES,
)
from .curriculum import (
    shares_at, STAGE_B_STEPS, curriculum_shares, Curriculum, parse_curriculum, table_shares,
)
from .loading import (
    resolve_data_dir, WindowSet, split_size, load_split, load_windows, window_set_from_records,
    make_batch,
)
from .compact import (
    STAGE_B_KEYS, COMPACT_FORMAT, COMPACT_LIMITS, COMPACT_KEYS, compact_records, expand_records,
    CompactSplit, compact_split, open_compact_split,
)
from .batches import (
    batch_arrays, to_torch, stage_a_inputs,
)
from .sampling import (
    LevelSampler, ShuffleLevelSampler, MultiSplit,
)
from .monitor import (
    monitor_indices, monitor_sets, monitor_windows,
)
from .checks import (
    check_batch,
)

__all__ = [
    "COMPACT_FORMAT", "COMPACT_KEYS", "COMPACT_LIMITS", "DATA_ENV", "DATASET_FORMAT", "LEVELS",
    "MODEL_KEYS", "MONITOR_PER_LEVEL", "REPORT_KEYS", "SPLITS", "STAGE_A_KEYS",
    "STAGE_A_SHARES", "STAGE_B_CURRICULUM", "STAGE_B_KEYS", "STAGE_B_STEPS", "CompactSplit",
    "LevelSampler", "WindowSet", "batch_arrays", "check_batch", "compact_records",
    "compact_split", "curriculum_shares", "expand_records", "load_split", "load_windows",
    "make_batch", "monitor_indices", "monitor_sets", "monitor_windows", "open_compact_split",
    "parse_curriculum", "resolve_data_dir", "shares_at", "table_shares", "split_size",
    "stage_a_inputs", "to_torch", "window_set_from_records", "MultiSplit", "ShuffleLevelSampler",
]
