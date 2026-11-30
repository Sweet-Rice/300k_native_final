"""dataset.json, before encodings.finish_fresh adds the fresh-encodings parts.

Label ids: field_type selector 0, register 1, immediate 2, not code 4 (3 unused); field_id is the
field's index in its source format (-1 not code); instr_class indexes scrambler.isa.INSTRUCTIONS
(-1 on non-start rows); level: identity L0, scrambler level 0/1 L1, 2-4 L2-L4. Records are in
(encoding dir, image stem) order, not shuffled. Composition coverage = windows x window_bytes /
eligible code bytes of the cell."""
from __future__ import annotations

from typing import Any

import numpy as np

from datagen.corpus.labels import CLASS_NAMES, FIELD_TYPE_NAMES
from datagen.corpus.windows import RECORD_FIELDS

from .common import ALIGN, DATASET_FORMAT, IDENTITY_SEED, MIN_CODE_ROWS, SHARD_SIZE, WINDOW_BYTES

IMAGE_KEYS = ("image_id", "stem", "group", "sha256", "size", "project", "program", "tier", "lane",
              "compiler", "profile")


def _parameters(args) -> dict[str, Any]:
    return {
        "window_bytes": WINDOW_BYTES, "align": ALIGN, "max_chunks": args.max_chunks, "min_code_rows": MIN_CODE_ROWS,
        "exclude_origin": sorted(set(args.exclude_origin)), "heldout_seeds": args.heldout_seeds,
        "heldout_projects": args.heldout_projects, "heldout_programs": args.heldout_programs,
        "heldout_programs_tiers": args.heldout_programs_tier_list, "seen_frac": args.seen_frac,
        "split_seed": args.split_seed, "shard_size": SHARD_SIZE, "rng_seed": args.rng_seed,
        "target_windows": args.target_windows, "tier_weights": args.tier_weight_map,
        "project_cap": args.project_cap, "level_weights": args.level_weight_map,
        "disjoint_encodings_from": [str(d) for d in args.disjoint_encodings_from],
        "heldout_superset_of": [str(d) for d in args.heldout_superset_of],
        "corpus": str(args.corpus), "passes": args.passes, "share_identity": args.share_identity,
    }


def dataset_document(args, index, planned, counts, stats, coverage, shards, budget, composition) -> dict[str, Any]:
    return {
        "format": DATASET_FORMAT, "stage": args.stage, "parameters": _parameters(args),
        "source": {"index_format": index["format"], "corpus_sha256": index["corpus_sha256"]},
        "record_format": {name: {"dtype": np.dtype(dtype).name, "shape": list(shape)}
                          for name, (dtype, shape) in RECORD_FIELDS(WINDOW_BYTES, args.max_chunks).items()},
        "labels": {"field_type": {str(i): name for i, name in enumerate(FIELD_TYPE_NAMES)},
                   "instr_class": list(CLASS_NAMES), "level": {str(i): f"L{i}" for i in range(5)}},
        "images": [{k: img[k] for k in IMAGE_KEYS} for img in planned["images"]],
        "encodings": [{k: v for k, v in e.items() if k != "images"} | {"image_count": len(e["images"])}
                      for e in planned["encodings"]],
        "splits": planned["splits"], "holdout_sets": planned["holdout_sets"],
        "holdout_fingerprint": planned["holdout_fingerprint"], "train_side": planned["train_side"],
        "identity_lane_sharing": {"share_identity": args.share_identity,
                                  "in_train_side": IDENTITY_SEED in planned["train_side"]["seeds"]},
        "counts": counts, "shards": shards, "skipped": stats, "dedup": planned["dedup"],
        "composition": composition["cells"], "windows_by_compiler": composition["compiler"],
        "windows_by_profile": composition["profile"], "ladder_coverage": {"observed": coverage},
        "weights": budget["weights"], "quotas": budget["quotas"], "shortfall": budget["shortfall"],
        "warnings": budget["warnings"], "level_shares": budget["level_shares"],
    }
