"""dataset.json: record format, label enums, the document itself and the composition log."""
from __future__ import annotations

from typing import Any

import numpy as np

from datagen.corpus.labels import CLASS_NAMES, FIELD_TYPE_NAMES, PADDING_CLASS
from datagen.corpus.windows import RECORD_FIELDS

from .common import DATASET_FORMAT
from .plan import IDENTITY_SEED


LADDER_RUNGS = [
    {"rung": "L0", "design": "real RISC-V (RV32IMC)", "lane": "identity copy of the source image",
     "status": "covered"},
    {"rung": "L1", "design": "opcode/funct values, register numbering", "lane": "scrambler --level 0",
     "status": "present"},
    {"rung": "L1", "design": "endianness", "lane": "scrambler --level 1 (byte order inside each 16-bit parcel)",
     "status": "present (parcel order only; data stays little-endian)"},
    {"rung": "L2", "design": "field moves, same in every format", "lane": "scrambler --level 2", "status": "present"},
    {"rung": "L3", "design": "positions differ per format", "lane": "scrambler --level 3", "status": "present"},
    {"rung": "L4", "design": "scattered bits", "lane": "scrambler --level 4", "status": "present"},
    {"rung": "L1-L4 randomized", "design": "register count 8-64, widths, 16-64-bit lengths",
     "lane": "scrambler --randomize at levels 1-4", "status": "present, with the limits below"},
]
LADDER_LIMITS = [
    "Low register counts are unreachable with compiled code: the count is at least the number of "
    "registers the batch uses (about 30 for compiled RV32).",
    "Length and tag bits sit at the same place in every encoding (bits 0-1 ordinary, 0-6 randomized); "
    "the design docs only require them fixed within an encoding, so a model can learn the position.",
    "--randomize rejects most normally linked images (linker relaxation, undecodable words in "
    "executable sections), so the randomized lane is narrow.",
    "The same seed at different levels shares codebooks, so encoding hold-outs hold out whole seeds.",
]


def record_format(window_bytes: int, max_chunks: int) -> dict[str, Any]:
    return {name: {"dtype": np.dtype(dtype).name, "shape": list(shape)}
            for name, (dtype, shape) in RECORD_FIELDS(window_bytes, max_chunks).items()}


def label_enums() -> dict[str, Any]:
    return {
        "field_type": {str(i): name for i, name in enumerate(FIELD_TYPE_NAMES)},
        "field_type_notes": (
            "selector -> 0, register -> 1, immediate -> 2 (includes shamt and FENCE fm/pred/succ), "
            "reserved -> 0, every bit of a layout's fixed_mask (randomized length/format tags, unused "
            "bits) -> 0, not code -> 4. Type 3 (other variable) is unused: no field kind maps to it."),
        # dataset.json text: keeps the package's old name (harness.scrambler, now datagen.scrambler)
        # so the document stays byte-identical to datasets built before the rename.
        "field_id_notes": (
            "Index of the field in its source format's canonical field order (harness.scrambler.isa."
            "FORMATS); bits of one split field share one id; fixed_mask bits share one id equal to the "
            "number of source fields; -1 for not code. Ids are per instruction."),
        "bit_index": "16 * row + grid bit; row = 2 bytes read little-endian; column c = grid bits 4c+3:4c",
        "instr_class": list(CLASS_NAMES),
        "instr_class_notes": (f"Index of spec_id in harness.scrambler.isa.INSTRUCTIONS; padding.nop = "
                              f"{PADDING_CLASS}; -1 on non-start rows. Ids are the same in every encoding; "
                              "training.md compares them within a window only."),
        "level": {str(i): f"L{i}" for i in range(5)},
        "level_notes": "identity -> L0; scrambler level 0 and 1 -> L1; 2 -> L2; 3 -> L3; 4 -> L4",
        "cut_instructions": (
            "The design docs are silent. Bits keep their true labels; an instruction that began before "
            "a chunk has no start row in it (head_rows counts those leading rows, 0-3); one that runs "
            "past the chunk end keeps its start row and true length."),
        "chunks": ("A window packs 1..max_chunks align-sized-multiple chunks of one image under one "
                   "encoding, concatenated in order; chunk_id per row; head_rows and offset per chunk."),
    }


def dataset_document(args, index, planned, counts, stats, coverage, shards, budget, composition) -> dict[str, Any]:
    params = {
        "window_bytes": args.window_bytes, "align": args.align,
        "windows_per_image": 64, "stride": None,
        "max_chunks": args.max_chunks, "min_code_rows": args.min_code_rows,
        "exclude_origin": sorted(set(args.exclude_origin)), "heldout_seeds": args.heldout_seeds,
        "heldout_projects": args.heldout_projects, "heldout_programs": args.heldout_programs, "seen_frac": args.seen_frac,
        "heldout_programs_tiers": args.heldout_programs_tier_list,  # None = every tier
        "exclude_groups": str(args.exclude_groups) if args.exclude_groups else None,
        "split_seed": args.split_seed, "shard_size": args.shard_size, "rng_seed": args.rng_seed,
        "sampling": "budgeted", "target_windows": args.target_windows,
        "tier_weights": args.tier_weight_map, "project_cap": args.project_cap,
        "level_weights": args.level_weight_map, "profile_weights": args.profile_weight_map,
        "train_seeds": None, "emit": "train,seen", "disjoint_from": [],
        "disjoint_encodings_from": [str(d) for d in args.disjoint_encodings_from],
        "heldout_superset_of": [str(d) for d in args.heldout_superset_of],
        "corpus": str(args.corpus), "passes": args.passes, "share_identity": args.share_identity,
    }
    encodings = [{k: v for k, v in e.items() if k != "images"} | {"image_count": len(e["images"])}
                 for e in planned["encodings"]]
    images = [{k: img[k] for k in ("image_id", "stem", "group", "sha256", "size", "project", "program", "tier",
                                   "lane", "compiler", "profile")} for img in planned["images"]]
    document = {
        "format": DATASET_FORMAT,
        "stage": args.stage,
        "parameters": params,
        "source": {"index_format": index["format"], "scrambler_rev": None, "corpus_sha256": index["corpus_sha256"]},
        "record_format": record_format(args.window_bytes, args.max_chunks),
        "labels": label_enums(),
        "images": images,
        "encodings": encodings,
        "splits": planned["splits"],
        "holdout_sets": planned["holdout_sets"],
        "holdout_fingerprint": planned["holdout_fingerprint"],
        "train_side": planned["train_side"],
        "disjoint_from": [],
        "identity_lane_sharing": {
            "share_identity": args.share_identity,
            "in_train_side": IDENTITY_SEED in planned["train_side"]["seeds"],
            "shared_with": [],
            "notes": ("With --share-identity the identity lane (seed -1, L0, the one real encoding) may "
                      "be in the train side of this dataset and of --disjoint-from datasets also built "
                      "with the flag, so both may hold the same real RV32IMC windows; shared_with lists "
                      "the datasets checked here that do. Scrambled seeds, their language_ids and the "
                      "hold-out sets are checked as without the flag. A dataset built earlier with the "
                      "flag records share_identity only; its partners are named by the later run."),
        },
        "counts": counts,
        "ordering": ("Records are written in (encoding dir, image stem, sampling) order, not shuffled; "
                     "loaders should shuffle across shards."),
        "shards": shards,
        "skipped": stats,
        "skipped_encodings": [],
        "dedup": planned["dedup"],
        "skipped_notes": (
            "Window-sampling counters count rejected draws; duplicate_language_id counts (encoding, "
            "image) pairs dropped because an encoding with the same language_id (same ISA, so "
            "identical bytes and labels) already covers the image; the lowest scrambler level is "
            "kept. skipped_encodings lists each affected directory. quarantined_group counts "
            "(encoding, image) pairs of quarantined groups; dedup_cross_project and dedup_common count "
            "windows skipped by the deduplication share test (see dedup). not_train_seed and "
            "not_emitted count (encoding, image) pairs left out by --train-seeds and --emit; "
            "fill_rejected counts packed windows sample_disjoint rejected in its fill phase."),
        "composition": composition["cells"],
        "windows_by_compiler": composition["compiler"],
        "windows_by_profile": composition["profile"],
        "composition_notes": (
            "composition[split][tier][project][level] over the tasks of that cell: windows, "
            "eligible_bytes (code bytes outside excluded ranges, excluded-origin regions and "
            "deduplicated intervals; a train/seen task counts in both train and seen) and coverage "
            "= windows x window_bytes / eligible_bytes (windows may also hold non-code and some "
            "excluded-origin bytes, so coverage is not bounded by 1; in flat and stride modes "
            "windows overlap). Tier 'untiered' = images without corpus.tier."),
        "ladder_coverage": {"rungs": LADDER_RUNGS, "limits": LADDER_LIMITS, "observed": coverage},
    }
    document.update({"weights": budget["weights"], "quotas": budget["quotas"],
                     "shortfall": budget["shortfall"], "warnings": budget["warnings"],
                     "level_shares": budget["level_shares"], "budget_notes": budget["notes"]})
    return document
