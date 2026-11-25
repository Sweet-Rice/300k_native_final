"""Per-image window sampling shared by the build and verify paths: image loading, task keys,
origin ranges and the disjoint window sampler."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from datagen.corpus.labels import LoadedImage, OffsetMap, load_identity_image
from datagen.corpus.windows import WindowSampler


def load_image(root: Path, stem: str, *, bit_labels: bool = True) -> LoadedImage:
    """The identity-lane image: the corpus image itself (``bit_labels`` False: verify)."""
    return load_identity_image(root / f"{stem}.bin", root / f"{stem}.ranges.json", bit_labels=bit_labels)


def task_key(enc_dir: str, stem: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{enc_dir}\0{stem}".encode()).digest()[:8], "little")


def _origin_ranges(img: dict[str, Any], params: dict[str, Any]) -> list[tuple[Any, Any]]:
    return [(r["start"], r["end"]) for r in img["regions"] if r.get("origin") in params["exclude_origin"]]


def window_sampler(labels: Any, offsets: OffsetMap, img: dict[str, Any], params: dict[str, Any]) -> WindowSampler:
    """The sampler of one image in one encoding: source intervals mapped through ``offsets``."""
    excluded = offsets.map_ranges(img["excluded_ranges"])
    origin = offsets.map_ranges(_origin_ranges(img, params))
    planned = {reason: offsets.map_ranges(intervals)
               for reason, intervals in img.get("plan_excluded", {}).items()}
    return WindowSampler(labels, excluded=excluded, origin_excluded=origin,
                         window_bytes=params["window_bytes"], align=params["align"],
                         min_code_frac=params["min_code_rows"], labeled_excluded=planned)


def disjoint_rng(params: dict[str, Any], key: int) -> np.random.Generator:
    return np.random.default_rng([params["rng_seed"], key, 2])
