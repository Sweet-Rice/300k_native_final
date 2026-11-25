#!/usr/bin/env python3
"""Compares window-only scrambling with whole-image scrambling, record for record.

For sampled (image, scrambler level) pairs: draw window positions as the dataset builder does,
then build each window's record twice under the same fresh seed, once from the whole image
transformed (the reference path) and once from the window's bytes only, and compare every array.
Usage: check_window_only.py SCRAMBLED_DIR N_IMAGES [WINDOWS_PER_IMAGE [IMAGES_JSON]]

IMAGES_JSON (optional) replaces SCRAMBLED_DIR/index.json (~350 MB) with a compact file of
{stem: {"sha256", "size", "excluded_ranges", "regions"}}; its first three stems are taken as
the largest images and N_IMAGES more are drawn from the rest.
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("mtd", Path(__file__).with_name("make_training_data.py"))
mtd = importlib.util.module_from_spec(spec); sys.modules["mtd"] = mtd; spec.loader.exec_module(mtd)

scrambled = Path(sys.argv[1]); n_images = int(sys.argv[2]); per = int(sys.argv[3]) if len(sys.argv) > 3 else 4
if len(sys.argv) > 4:
    compact = json.loads(Path(sys.argv[4]).read_text())
    index = {"images": {s: {"sha256": e["sha256"], "size": e["size"],
                            "corpus": {"excluded_ranges": e["excluded_ranges"], "regions": e["regions"]}}
                        for s, e in compact.items()}}
    stems = list(compact)
    picked = stems[3:3 + n_images] + sorted(stems, key=lambda s: -index["images"][s]["size"])[:3]
else:
    index = json.loads((scrambled / "index.json").read_text())
    stems = sorted(index["images"])
    rng = np.random.default_rng(12345)
    picked = [stems[i] for i in rng.choice(len(stems), size=n_images, replace=False)]
    # always include the largest images
    sizes = sorted(stems, key=lambda s: -index["images"][s]["size"])
    picked += sizes[:3]
params = {"window_bytes": 1024, "align": 8, "min_code_rows": 0.5, "max_chunks": 4, "exclude_origin": ["toolchain-lib"],
          "rng_seed": 1}
sc = mtd._scramble_corpus()
checked = mismatched = 0; t_slow = t_fast = 0.0
for n, stem in enumerate(picked):
    corpus = index["images"][stem].get("corpus") or {}
    img = {"stem": stem, "sha256": index["images"][stem]["sha256"], "excluded_ranges": corpus.get("excluded_ranges") or [],
           "regions": corpus.get("regions") or []}
    try:
        source = mtd.fresh_source(scrambled, img)
    except ValueError:  # a nolibc twin that is not in the identity lane
        continue
    plain = mtd.plain_code_rows(source[0], source[1])
    sampler = mtd._window_sampler(plain, mtd.OffsetMap(None, False), img, params)
    positions, _ = sampler.sample_disjoint(np.random.default_rng([7, n]), per, 4)
    if not positions:
        continue
    spans = mtd.instruction_spans(source[2])
    for level in (0, 1, 2, 3, 4):
        for k, chunks in enumerate(positions):
            seed = 2_000_000_000 + n * 1000 + level * 100 + k
            mapping = sc.encoding_mapping(seed, level, False, source[2].used_registers)
            meta = {"level": 1, "seed": seed, "scrambler_level": level, "randomize": False, "image_id": 0, "encoding_id": 0}
            t = time.perf_counter()
            _, loaded = mtd.fresh_scramble(seed, level, False, stem, source, mapping=mapping)
            ref = mtd.assemble_record(loaded.labels, chunks, max_chunks=4, meta=meta)
            t_slow += time.perf_counter() - t
            t = time.perf_counter()
            _, small, moved = mtd.window_only_scramble(mapping, stem, source, chunks, spans)
            got = mtd.assemble_record(small.labels, moved, max_chunks=4, meta=meta)
            for i, c in enumerate(chunks):
                got["offset"][i] = c.offset
            t_fast += time.perf_counter() - t
            checked += 1
            bad = [key for key in ref if not np.array_equal(ref[key], got[key])]
            if bad:
                mismatched += 1
                if mismatched <= 5:
                    print(f"MISMATCH {stem} level {level} window {k}: {bad}")
from harness.scrambler import backend
print(f"backend {backend.current()}, native fallbacks {backend.fallbacks}")
print(f"images {len(picked)}, windows compared {checked}, mismatched {mismatched}; "
      f"whole-image {t_slow / max(checked, 1) * 1000:.1f} ms/window, window-only {t_fast / max(checked, 1) * 1000:.1f} ms/window")
sys.exit(1 if mismatched else 0)
