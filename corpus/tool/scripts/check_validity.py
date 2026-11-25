"""Validity of windows built by the merged native path, independent of the Python builder.

Builds window-only fresh windows (ordinary encodings, scrambler levels 0-4) with
make_training_data.run_fresh_task under AD_SCRAMBLER_BACKEND=native, then for each window:
  * decodes every labeled instruction start (start row == 1) of the scrambled window bytes with
    the window's own mapping (transform.decode_scrambled, Python decoder: the native engine is
    switched off for this phase) and the source image at the same offset (isa.decode_instruction),
    and requires equal spec_id, operand values and length; length label * 2 == decoded length;
  * requires the start rows of each chunk to equal the source instruction starts (analysis spans)
    that fall inside the chunk, past its head rows.
Usage: PYTHONPATH=<tree>/src AD_SCRAMBLER_BACKEND=native python validity.py TREE N_IMAGES WINDOWS
"""
import importlib.util, json, sys
from collections import Counter
from pathlib import Path
import numpy as np

tree, n_images, per = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
spec = importlib.util.spec_from_file_location("mtd", tree / "scripts" / "make_training_data.py")
mtd = importlib.util.module_from_spec(spec); sys.modules["mtd"] = mtd; spec.loader.exec_module(mtd)
from harness.scrambler import backend, isa, transform

assert backend.engine() is not None, "native backend not active"
sel = json.load(open(Path(__file__).with_name("work") / "selected.json"))
stems = list(sel)[3:3 + n_images]  # skip the three largest (memory)
params = {"scrambled": "/home/ptran/Projects/training/data/scrambled-v3", "window_bytes": 1024, "align": 8,
          "stride": None, "windows_per_image": 4, "max_chunks": 4, "min_code_rows": 0.5,
          "exclude_origin": frozenset(["toolchain-lib"]), "seen_frac": 0.1, "rng_seed": 7, "budgeted": True,
          "fresh": {"seed_base": 7_000_000, "retries": mtd.FRESH_RETRIES, "id_base": 3,
                    "heldout_seeds": frozenset(), "disjoint_seeds": frozenset(), "window_only": True}}

captured = []
orig = mtd.fresh_window
def fresh_window(*a, **k):
    got = orig(*a, **k); captured.append(got); return got
mtd.fresh_window = fresh_window

built = []  # (level, stem, source, spans, record, mapping)
slot = 0
for n, stem in enumerate(stems):
    e = sel[stem]
    img = {"stem": stem, "sha256": e["sha256"], "image_id": n, "excluded_ranges": e["excluded_ranges"],
           "regions": e["regions"]}
    for level in range(5):
        enc = {"dir": f"s100-l{level}", "level": level, "seed": 100, "scrambler_level": level,
               "randomize": False, "encoding_id": 1 + level, "identity": False}
        try:
            source = mtd.fresh_source(Path(params["scrambled"]), img, enc["dir"])
        except ValueError as exc:
            print("skip", stem, exc); break
        task = {"encoding": enc, "image": img, "count": per, "fresh_slot": slot, "split": None}
        slot += per
        captured.clear()
        r = mtd.run_fresh_task((task, params))
        assert len(captured) == len(r["records"])
        spans = mtd.instruction_spans(source[2])
        for (split, rec), got in zip(r["records"], captured):
            built.append((level, stem, source[0], spans, rec, got["scrambled"].mapping))
print(f"built {len(built)} windows over {len(stems)} images, native fallbacks {backend.fallbacks}", flush=True)

backend.engine = lambda: None  # decode with the Python decoder from here on
per_level = Counter(); insts = Counter(); bad = Counter(); boundary_bad = Counter(); tail = Counter()
import os
if os.environ.get("NEG"):  # negative control: decode each window with the next window's mapping
    built = [b[:5] + (built[(i + 1) % len(built)][5],) for i, b in enumerate(built)]
for level, stem, src, (starts, ends), rec, mapping in built:
    per_level[level] += 1
    data = rec["bytes"].tobytes()
    problems = []
    for c in range(4):
        off = int(rec["offset"][c])
        if off < 0:
            continue
        rows = np.flatnonzero(rec["chunk_id"] == c)
        if not len(rows):
            continue
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        seg = data[2 * r0:2 * r1]
        size = len(seg)
        start_rows = [int(r) for r in np.flatnonzero(rec["start"][r0:r1])]
        head = int(rec["head_rows"][c])
        # boundary check: labeled starts == source instruction starts inside the chunk, after head rows
        i0, i1 = np.searchsorted(starts, off + 2 * head), np.searchsorted(starts, off + size)
        src_starts = [(int(s) - off) // 2 for s in starts[i0:i1]]
        if start_rows != src_starts:
            boundary_bad[level] += 1
            problems.append(f"chunk {c}: {len(start_rows)} start rows vs {len(src_starts)} source starts")
        for row in start_rows:
            pos = 2 * row
            n_bytes = 2 * int(rec["length"][r0 + row])
            s = isa.decode_instruction(src, off + pos, len(src))
            if s.length != n_bytes:
                problems.append(f"chunk {c} row {row}: length label {n_bytes} vs source {s.length}")
                continue
            if pos + n_bytes > size:  # instruction runs past the chunk end: not decodable from the window
                tail[level] += 1
                continue
            try:
                d = transform.decode_scrambled(seg, pos, pos + n_bytes, mapping)
            except ValueError as exc:
                problems.append(f"chunk {c} row {row}: {exc}"); continue
            insts[level] += 1
            if (d.spec_id, d.values, d.length) != (s.spec_id, s.values, s.length):
                problems.append(f"chunk {c} row {row}: {d.spec_id} {d.values} vs {s.spec_id} {s.values}")
    if problems:
        bad[level] += 1
        if sum(bad.values()) <= 10:
            print("BAD", level, stem, int(rec["seed"]), problems[:3])
for level in range(5):
    print(f"L{level}: windows {per_level[level]}, instructions decoded+matched {insts[level] - 0}, "
          f"tail-truncated skipped {tail[level]}, windows with problems {bad[level]}, "
          f"chunks with boundary mismatch {boundary_bad[level]}")
print("TOTAL windows", sum(per_level.values()), "instructions", sum(insts.values()), "bad windows", sum(bad.values()))
sys.exit(1 if sum(bad.values()) else 0)
