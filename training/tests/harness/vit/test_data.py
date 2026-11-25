"""ViT data loader: grid layout, label alignment, cut rows, level sampling, monitoring sets, checks."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from harness.corpus.labels import FT_FIXED, FT_NOT_CODE, FT_REGISTER
from harness.corpus.windows import RECORD_FIELDS, ShardWriter
from harness.vit.data import (
    DATA_ENV, DATASET_FORMAT, MODEL_KEYS, STAGE_A_SHARES, STAGE_B_CURRICULUM, LevelSampler,
    batch_arrays, check_batch, load_split, make_batch, monitor_indices, monitor_sets,
    resolve_data_dir, shares_at, window_set_from_records,
)

W, R, K = 1024, 512, 4


def _blank(level: int = 1) -> dict[str, np.ndarray]:
    """An all-not-code, single-chunk record."""
    rec = {name: np.zeros(shape, dtype=dtype) for name, (dtype, shape) in RECORD_FIELDS(W, K).items()}
    rec["field_type"][:] = FT_NOT_CODE
    rec["field_id"][:] = -1
    rec["instr_class"][:] = -1
    rec["offset"][:] = -1
    rec["offset"][0] = 0
    rec["level"] = np.asarray(level, dtype=np.uint8)
    return rec


def _code(rec, rows, fields=True) -> None:
    """Mark rows as code: bits 0..6 fixed (id 0), the rest register (id 1)."""
    for r in rows:
        ft = rec["field_type"][16 * r:16 * r + 16]
        fi = rec["field_id"][16 * r:16 * r + 16]
        ft[:] = FT_REGISTER if fields else FT_FIXED
        fi[:] = 1 if fields else 0
        if r == rows[0] and fields:
            ft[:7] = FT_FIXED
            fi[:7] = 0


def _instr(rec, row: int, length: int, klass: int = 27) -> None:
    rec["start"][row] = 1
    rec["length"][row] = length
    rec["instr_class"][row] = klass
    _code(rec, list(range(row, min(row + length, R))))


def _two_chunk() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Chunk 0 = rows 0..255 with one head row and an instruction overrunning its end; chunk 1 =
    rows 256..511 whose last instruction overruns the window. Returns (record, instr_row, cut)."""
    rec = _blank()
    rec["chunk_id"][256:] = 1
    rec["offset"][:2] = (0x1000, 0x4000)
    rec["head_rows"][0] = 1
    rec["bytes"][:] = np.arange(W) % 251
    instr_row = np.full(R, -1)
    cut = np.zeros(R, dtype=bool)
    _code(rec, [0], fields=False)            # head row of an instruction begun before the chunk
    cut[0] = True
    for row, n in ((1, 2), (3, 1), (10, 2), (12, 1), (254, 2)):
        _instr(rec, row, n)
        instr_row[row:row + n] = row
    cut[254:256] = True
    # Rows 254..255 overrun chunk 0's end: instruction of length 4 visible for 2 rows.
    rec["length"][254] = 4
    for row, n in ((256, 1), (257, 2), (510, 4)):
        _instr(rec, row, n)
        instr_row[row:min(row + n, R)] = row
    cut[510:] = True
    return rec, instr_row, cut


def _batch(rec):
    return batch_arrays({k: np.asarray(v)[None] for k, v in rec.items()})


def _check(rec, batch=None):
    batch = _batch(rec) if batch is None else batch
    return check_batch(batch, rec["bytes"][None], rec["head_rows"][None])


# --------------------------------------------------------------------------- grid layout

def test_add_example_lands_at_token_4r_plus_c():
    rec = _blank()
    r = 37
    rec["bytes"][2 * r:2 * r + 4] = (0xB3, 0x00, 0x31, 0x00)  # add x1, x2, x3 = 0x003100B3
    windows = window_set_from_records([rec])
    batch = make_batch(windows, [0])
    assert set(batch) == set(MODEL_KEYS)
    assert batch["bits"].shape == (1, R, 4, 4) and batch["bits"].dtype == torch.float32
    assert batch["patch_value"].shape == (1, R, 4) and batch["patch_value"].dtype == torch.int64
    tokens = batch["patch_value"].reshape(1, 4 * R)[0]
    want = {4 * r + c: v for c, v in enumerate((0x3, 0xB, 0x0, 0x0))}
    want.update({4 * (r + 1) + c: v for c, v in enumerate((0x1, 0x3, 0x0, 0x0))})
    for token, value in want.items():
        assert tokens[token].item() == value, token
    others = np.ones(4 * R, dtype=bool)
    others[list(want)] = False
    assert (tokens.numpy()[others] == 0).all()
    bits = batch["bits"].reshape(1, 4 * R, 4)[0]
    for token, value in want.items():
        expected = [1.0 if (value >> b) & 1 else -1.0 for b in range(4)]
        assert bits[token].tolist() == expected
    assert set(torch.unique(batch["bits"]).tolist()) == {-1.0, 1.0}


def test_field_labels_align_with_bits():
    rec = _blank()
    r = 100
    rec["bytes"][2 * r + 1] = 1 << 3            # parcel bit 11 = column 2, bit 3
    rec["field_id"][:] = np.arange(16 * R) % 30000
    rec["field_type"][:] = np.arange(16 * R) % 5
    batch = make_batch(window_set_from_records([rec]), [0])
    assert batch["field_type"].shape == (1, R, 4, 4) and batch["field_id"].dtype == torch.int64
    hot = torch.nonzero(batch["bits"][0] > 0).tolist()
    assert hot == [[r, 2, 3]]
    assert batch["field_id"][0, r, 2, 3].item() == (16 * r + 11) % 30000
    rows, cols, ks = np.meshgrid(np.arange(R), np.arange(4), np.arange(4), indexing="ij")
    flat = 16 * rows + 4 * cols + ks
    assert (batch["field_id"][0].numpy() == flat % 30000).all()
    assert (batch["field_type"][0].numpy() == flat % 5).all()


def test_reporting_fields_stay_out_of_the_batch():
    rec, _, _ = _two_chunk()
    windows = window_set_from_records([rec])
    batch = windows.batch([0])
    for name in ("encoding_id", "seed", "scrambler_level", "randomize", "image_id", "offset", "head_rows"):
        assert name not in batch
    report = windows.report([0])
    assert report["offset"][0].tolist() == [0x1000, 0x4000, -1, -1]
    assert report["head_rows"][0, 0] == 1


# --------------------------------------------------------------------------- instr_row and cut

def test_instr_row_and_cut_with_head_rows_and_overruns():
    rec, instr_row, cut = _two_chunk()
    batch = make_batch(window_set_from_records([rec]), [0])
    assert batch["instr_row"][0].tolist() == instr_row.tolist()
    assert batch["cut"].dtype == torch.bool
    assert batch["cut"][0].tolist() == cut.tolist()
    assert batch["instr_row"][0, 0].item() == -1            # head row
    assert batch["instr_row"][0, 5].item() == -1            # not-code row
    assert batch["chunk_id"][0, 255].item() == 0 and batch["chunk_id"][0, 256].item() == 1
    assert _check(rec) == []


def test_plain_window_has_no_cut_rows():
    rec = _blank()
    for row in range(0, 20, 2):
        _instr(rec, row, 2)
    batch = _batch(rec)
    assert not batch["cut"].any()
    assert batch["instr_row"][0, :20].tolist() == [r - r % 2 for r in range(20)]
    assert _check(rec) == []


# --------------------------------------------------------------------------- sampling

def test_shares_at_curriculum_boundaries():
    assert shares_at(0) == shares_at(1999) == (0.5, 0.5, 0, 0, 0)
    assert shares_at(2000) == shares_at(7999) == (0.1, 0.4, 0.5, 0, 0)
    assert shares_at(8000) == shares_at(13999) == (0.1, 0.2, 0.3, 0.4, 0)
    assert shares_at(14000) == shares_at(19999) == (0.1, 0.2, 0.2, 0.25, 0.25)
    assert shares_at(20000) == shares_at(10**6) == STAGE_A_SHARES == STAGE_B_CURRICULUM[-1][2]
    for _, _, shares in STAGE_B_CURRICULUM:
        assert sum(shares) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        shares_at(-1)


def test_sampler_follows_shares():
    levels = np.repeat(np.arange(5), [300, 1000, 700, 900, 500])
    sampler = LevelSampler(levels, seed=7)
    drawn = np.concatenate([sampler.indices(step, 64, STAGE_A_SHARES) for step in range(400)])
    share = np.bincount(levels[drawn], minlength=5) / len(drawn)
    assert np.abs(share - np.array(STAGE_A_SHARES)).max() < 0.01
    # Windows are drawn from the whole level, not a corner of it.
    assert len(np.unique(drawn[levels[drawn] == 1])) > 900


def test_sampler_is_deterministic_and_skips_zero_shares():
    levels = np.repeat(np.arange(5), 200)
    a, b = LevelSampler(levels, seed=3), LevelSampler(levels, seed=3)
    assert (a.indices(5, 64, shares_at(0)) == b.indices(5, 64, shares_at(0))).all()
    assert not (a.indices(5, 64, shares_at(0)) == a.indices(6, 64, shares_at(0))).all()
    assert not (a.indices(5, 64, shares_at(0)) == LevelSampler(levels, seed=4).indices(5, 64, shares_at(0))).all()
    for step, allowed in ((0, {0, 1}), (2000, {0, 1, 2}), (8000, {0, 1, 2, 3})):
        drawn = np.concatenate([a.indices(s, 64, shares_at(step)) for s in range(100)])
        assert set(levels[drawn].tolist()) == allowed


def test_sampler_rejects_a_share_on_an_empty_level():
    sampler = LevelSampler(np.array([1, 1, 2, 3, 4]), seed=0)
    with pytest.raises(ValueError, match="L0"):
        sampler.indices(0, 8, STAGE_A_SHARES)
    assert set(sampler.indices(0, 8, (0, 1, 0, 0, 0)).tolist()) <= {0, 1}


# --------------------------------------------------------------------------- monitoring sets

def _levels_set(levels):
    records = []
    for lv in levels:
        rec = _blank(int(lv))
        records.append({"level": rec["level"]})
    return window_set_from_records(records)


def test_monitor_indices_deterministic_and_small_levels():
    levels = np.concatenate([np.full(50, 0), np.full(2500, 1), np.full(2000, 3), np.full(10, 4)])
    np.random.default_rng(0).shuffle(levels)
    windows = _levels_set(levels)
    chosen = monitor_indices(windows, seed=1)
    assert [len(chosen[k]) for k in range(5)] == [50, 2000, 0, 2000, 10]
    for k, ix in chosen.items():
        assert (levels[ix] == k).all()
        assert (np.diff(ix) > 0).all()
    assert (chosen[0] == np.flatnonzero(levels == 0)).all()
    again = monitor_indices(windows, seed=1)
    assert all((chosen[k] == again[k]).all() for k in range(5))
    assert not np.array_equal(monitor_indices(windows, seed=2)[1], chosen[1])


def _write_dataset(root, splits):
    """A tiny ad-training-windows/1 directory; ``splits`` maps split -> list of levels."""
    meta = {"format": DATASET_FORMAT, "shards": {}, "counts": {},
            "record_format": {name: {"dtype": np.dtype(dtype).name, "shape": list(shape)}
                              for name, (dtype, shape) in RECORD_FIELDS(W, K).items()}}
    for split, levels in splits.items():
        writer = ShardWriter(root / split, 3, W, K)
        for i, lv in enumerate(levels):
            rec = _blank(lv)
            _instr(rec, 0, 2)
            rec["image_id"] = np.asarray(i, dtype=np.int32)
            writer.add(rec)
        writer.flush()
        meta["shards"][split] = writer.shards
        meta["counts"][split] = {"windows": len(levels)}
    (root / "dataset.json").write_text(json.dumps(meta))


def test_load_split_and_l0_fallback(tmp_path, monkeypatch):
    _write_dataset(tmp_path, {"heldout_encodings": [1, 2, 3, 4, 1, 2, 3],
                              "heldout_programs": [0, 1, 0, 2, 0]})
    monkeypatch.setenv(DATA_ENV, str(tmp_path))
    assert resolve_data_dir() == tmp_path
    full = load_split(None, "heldout_encodings")
    assert len(full) == 7 and full.arrays["field_id"].dtype == np.int16
    assert full.arrays["image_id"].tolist() == list(range(7))
    part = load_split(tmp_path, "heldout_encodings", shards=[1])
    assert part.arrays["image_id"].tolist() == [3, 4, 5]
    sets = monitor_sets(tmp_path, "heldout_encodings", seed=0, per_level=2)
    assert sorted(sets) == [0, 1, 2, 3, 4]
    assert sets[0].split == "heldout_programs"
    assert sorted(sets[0].source.tolist()) in ([0, 2], [0, 4], [2, 4])
    assert sets[1].split == "heldout_encodings" and sets[1].source.tolist() == [0, 4]
    assert sets[4].source.tolist() == [3]
    with pytest.raises(ValueError):
        load_split(tmp_path, "train")
    monkeypatch.delenv(DATA_ENV)
    with pytest.raises(ValueError):
        resolve_data_dir()


# --------------------------------------------------------------------------- check_batch

def _corrupt(edit):
    rec, _, _ = _two_chunk()
    edit(rec)
    return _check(rec)


@pytest.mark.parametrize("edit, phrase", [
    (lambda r: r["start"].__setitem__(3, 0) or r["length"].__setitem__(3, 0)
     or r["instr_class"].__setitem__(3, -1), "gap"),
    (lambda r: r["length"].__setitem__(1, 3), "overlap"),
    (lambda r: r["start"].__setitem__(5, 1) or r["length"].__setitem__(5, 1)
     or r["instr_class"].__setitem__(5, 0), "not-code row"),
    (lambda r: r["length"].__setitem__(5, 2), "non-start row carries length"),
    (lambda r: r["length"].__setitem__(12, 0), "length outside 1..4"),
    (lambda r: r["start"].__setitem__(0, 1) or r["length"].__setitem__(0, 1)
     or r["instr_class"].__setitem__(0, 0), "head row"),
    (lambda r: r["head_rows"].__setitem__(0, 0), "gap"),
    (lambda r: r["field_id"].__setitem__(16 * 10 + 9, -1), "field_id -1"),
    (lambda r: r["field_type"].__setitem__(16 * 5 + 2, FT_FIXED), "field_id -1"),
    (lambda r: r["field_type"].__setitem__(16 * 10 + 3, FT_REGISTER), "mixes field types"),
])
def test_check_batch_flags_label_corruption(edit, phrase):
    errors = _corrupt(edit)
    assert errors, phrase
    assert any(phrase in e for e in errors), errors


def test_check_batch_flags_batch_corruption():
    rec, _, _ = _two_chunk()
    for key, edit, phrase in (
        ("bits", lambda a: a.__setitem__((0, 7, 1, 2), -a[0, 7, 1, 2]), "re-packed bits"),
        ("bits", lambda a: a.__setitem__((0, 7, 1, 2), 0.5), "not +1/-1"),
        ("patch_value", lambda a: a.__setitem__((0, 9, 0), 5), "patch_value"),
        ("instr_row", lambda a: a.__setitem__((0, 0), 1), "instr_row"),
        ("cut", lambda a: a.__setitem__((0, 12), True), "cut disagrees"),
    ):
        batch = _batch(rec)
        edit(batch[key])
        errors = _check(rec, batch)
        assert any(phrase in e for e in errors), (key, phrase, errors)


def test_check_batch_names_windows():
    good, _, _ = _two_chunk()
    bad, _, _ = _two_chunk()
    bad["length"][1] = 3
    windows = window_set_from_records([good, bad])
    raw = windows.records([0, 1])
    errors = check_batch(windows.batch([0, 1]), raw["bytes"], raw["head_rows"], ids=["a", "b"])
    assert errors and all(e.startswith("window b:") for e in errors)


# --------------------------------------------------------------------------- real data

@pytest.mark.skipif(not os.environ.get(DATA_ENV), reason=f"${DATA_ENV} not set")
def test_real_shard_is_clean():
    windows = load_split(None, "seen", shards=[0])
    ix = np.arange(min(512, len(windows)))
    raw = windows.records(ix)
    assert check_batch(make_batch(windows, ix), raw["bytes"], raw["head_rows"]) == []


# --------------------------------------------------------------------------- --sampling shuffle

# Train windows per level of data/stage-a-fresh and data/stage-b-fresh.
FRESH_A_COUNTS = (72_049, 268_535, 268_572, 335_864, 335_845)
FRESH_B_COUNTS = (177_160, 371_997, 384_840, 250_119, 96_164)


def _full_run(counts, shares_of, steps=20_000, batch=64, seed=0):
    from harness.vit.data import ShuffleLevelSampler, curriculum_shares
    levels = np.repeat(np.arange(5), counts)
    sampler = ShuffleLevelSampler(levels, seed, batch, shares_of)
    drawn = np.concatenate([sampler.indices(s, batch, shares_of(s)) for s in range(steps)])
    return levels, sampler, drawn


@pytest.mark.parametrize("counts, shares_of", [
    (FRESH_A_COUNTS, lambda s: STAGE_A_SHARES),
    (FRESH_B_COUNTS, lambda s: __import__("harness.vit.data", fromlist=["x"]).curriculum_shares(s, 20_000)),
], ids=["stage-a", "stage-b"])
def test_shuffle_sampler_does_not_repeat_before_a_level_is_used_up(counts, shares_of):
    levels, sampler, drawn = _full_run(counts, shares_of)
    per_level = np.bincount(levels[drawn], minlength=5)
    assert (per_level == sampler.draws_before(20_000)).all()
    for k in range(5):
        seq = drawn[levels[drawn] == k]
        n = counts[k]
        # Every full pass over the level is a permutation of it; the last, partial pass has no repeat.
        for start in range(0, len(seq), n):
            part = seq[start:start + n]
            assert len(np.unique(part)) == len(part), f"L{k} repeats inside pass {start // n}"
            if len(part) == n:
                assert set(part.tolist()) == set(np.flatnonzero(levels == k).tolist())
        if k >= 1:  # the fresh sets hold L1-L4 for one pass; only L0 wraps
            assert len(seq) <= n, f"L{k}: {len(seq)} draws for {n} windows"


def test_shuffle_sampler_draws_the_same_levels_as_replace():
    from harness.vit.data import ShuffleLevelSampler, curriculum_shares
    levels = np.repeat(np.arange(5), [300, 1000, 700, 900, 500])
    shares_of = lambda s: curriculum_shares(s, 400)
    plain = LevelSampler(levels, seed=7)
    shuffled = ShuffleLevelSampler(levels, 7, 64, shares_of)
    for step in range(400):
        a = plain.indices(step, 64, shares_of(step))
        b = shuffled.indices(step, 64, shares_of(step))
        assert (levels[a] == levels[b]).all()


def test_shuffle_sampler_batches_do_not_depend_on_where_the_run_started():
    from harness.vit.data import ShuffleLevelSampler, curriculum_shares
    levels = np.repeat(np.arange(5), [50, 400, 300, 200, 100])  # small levels: several passes
    shares_of = lambda s: curriculum_shares(s, 600)
    straight = ShuffleLevelSampler(levels, 3, 32, shares_of)
    batches = [straight.indices(s, 32, shares_of(s)) for s in range(600)]
    for start in (1, 137, 599):
        resumed = ShuffleLevelSampler(levels, 3, 32, shares_of)
        for s in range(start, min(start + 20, 600)):
            assert (resumed.indices(s, 32, shares_of(s)) == batches[s]).all()
    other = ShuffleLevelSampler(levels, 4, 32, shares_of)
    assert not (other.indices(5, 32, shares_of(5)) == batches[5]).all()
    with pytest.raises(ValueError, match="batch size"):
        straight.indices(0, 16, shares_of(0))
