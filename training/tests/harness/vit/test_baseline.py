"""B0 bit-statistics baseline on synthetic windows with a known layout."""
from __future__ import annotations

import numpy as np
import torch

from harness.vit.baseline import DEFAULT_PARAMS, B0Params, predict_batch, predict_window
from harness.vit.metrics import MetricAccumulator, adjusted_rand_index

R = 512
FX, RG, IM, NC = 0, 1, 2, 4

# Explicit parameters, so the test does not depend on the values tuned on train data.
PARAMS = B0Params(split_score="mi_sum", min_split=4, split_gain=4.0, min_stats=2,
                  fixed_entropy=0.25, field_nmi=0.9, adjacent_nmi=0.0, fixed_runs=True,
                  reg_min_width=2, reg_max_width=7, reg_min_entropy=0.2, cluster_split_gain=1.0)

# 32-bit layout: opcode 0-6 fixed, rd 7-11 register, funct3 12-14 fixed, imm 15-26 immediate,
# funct5 27-31 fixed. Two classes that differ in every opcode bit.
FIELDS = ((FX, 0, 7), (RG, 7, 5), (FX, 12, 3), (IM, 15, 12), (FX, 27, 5))
OPCODES = {3: 0b0010011, 9: 0b1101100}
FUNCT3, FUNCT5 = 0b010, 0b00000


def _labels() -> tuple[np.ndarray, np.ndarray]:
    ft = np.empty(32, dtype=np.int64)
    fid = np.empty(32, dtype=np.int64)
    for k, (t, lo, w) in enumerate(FIELDS):
        ft[lo:lo + w] = t
        fid[lo:lo + w] = k
    return ft, fid


def _word(rng: np.random.Generator, klass: int) -> int:
    rd = int(rng.integers(32))
    imm = int(rng.integers(1 << 12))
    return OPCODES[klass] | rd << 7 | FUNCT3 << 12 | imm << 15 | FUNCT5 << 27


def synthetic_window(n_per_class: int = 100, seed: int = 0, cut_last: bool = True):
    """Instructions of 2 parcels from rows 0 (classes alternate), not-code after them, and
    optionally one class-3 instruction at row 511 cut by the window end."""
    rng = np.random.default_rng(seed)
    bits01 = np.zeros((R, 16), dtype=np.uint8)
    ft = np.full((R, 16), NC, dtype=np.int64)
    fid = np.full((R, 16), -1, dtype=np.int64)
    start = np.zeros(R, dtype=np.int64)
    length = np.zeros(R, dtype=np.int64)
    klass = np.full(R, -1, dtype=np.int64)
    instr_row = np.full(R, -1, dtype=np.int64)
    cut = np.zeros(R, dtype=bool)
    lt, li = _labels()
    rows = [(2 * i, 3 if i % 2 == 0 else 9) for i in range(2 * n_per_class)]
    if cut_last:
        rows.append((R - 1, 3))
        bits01[R - 3] = rng.integers(2, size=16)     # some not-code noise before it
    for s, c in rows:
        word = _word(rng, c)
        n = min(2, R - s)
        bits01[s:s + n] = ((word >> np.arange(32)) & 1).reshape(2, 16)[:n]
        ft[s:s + n] = lt.reshape(2, 16)[:n]
        fid[s:s + n] = li.reshape(2, 16)[:n]
        start[s], length[s], klass[s] = 1, 2, c
        instr_row[s:s + n] = s
        cut[s:s + n] = n < 2
    return {
        "bits": torch.from_numpy(bits01.astype(np.float32) * 2 - 1).reshape(1, R, 4, 4),
        "field_type": torch.from_numpy(ft).reshape(1, R, 4, 4),
        "field_id": torch.from_numpy(fid).reshape(1, R, 4, 4),
        "start": torch.from_numpy(start)[None], "length": torch.from_numpy(length)[None],
        "instr_class": torch.from_numpy(klass)[None], "instr_row": torch.from_numpy(instr_row)[None],
        "cut": torch.from_numpy(cut)[None], "level": torch.tensor([2]),
    }


def test_recovers_known_layout():
    batch = synthetic_window()
    pred = predict_batch(batch, PARAMS)
    assert pred["field_type"].shape == (1, R, 4, 4) and pred["field"].shape == (1, R, 4, 4)
    assert pred["cluster"].shape == (1, R)
    lt, li = _labels()
    ptype = pred["field_type"].reshape(R, 16)
    pfield = pred["field"].reshape(R, 16)
    starts = np.flatnonzero(batch["start"][0].numpy() == 1)
    for s in starts[:-1]:
        assert (ptype[s:s + 2].reshape(32) == lt).all(), s
        lab = pfield[s:s + 2].reshape(32)
        # Same partition: bits share a predicted label exactly when they share a true field.
        assert ((lab[:, None] == lab[None, :]) == (li[:, None] == li[None, :])).all(), s
    # The cut instruction's visible parcel follows its class's layout.
    assert (ptype[R - 1] == lt[:16]).all()
    # Rows outside instructions are not-code.
    assert (ptype[400:R - 1] == NC).all() and (pfield[400:R - 1] == -1).all()
    # Clusters = classes.
    klass = batch["instr_class"][0].numpy()
    assert adjusted_rand_index(pred["cluster"][0, starts], klass[starts]) == 1.0
    acc = MetricAccumulator()
    acc.add(batch, pred["field_type"], pred["field"], None, pred["cluster"])
    r = acc.result()["L2"]
    assert r["field_type"]["accuracy"] == 1.0
    assert r["field"]["f1"] == 1.0 and r["exact_format"]["rate"] == 1.0
    assert r["clustering"]["ari"] == 1.0


def test_one_instruction_window():
    rng = np.random.default_rng(1)
    bits01 = rng.integers(2, size=(R, 16)).astype(np.uint8)
    length = np.zeros(R, dtype=np.int64)
    instr_row = np.full(R, -1, dtype=np.int64)
    length[10] = 2
    instr_row[10:12] = 10
    out = predict_window(bits01, length, instr_row, PARAMS)
    # One instruction: every position is constant, so everything is one fixed field.
    assert (out["field_type"][10:12] == FX).all()
    assert (out["field"][10:12] == 0).all()
    assert out["cluster"][10] == 0 and (np.delete(out["cluster"], 10) == -1).all()
    assert (np.delete(out["field_type"], [10, 11], axis=0) == NC).all()
    out = predict_window(bits01, length, instr_row, DEFAULT_PARAMS)
    assert (out["field_type"][10:12] == FX).all()


def test_all_not_code_window():
    bits01 = np.random.default_rng(2).integers(2, size=(R, 16)).astype(np.uint8)
    out = predict_window(bits01, np.zeros(R, dtype=np.int64), np.full(R, -1, dtype=np.int64))
    assert (out["field_type"] == NC).all() and (out["field"] == -1).all()
    assert (out["cluster"] == -1).all()


def test_only_cut_instructions():
    # A window whose only instruction runs past its end: no full instruction to gather statistics.
    bits01 = np.zeros((R, 16), dtype=np.uint8)
    length = np.zeros(R, dtype=np.int64)
    instr_row = np.full(R, -1, dtype=np.int64)
    length[R - 1] = 2
    instr_row[R - 1] = R - 1
    out = predict_window(bits01, length, instr_row, PARAMS)
    assert (out["field_type"][R - 1] == FX).all() and out["cluster"][R - 1] == 0


def test_no_label_leakage():
    batch = synthetic_window(seed=3)
    pred = predict_batch(batch, PARAMS)
    rng = np.random.default_rng(4)
    scrambled = dict(batch)
    scrambled["field_type"] = torch.from_numpy(rng.integers(5, size=(1, R, 4, 4)))
    scrambled["field_id"] = torch.from_numpy(rng.integers(-1, 9, size=(1, R, 4, 4)))
    scrambled["instr_class"] = torch.from_numpy(rng.permutation(batch["instr_class"][0].numpy()))[None]
    scrambled["start"] = torch.zeros_like(batch["start"])
    scrambled["level"] = torch.tensor([4])
    again = predict_batch(scrambled, PARAMS)
    for k in pred:
        assert np.array_equal(pred[k], again[k]), k
    # And without those keys at all.
    bare = {k: batch[k] for k in ("bits", "length", "instr_row")}
    bare_pred = predict_batch(bare, PARAMS)
    for k in pred:
        assert np.array_equal(pred[k], bare_pred[k]), k


def test_default_params_run_on_synthetic_window():
    batch = synthetic_window(n_per_class=20, seed=5)
    pred = predict_batch(batch, DEFAULT_PARAMS)
    owned = batch["instr_row"][0].numpy() >= 0
    ptype = pred["field_type"].reshape(R, 16)
    assert (ptype[~owned] == NC).all() and (ptype[owned] != NC).all()
    labels = pred["field"].reshape(R, 16)
    assert (labels[owned] >= 0).all() and (labels[owned] < 32).all()
