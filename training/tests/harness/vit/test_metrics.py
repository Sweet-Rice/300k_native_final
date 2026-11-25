"""Evaluation metrics on hand-built windows with independently worked-out answers."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from harness.vit.metrics import (
    MetricAccumulator, adjusted_rand_index, clusters_from_embeddings, connected_components,
    decode_fields, render_markdown, score_batch, threshold_clusters,
)

R = 16
FX, RG, IM, NC = 0, 1, 2, 4

# Layouts as (type, width) runs in bit order; each run is one field.
I_TYPE = ((FX, 7), (RG, 5), (FX, 3), (RG, 5), (IM, 12))           # 32 bits, 5 fields
R_TYPE = ((FX, 7), (RG, 5), (FX, 3), (RG, 5), (RG, 5), (FX, 7))    # 32 bits, 6 fields
C_TYPE = ((FX, 2), (RG, 5), (IM, 9))                               # 16 bits, 3 fields


def runs(layout) -> tuple[np.ndarray, np.ndarray]:
    """Per-bit (type, field id) of a layout given as (type, width) runs."""
    t = np.concatenate([np.full(w, ty) for ty, w in layout])
    i = np.concatenate([np.full(w, k) for k, (_, w) in enumerate(layout)])
    return t, i


class Window:
    """One hand-built window: labels plus a prediction that starts out equal to the labels."""

    def __init__(self, rows: int = R, level: int = 1):
        self.rows = rows
        self.level = level
        self.ft = np.full((rows, 16), NC)
        self.fid = np.full((rows, 16), -1)
        self.start = np.zeros(rows, dtype=np.int64)
        self.length = np.zeros(rows, dtype=np.int64)
        self.klass = np.full(rows, -1)
        self.instr_row = np.full(rows, -1)
        self.cut = np.zeros(rows, dtype=bool)
        self.pt = np.full((rows, 16), NC)
        self.pf = np.full((rows, 16), -1)

    def add(self, row: int, layout, klass: int, cut: bool = False, pred=None) -> None:
        t, i = runs(layout)
        n = len(t) // 16
        self.ft[row:row + n] = t.reshape(n, 16)
        self.fid[row:row + n] = i.reshape(n, 16)
        self.start[row] = 1
        self.length[row] = n
        self.klass[row] = klass
        self.instr_row[row:row + n] = row
        self.cut[row:row + n] = cut
        self.predict(row, layout if pred is None else pred)

    def predict(self, row: int, layout) -> None:
        t, i = runs(layout)
        n = len(t) // 16
        self.pt[row:row + n] = t.reshape(n, 16)
        self.pf[row:row + n] = (i + 100).reshape(n, 16)      # labels need not equal field_id

    def batch(self) -> dict[str, np.ndarray]:
        return {
            "field_type": self.ft.reshape(1, self.rows, 4, 4), "field_id": self.fid.reshape(1, self.rows, 4, 4),
            "start": self.start[None], "length": self.length[None], "instr_class": self.klass[None],
            "instr_row": self.instr_row[None], "cut": self.cut[None], "level": np.array([self.level]),
        }

    def preds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.pt.reshape(1, self.rows, 4, 4), self.pf.reshape(1, self.rows, 4, 4)


def stack(windows: list[Window]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    batches = [w.batch() for w in windows]
    batch = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    pt = np.concatenate([w.preds()[0] for w in windows])
    pf = np.concatenate([w.preds()[1] for w in windows])
    return batch, pt, pf


def result(windows: list[Window], length=None, cluster=None) -> dict:
    batch, pt, pf = stack(windows)
    acc = MetricAccumulator()
    acc.add(batch, pt, pf, length, cluster)
    return acc.result()


def sample_window() -> Window:
    w = Window()
    w.add(0, I_TYPE, 18)
    w.add(2, C_TYPE, 40)
    w.add(3, R_TYPE, 27)
    w.add(5, I_TYPE, 18)
    w.add(7, I_TYPE, 19)       # another class, same format as 18
    return w                   # rows 9.. not code


# --------------------------------------------------------------------------- perfect

def test_perfect_predictions_score_one_everywhere():
    w = sample_window()
    res = result([w], length=w.length[None], cluster=w.klass[None])
    r = res["L1"]
    assert r["boundaries"] == "oracle"
    assert r["windows"] == 1 and r["instructions"] == 5
    ftype = r["field_type"]
    assert ftype["accuracy"] == 1.0 and ftype["macro_f1"] == 1.0 and ftype["macro_f1_code"] == 1.0
    assert set(ftype["per_class"]) == {"fixed", "register", "immediate", "not_code"}
    for name in ("field", "field_fixed_merged"):
        assert (r[name]["precision"], r[name]["recall"], r[name]["f1"]) == (1.0, 1.0, 1.0)
    assert r["field"]["true"] == 5 + 3 + 6 + 5 + 5
    assert r["field_fixed_merged"]["true"] == 4 + 3 + 4 + 4 + 4
    # Formats by true layout: I-type (3 instructions), C, R -> 3 formats; by class: 4 groups.
    assert r["exact_format"]["formats"] == 3 and r["exact_format"]["rate"] == 1.0
    assert r["exact_format"]["formats_multi"] == 1 and r["exact_format"]["rate_multi"] == 1.0
    assert r["exact_format_by_class"]["formats"] == 4 and r["exact_format_by_class"]["rate"] == 1.0
    assert r["instr_exact"]["rate"] == 1.0
    assert r["length"]["accuracy"] == 1.0 and r["length"]["n"] == 5
    assert r["clustering"]["ari"] == 1.0 and r["clustering"]["windows"] == 1


def test_torch_inputs_and_logits():
    w = sample_window()
    batch, pt, pf = stack([w])
    tb = {k: torch.from_numpy(v) for k, v in batch.items()}
    logits = torch.nn.functional.one_hot(torch.from_numpy(pt), 5).float()
    len_logits = torch.nn.functional.one_hot(torch.from_numpy(np.maximum(w.length - 1, 0)), 4)[None].float()
    acc = MetricAccumulator()
    acc.add(tb, logits, torch.from_numpy(pf), len_logits, torch.from_numpy(w.klass[None]))
    r = acc.result()["L1"]
    assert r["field_type"]["accuracy"] == 1.0 and r["field"]["f1"] == 1.0
    assert r["length"]["accuracy"] == 1.0


# --------------------------------------------------------------------------- fields

def test_shifted_field_boundary():
    # True I-type: fixed 0-6, reg 7-11, fixed 12-14, reg 15-19, imm 20-31.
    # Predicted: the rs1/imm boundary one bit late -> reg 15-20, imm 21-31.
    w = Window()
    shifted = ((FX, 7), (RG, 5), (FX, 3), (RG, 6), (IM, 11))
    w.add(0, I_TYPE, 18, pred=shifted)
    r = result([w])["L1"]
    # 3 of 5 predicted fields equal a true field; 3 of 5 true fields are found.
    assert r["field"]["tp"] == 3 and r["field"]["pred"] == 5 and r["field"]["true"] == 5
    assert r["field"]["precision"] == pytest.approx(0.6) and r["field"]["recall"] == pytest.approx(0.6)
    assert r["instr_exact"]["rate"] == 0.0
    # Per bit only bit 20 is wrong (register instead of immediate).
    conf = np.array(r["field_type"]["confusion"])
    assert conf[IM, RG] == 1 and np.trace(conf) == R * 16 - 1


def test_merged_fields_and_wrong_type():
    # Predicted: rd and funct3 merged into one field (majority type register: 5 vs 3 bits),
    # and the immediate typed as register.
    w = Window()
    w.add(0, I_TYPE, 18, pred=((FX, 7), (RG, 8), (RG, 5), (RG, 12)))
    # The merged field's bits carry predicted types RG(5) + FX(3) -> majority register.
    w.pt[0, 12:15] = FX
    r = result([w])["L1"]
    # Matches: fixed 0-6 and reg 15-19. The immediate's bit set matches but its type does not.
    assert r["field"]["tp"] == 2 and r["field"]["pred"] == 4 and r["field"]["true"] == 5
    assert r["field"]["precision"] == pytest.approx(0.5) and r["field"]["recall"] == pytest.approx(0.4)
    assert r["field"]["f1"] == pytest.approx(2 * 0.5 * 0.4 / 0.9)


def test_fixed_merged_variant():
    # Prediction puts all 10 fixed bits of an I-type in one field (labels have 2 fixed fields).
    w = Window()
    w.add(0, I_TYPE, 18)
    w.pf[0, 12:15] = 100          # funct3 joins the opcode's label (100)
    r = result([w])["L1"]
    assert r["field"]["tp"] == 3 and r["field"]["pred"] == 4 and r["field"]["true"] == 5
    assert r["field_fixed_merged"]["f1"] == 1.0
    assert r["exact_format"]["rate"] == 0.0 and r["exact_format_fixed_merged"]["rate"] == 1.0


# --------------------------------------------------------------------------- exact format

def test_exact_format_majority_vote():
    bad = ((FX, 7), (RG, 5), (FX, 3), (RG, 6), (IM, 11))      # wrong I-type layout
    bad_r = ((FX, 7), (RG, 10), (FX, 3), (RG, 5), (FX, 7))     # wrong R-type layout
    bad_c = ((FX, 2), (RG, 5), (RG, 9))                        # wrong C layout
    w = Window(rows=20)
    # Format I: 3 instructions, minority (1) wrong -> correct.
    w.add(0, I_TYPE, 18)
    w.add(2, I_TYPE, 18)
    w.add(4, I_TYPE, 19, pred=bad)
    # Format R: 3 instructions, majority (2) wrong the same way -> incorrect.
    w.add(6, R_TYPE, 27, pred=bad_r)
    w.add(8, R_TYPE, 27, pred=bad_r)
    w.add(10, R_TYPE, 28)
    # Format C: 2 instructions, one right, one wrong -> tie -> incorrect.
    w.add(12, C_TYPE, 40)
    w.add(13, C_TYPE, 40, pred=bad_c)
    # A single-instruction format (layout of 2 parcels with one 32-bit immediate), right.
    w.add(14, ((FX, 7), (IM, 25)), 50)
    r = result([w])["L1"]
    ef = r["exact_format"]
    assert (ef["formats"], ef["correct"]) == (4, 2)            # I and the singleton
    assert ef["rate"] == pytest.approx(0.5)
    assert (ef["formats_multi"], ef["correct_multi"]) == (3, 1)
    assert ef["rate_multi"] == pytest.approx(1 / 3)
    assert ef["true_layout_conflicts"] == 0
    # By class: 18 (2 right) ok, 19 (1 wrong) no, 27 (2 wrong) no, 28 (1 right) ok,
    # 40 (tie) no, 50 ok.
    bc = r["exact_format_by_class"]
    assert (bc["formats"], bc["correct"]) == (6, 3)
    assert (bc["formats_multi"], bc["correct_multi"]) == (3, 1)


def test_formats_are_per_window():
    # The same layout in two windows is two formats.
    w1, w2 = Window(), Window()
    w1.add(0, I_TYPE, 18)
    w2.add(0, I_TYPE, 18, pred=((FX, 32),))
    r = result([w1, w2])["L1"]
    assert (r["exact_format"]["formats"], r["exact_format"]["correct"]) == (2, 1)


# --------------------------------------------------------------------------- cut instructions

def test_cut_instructions_only_in_bit_metrics():
    w = Window()
    w.add(0, I_TYPE, 18)
    # A cut instruction predicted entirely as one immediate field.
    w.add(2, R_TYPE, 27, cut=True, pred=((IM, 32),))
    r = result([w], length=np.zeros((1, R), dtype=np.int64), cluster=np.zeros((1, R), dtype=np.int64))["L1"]
    assert r["instructions"] == 1 and r["cut_excluded"] == 1
    assert r["field"]["f1"] == 1.0 and r["field"]["true"] == 5
    assert r["exact_format"]["formats"] == 1 and r["exact_format"]["rate"] == 1.0
    assert r["length"]["n"] == 1 and r["length"]["accuracy"] == 0.0
    # One non-cut instruction: no window has 2, so ARI is skipped.
    assert r["clustering"]["ari"] is None and r["clustering"]["skipped_windows"] == 1
    # The cut instruction's 32 bits still count per bit: its 17 fixed and 15 register bits are
    # all predicted immediate.
    conf = np.array(r["field_type"]["confusion"])
    assert conf[:, IM].sum() == 12 + 32
    assert conf[FX, IM] == 17 and conf[RG, IM] == 15
    assert r["field_type"]["accuracy"] == pytest.approx(1 - 32 / (R * 16))


def test_length_accuracy_counts_start_rows():
    w = sample_window()
    pl = w.length.copy()
    pl[2] = 2                     # the C instruction predicted 2 parcels
    pl[9] = 3                     # a non-start row: ignored
    r = result([w], length=pl[None])["L1"]
    assert r["length"]["correct"] == 4 and r["length"]["n"] == 5


# --------------------------------------------------------------------------- clustering

def test_ari_known_partitions():
    a = [0, 0, 0, 1, 1, 1]
    assert adjusted_rand_index(a, a) == 1.0
    assert adjusted_rand_index(a, [5, 5, 5, 2, 2, 2]) == 1.0
    # Contingency [[2,1,0],[0,1,2]]: sum C(nij,2) = 2, rows 6, cols 3, C(6,2) = 15:
    # (2 - 6*3/15) / ((6+3)/2 - 6*3/15) = 0.8 / 3.3 = 8/33.
    assert adjusted_rand_index(a, [0, 0, 1, 1, 2, 2]) == pytest.approx(8 / 33)
    # Both trivial and identical.
    assert adjusted_rand_index([1, 1, 1], [0, 0, 0]) == 1.0
    assert adjusted_rand_index([0, 1, 2], [3, 4, 5]) == 1.0
    # One cluster against a real split: index = expected -> 0.
    assert adjusted_rand_index([0, 0, 0, 0], [0, 0, 1, 1]) == pytest.approx(0.0)


def test_ari_averaged_over_windows():
    w1, w2 = sample_window(), sample_window()
    c1 = w1.klass.copy()
    c2 = np.where(w2.start == 1, 0, -1)          # everything in one cluster
    r = result([w1, w2], cluster=np.stack([c1, c2]))["L1"]
    # w2: classes 18,40,27,18,19 vs one cluster: ARI 0 (one side trivial, other not).
    assert r["clustering"]["windows"] == 2
    assert r["clustering"]["ari"] == pytest.approx(0.5)


def test_threshold_clusters_and_embeddings():
    e = np.array([[1, 0], [0.9, 0.1], [0, 1], [-1, 0]], dtype=np.float64)
    lab = threshold_clusters(e, min_cos=0.5)
    assert lab.tolist() == [0, 0, 2, 3]
    out = clusters_from_embeddings(torch.tensor(e), torch.tensor([0, 0, 1, 1]), torch.tensor([3, 5, 0, 2]),
                                   (2, 8))
    assert out[0, 3] == out[0, 5] and out[1, 0] != out[1, 2]
    assert (out[0, [0, 1, 2, 4, 6, 7]] == -1).all()


# --------------------------------------------------------------------------- field decoding

def test_connected_components_chain():
    adj = np.zeros((4, 4), dtype=bool)
    adj[0, 1] = adj[1, 2] = True
    assert connected_components(adj).tolist() == [0, 0, 0, 3]


def test_decode_fields_chain_and_scoring():
    # One 16-bit instruction at row 1. Bits A=0, B=1, C=2 on a line: |A-B| = |B-C| = 0.8 < 1.0,
    # |A-C| = 1.6 >= 1.0 -> one field by connected components. Bits 3..15 far apart.
    rows = 4
    g = np.zeros((1, rows, 4, 4, 16), dtype=np.float32)
    vec = g[0, 1].reshape(16, 16)
    vec[0, 0], vec[1, 0], vec[2, 0] = 0.0, 0.8, 1.6
    for b in range(3, 16):
        vec[b, 1] = 10.0 * b
    instr_row = np.array([[-1, 1, -1, -1]])
    lab = decode_fields(torch.from_numpy(g), torch.from_numpy(instr_row))
    flat = lab[0, 1].reshape(16)
    assert flat[:3].tolist() == [0, 0, 0]
    assert flat[3:].tolist() == list(range(3, 16))
    assert (lab[0, [0, 2, 3]] == -1).all()
    # The decoded chain field equals a true 3-bit fixed field; the 13 singletons do not match a
    # 13-bit immediate.
    w = Window(rows=rows)
    w.add(1, ((FX, 3), (IM, 13)), 7)
    batch = w.batch()
    counts = score_batch(batch, w.preds()[0], lab)
    assert counts["field"] == {"tp": 1, "pred": 14, "true": 2}


def test_decode_fields_two_parcels_and_threshold():
    rows = 3
    g = np.zeros((1, rows, 4, 4, 16), dtype=np.float32)
    v = g[0].reshape(rows, 16, 16)
    v[0, :, 0] = 0.0                    # first parcel: one group at the origin
    v[1, :, 0] = 0.95                   # second parcel: 0.95 away -> joined at threshold 1.0
    instr_row = np.array([[0, 0, -1]])
    lab = decode_fields(g, instr_row)
    assert (lab[0, :2] == 0).all() and (lab[0, 2] == -1).all()
    lab = decode_fields(g, instr_row, threshold=0.9)
    assert (lab[0, 0] == 0).all() and (lab[0, 1] == 16).all()


# --------------------------------------------------------------------------- accumulation

def test_accumulator_per_level_and_markdown():
    w1, w3 = sample_window(), Window(level=3)
    w3.add(0, I_TYPE, 18, pred=((FX, 32),))
    w3.add(2, I_TYPE, 18)
    batch, pt, pf = stack([w1, w3])
    acc = MetricAccumulator()
    acc.add(batch, pt, pf)               # one batch, two levels
    acc.add(*stack([w1]))                # a second batch adds to L1
    res = acc.result()
    assert list(res) == ["L1", "L3"]
    assert res["L1"]["windows"] == 2 and res["L3"]["windows"] == 1
    assert res["L3"]["field"]["tp"] == 5 and res["L3"]["field"]["pred"] == 6
    assert res["L3"]["exact_format"]["correct"] == 0     # 1 right vs 1 wrong: tie
    assert res["L1"]["length"] is None and res["L1"]["clustering"] is None
    md = render_markdown(res, title="test", notes={"L3": "from elsewhere"})
    assert "oracle" in md and "L3 (from elsewhere)" in md and "n/a" in md
    assert "| L1 |" in md and md.count("| L3 (from elsewhere) |") == 1
