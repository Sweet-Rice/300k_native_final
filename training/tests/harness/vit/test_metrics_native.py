"""The C++ metrics core (harness.vit._native_metrics) against the numpy reference."""
from __future__ import annotations

import numpy as np
import pytest

from harness.vit import metrics

pytestmark = pytest.mark.skipif(not metrics.native_available(), reason="extension not built")


@pytest.fixture
def both():
    """Run ``fn`` with the extension off, then on; return both results."""
    def run(fn):
        try:
            metrics.set_native(False)
            ref = fn()
            metrics.set_native(True)
            return ref, fn()
        finally:
            metrics.set_native(True)
    yield run


def random_batch(rng: np.random.Generator, b: int = 6, rows: int = 64):
    """Random tiling of instructions (1-4 rows, some cut, some not-code rows) and predictions."""
    ft = np.full((b, rows, 16), 4, dtype=np.int64)
    fid = np.full((b, rows, 16), -1, dtype=np.int64)
    start = np.zeros((b, rows), dtype=np.int64)
    length = np.zeros((b, rows), dtype=np.int64)
    klass = np.full((b, rows), -1, dtype=np.int64)
    instr_row = np.full((b, rows), -1, dtype=np.int64)
    cut = np.zeros((b, rows), dtype=bool)
    for w in range(b):
        r = 0
        while r < rows:
            if rng.random() < 0.1:
                r += 1
                continue
            n = min(int(rng.integers(1, 5)), rows - r)
            start[w, r], length[w, r] = 1, n
            klass[w, r] = rng.integers(0, 4)
            cut[w, r] = rng.random() < 0.05
            instr_row[w, r:r + n] = r
            bits = n * 16
            # a few fields: runs of bits with a type each
            edges = np.sort(rng.choice(np.arange(1, bits), size=min(4, bits - 1), replace=False))
            lab = np.searchsorted(edges, np.arange(bits), side="right")
            types = rng.integers(0, 3, size=lab.max() + 1)
            ft[w, r:r + n] = types[lab].reshape(n, 16)
            fid[w, r:r + n] = lab.reshape(n, 16)
            r += n
    batch = {"field_type": ft.reshape(b, rows, 4, 4), "field_id": fid.reshape(b, rows, 4, 4),
             "start": start, "length": length, "cut": cut, "instr_class": klass,
             "instr_row": instr_row, "level": np.zeros(b, dtype=np.int64)}
    # grouping: field centres plus noise, so some pairs sit near the thresholds
    centres = rng.normal(size=(b, rows, 16, 8)).astype(np.float32) * 3
    grouping = (centres[:, :, :1] + rng.normal(scale=0.6, size=(b, rows, 16, 8))).astype(np.float32)
    flip = rng.random((b, rows, 16)) < 0.1
    pred_type = np.where(flip, rng.integers(0, 5, size=(b, rows, 16)), ft).reshape(b, rows, 4, 4)
    return batch, grouping.reshape(b, rows, 4, 4, 8), pred_type


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("threshold", [1.0, 1.5, 2.5])
def test_decode_and_score_match(both, seed, threshold):
    rng = np.random.default_rng(seed)
    batch, grouping, pred_type = random_batch(rng)
    ref, nat = both(lambda: metrics.decode_fields(grouping, batch["instr_row"], threshold))
    np.testing.assert_array_equal(ref, nat)
    b, rows = batch["start"].shape
    pl = rng.normal(size=(b, rows, 4)).astype(np.float32)
    pc = rng.integers(0, 3, size=(b, rows))
    ref, nat = both(lambda: metrics.score_batch(batch, pred_type, ref, pl, pc))
    assert ref.keys() == nat.keys()
    for k in ref:
        if isinstance(ref[k], np.ndarray):
            np.testing.assert_array_equal(ref[k], nat[k])
        else:
            assert ref[k] == nat[k], k


def test_clusters_match_and_ambiguous_window_falls_back(both):
    rng = np.random.default_rng(1)
    n, d = 300, 16
    emb = rng.normal(size=(n, d)).astype(np.float32)
    win = np.sort(rng.integers(0, 5, size=n))
    row = np.concatenate([np.arange((win == w).sum()) for w in range(5)])
    # window 5: cosine exactly 0.5 between two members (left to numpy)
    extra = np.zeros((2, d), dtype=np.float32)
    extra[0, 0] = extra[0, 1] = 1.0
    extra[1, 0] = extra[1, 2] = 1.0
    emb = np.concatenate([emb, extra])
    win = np.concatenate([win, [5, 5]])
    row = np.concatenate([row, [0, 1]])
    before = metrics.native_fallbacks["cluster_window"]
    ref, nat = both(lambda: metrics.clusters_from_embeddings(emb, win, row, (6, 128)))
    np.testing.assert_array_equal(ref, nat)
    assert metrics.native_fallbacks["cluster_window"] == before + 1


def test_bad_instr_row_declines_to_reference(both):
    ir = np.full((1, 8), -1, dtype=np.int64)
    ir[0, 6:8] = 7                      # instruction starting at row 7 with 2 rows: row 8 missing
    g = np.zeros((1, 8, 4, 4, 4), dtype=np.float32)
    metrics.set_native(False)
    with pytest.raises(IndexError):
        metrics.decode_fields(g, ir)
    metrics.set_native(True)
    with pytest.raises(IndexError):
        metrics.decode_fields(g, ir)
