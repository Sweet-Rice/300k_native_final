import numpy as np
import pytest

from vit import metrics
from vit.data.compact import STAGE_B_KEYS
from vit.data.loading import monitor_windows

from .conftest import DATA, need


@pytest.fixture(scope="module")
def batch():
    sets = monitor_windows(need(DATA / "eval"), "heldout_both", STAGE_B_KEYS, per_level=8)
    b = sets[2].batch(np.arange(8))
    return {k: v.numpy() for k, v in b.items()}


def perfect(b):
    """Predictions equal to the labels: one-hot grouping vectors per field, true types and lengths."""
    fid = b["field_id"]
    g = np.zeros((*fid.shape, 16), dtype=np.float32)
    g[..., 0] = 10.0 * (fid + 1)
    length = np.eye(4, dtype=np.float32)[np.clip(b["length"] - 1, 0, 3)]
    cluster = np.where(b["start"] == 1, b["instr_class"], -1)
    return b["field_type"], metrics.decode_fields(g, b["instr_row"]), length, cluster


def test_perfect_predictions_score_one(batch):
    acc = metrics.MetricAccumulator()
    acc.add(batch, *perfect(batch))
    r = acc.result()["all"]
    assert r["type_macro_f1"] == 1.0 and r["field_f1"] == 1.0 and r["exact_format"] == 1.0
    assert r["length_acc"] == 1.0 and r["ari"] == 1.0


def test_decode_fields_threshold():
    g = np.zeros((1, 2, 4, 4, 16), dtype=np.float32)
    g[0, 0, 2:, :, 0] = 1.2
    ir = np.array([[0, -1]])
    assert len(np.unique(metrics.decode_fields(g, ir, 1.0)[0, 0])) == 2
    assert len(np.unique(metrics.decode_fields(g, ir, 1.5)[0, 0])) == 1
    assert (metrics.decode_fields(g, ir)[0, 1] == -1).all()
