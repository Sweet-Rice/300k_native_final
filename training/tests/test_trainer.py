import json
import shutil

import numpy as np
import pytest
import torch

from vit.data.compact import STAGE_B_KEYS, MultiSplit, open_compact_split
from vit.data.loading import expand_segments, load_split, monitor_windows, read_meta
from vit.data.sampling import LevelSampler, parse_mix
from vit.model import ViTConfig, ViTEncoder
from vit.trainer.checkpoint import load_encoder_weights, load_model
from vit.trainer.cli import main
from vit.trainer.evaluate import evaluate_stage_b

from .conftest import DATA, MAIN, need


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A 2-split dataset of 8 real windows (train and seen hold the same ones)."""
    src = need(DATA / "eval")
    meta = read_meta(src)
    n = meta["counts"]["heldout_both"]["windows"]
    ws = load_split(src, "heldout_both", list(meta["record_format"]), np.linspace(0, n - 1, 8).astype(int))
    root = tmp_path_factory.mktemp("tiny")
    for split in ("train", "seen"):
        (root / split).mkdir()
        np.savez(root / split / "shard-00000.npz", **ws.arrays)
    counts = {"windows": 8, "by_level": np.bincount(ws.level, minlength=5).tolist()}
    meta = dict(meta, shards={s: ["shard-00000.npz"] for s in ("train", "seen")},
                counts={s: counts for s in ("train", "seen")})
    (root / "dataset.json").write_text(json.dumps(meta))
    return root


def test_sampler_fixed_and_curriculum():
    lv = np.repeat(np.arange(5), 40)
    mix = parse_mix("0:50,50,0,0,0;3:10,10,10,35,35")
    s = LevelSampler(lv, 0, 16, mix)
    assert set(lv[s.indices(0)]) <= {0, 1}
    again = LevelSampler(lv, 0, 16, mix)
    assert np.array_equal(s.indices(7), again.indices(7))
    fixed = LevelSampler(lv, 0, 8, parse_mix("1,1,1,1,1"))
    seen = np.concatenate([fixed.indices(k) for k in range(5)])
    assert len(np.unique(seen)) == len(seen)          # no repeats within a pass of 40 per level


def test_compact_cache_matches_records(tiny, tmp_path):
    ms = MultiSplit()
    for _ in range(2):      # built, then reopened; the same dataset twice is two parts
        ms.add(open_compact_split(tiny, "train", tmp_path / "cache", workers=1))
    ref = load_split(tiny, "train", STAGE_B_KEYS)
    ix = np.array([3, 10, 0, 15])
    got, want = ms.batch(ix), ref.batch(ix % 8)
    assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want)
    assert expand_segments([tiny]) == [tiny]


def run(tiny, out, *extra):
    return main(["--stage", "B", "--data", str(tiny), "--out", str(out), "--steps", "4", "--warmup", "1",
                 "--lr", "1e-3", "--muon-lr", "0.02", "--device", "cpu", "--batch", "2", "--threads", "2",
                 "--ckpt-every", "2", "--eval-every", "4", "--log-every", "1", "--keep", "5",
                 "--cache-root", str(out.parent / "cache"), "--eval-workers", "0", "--no-eval-at-start",
                 "--schedule", "wsd", "--shares", "0:0,50,50,0,0;2:0,10,10,35,35", *extra])


def test_run_checkpoint_and_resume(tiny, tmp_path):
    assert run(tiny, tmp_path / "a") == 0
    full, _ = load_model(tmp_path / "a" / "model.pt")
    shutil.copytree(tmp_path / "a", tmp_path / "b", ignore=shutil.ignore_patterns("step-00000004.pt", "model.pt"))
    assert run(tiny, tmp_path / "b", "--resume", "auto") == 0
    resumed, _ = load_model(tmp_path / "b" / "model.pt")
    for (k, a), b in zip(full.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), k
    assert run(tiny, tmp_path / "b", "--resume", "auto", "--seed", "3") == 2     # settings differ


def test_stage_b2_weights_evaluate(tiny):
    load_model(need(MAIN / "runs/stage-b2/model.pt"))
    model, blob = load_model(need(MAIN / "runs/stage-b2/best.pt"))
    sets = monitor_windows(tiny, "seen", STAGE_B_KEYS, per_level=2)
    rec, line = evaluate_stage_b(model, sets, torch.device("cpu"), 4, 0)
    assert "exact-format" in line and 0 <= rec["summary"]["all"]["exact_format"] <= 1


def test_stage_a_run_writes_encoder(tiny, tmp_path):
    out = tmp_path / "a"
    assert main(["--stage", "A", "--data", str(tiny), "--out", str(out), "--steps", "2", "--lr", "1e-3",
                 "--muon-lr", "0.02", "--device", "cpu", "--batch", "4", "--threads", "2",
                 "--eval-every", "2", "--ckpt-every", "2", "--no-eval-at-start", "--shares", "0,20,20,25,25"]) == 0
    model = ViTEncoder(ViTConfig(masked_patch_head=False))
    assert load_encoder_weights(model, out / "encoder.pt")["step"] == 2
