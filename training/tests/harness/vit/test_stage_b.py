"""Stage B: compact label cache, curriculum, batch determinism, model start (encoder weights and
fresh heads), monitor evaluation, and the training script end to end on tiny synthetic datasets
(CPU, fp32), including resume and refusals."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
from pathlib import Path

import numpy as np
import pytest
import torch

from harness.corpus.windows import RECORD_FIELDS, ShardWriter
from harness.vit.data import (
    DATA_ENV, DATASET_FORMAT, STAGE_B_CURRICULUM, STAGE_B_KEYS, LevelSampler, compact_records,
    compact_split, curriculum_shares, expand_records, load_split, make_batch, open_compact_split,
    window_set_from_records,
)
from harness.vit.model import ViTConfig, ViTEncoder
from harness.vit.train import (
    StageBMonitor, checkpoint_path, encoder_state, evaluate_stage_b_monitor, list_checkpoints,
    save_atomic,
)

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parents[2] / "scripts" / "train_encoder.py"
W, K = 64, 2
ROWS = W // 2
TINY = {"d": 32, "blocks": 2, "heads": 2}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


synthetic_record = _load("vit_test_stage0_records", HERE / "test_stage0.py").synthetic_record


def _script():
    return _load("train_encoder_b", SCRIPT)


def _equal_batches(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return (sorted(a) == sorted(b)
            and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k])
                    for k in a))


def _write_dataset(root: Path, splits: dict[str, list[int]], shard_size: int = 7) -> Path:
    meta = {"format": DATASET_FORMAT, "stage": "B", "shards": {}, "counts": {},
            "record_format": {name: {"dtype": np.dtype(dtype).name, "shape": list(shape)}
                              for name, (dtype, shape) in RECORD_FIELDS(W, K).items()}}
    for split, levels in splits.items():
        writer = ShardWriter(root / split, shard_size, W, K)
        for i, lv in enumerate(levels):
            writer.add(synthetic_record(1000 * len(split) + i, level=lv))
        writer.flush()
        meta["shards"][split] = writer.shards
        meta["counts"][split] = {"windows": len(levels)}
    (root / "dataset.json").write_text(json.dumps(meta))
    return root


@pytest.fixture
def dataset(tmp_path):
    return _write_dataset(tmp_path / "data", {"train": [i % 5 for i in range(40)],
                                              "seen": [i % 5 for i in range(15)]})


@pytest.fixture
def eval_dataset(tmp_path):
    """Held-out encodings have no L0; held-out programs do (the monitor takes L0 from there)."""
    return _write_dataset(tmp_path / "eval", {"heldout_encodings": [1 + i % 4 for i in range(12)],
                                              "heldout_programs": [i % 5 for i in range(10)]})


@pytest.fixture
def encoder_file(tmp_path):
    torch.manual_seed(123)
    src = ViTEncoder(ViTConfig(rows=ROWS, **TINY))
    path = tmp_path / "encoder.pt"
    save_atomic({"format": "ad-vit-encoder/1", "stage": "A", "step": 7,
                 "config": dict(vars(src.cfg), masked_patch_head=False),
                 "state": encoder_state(src)}, path)
    return path


# --------------------------------------------------------------------------- compact labels

def test_compact_split_batches_equal_make_batch():
    ws = window_set_from_records([synthetic_record(s, level=s % 5) for s in range(9)])
    cs = compact_split(ws)
    assert len(cs) == 9 and cs.level_counts() == np.bincount(ws.level, minlength=5).tolist()
    for ix in (np.arange(9), np.array([8, 0, 3, 3, 5])):
        assert _equal_batches(cs.batch(ix), make_batch(ws, ix))
    back = expand_records(compact_records(ws.arrays))
    for k in (*STAGE_B_KEYS, "level"):
        assert back[k].dtype == ws.arrays[k].dtype and np.array_equal(back[k], ws.arrays[k]), k


@pytest.mark.parametrize("name, value", [("field_id", 31), ("field_id", -2), ("chunk_id", 16),
                                         ("length", 8), ("instr_class", 128), ("field_type", 8)])
def test_compact_rejects_values_that_do_not_fit(name, value):
    recs = [synthetic_record(s) for s in range(4)]
    recs[2][name][5] = value
    arrays = window_set_from_records(recs).arrays
    with pytest.raises(ValueError, match=f"{name} value {value} in window 12 "):
        compact_records(arrays, first_window=10)


@pytest.mark.parametrize("workers", [1, 2])
def test_compact_cache_builds_reopens_and_detects_changes(dataset, tmp_path, workers):
    cache = tmp_path / "cache"
    cs = open_compact_split(dataset, "train", cache, workers=workers)
    full = load_split(dataset, "train")
    assert len(cs) == len(full) and np.array_equal(cs.level, full.level)
    assert isinstance(cs.arrays["bit_labels"], np.memmap)
    ix = np.random.default_rng(0).integers(0, len(full), 16)
    assert _equal_batches(cs.batch(ix), make_batch(full, ix))
    stamp = (cache / "train" / "cache.json").stat().st_mtime_ns
    again = open_compact_split(dataset, "train", cache, workers=workers)       # reused, not rebuilt
    assert (cache / "train" / "cache.json").stat().st_mtime_ns == stamp
    assert _equal_batches(again.batch(ix), cs.batch(ix))
    part = open_compact_split(dataset, "train", cache, shards=[1, 3])
    sub = load_split(dataset, "train", shards=[1, 3])
    assert part.path.name == "train-shards-1,3" and len(part) == len(sub)
    assert _equal_batches(part.batch(np.arange(len(sub))), make_batch(sub, np.arange(len(sub))))
    assert not list(cache.glob(".*"))
    shard = dataset / "train" / json.loads((dataset / "dataset.json").read_text())["shards"]["train"][0]
    os.utime(shard, ns=(stamp, stamp + 10**9))
    with pytest.raises(ValueError, match="built from other data"):
        open_compact_split(dataset, "train", cache)


def test_compact_cache_build_fails_loudly_on_wide_labels(tmp_path):
    root = _write_dataset(tmp_path / "data", {"train": [1] * 14})
    meta = json.loads((root / "dataset.json").read_text())
    shard = root / "train" / meta["shards"]["train"][1]
    with np.load(shard) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["field_id"][3, 100] = 40
    np.savez_compressed(shard, **arrays)
    with pytest.raises(ValueError, match="field_id value 40 in window 10 "):
        open_compact_split(root, "train", tmp_path / "cache", workers=1)
    assert not (tmp_path / "cache" / "train").exists() and not list((tmp_path / "cache").glob(".*"))


@pytest.mark.skipif(not os.environ.get(DATA_ENV), reason=f"${DATA_ENV} not set")
def test_compact_batches_equal_load_split_on_real_shards(tmp_path):
    names = json.loads((Path(os.environ[DATA_ENV]) / "dataset.json").read_text())["shards"]["train"]
    shards = [0, len(names) - 1]
    full = load_split(None, "train", shards=shards)
    cs = open_compact_split(None, "train", tmp_path / "cache", shards=shards, workers=2)
    assert len(cs) == len(full)
    rng = np.random.default_rng(0)
    for _ in range(3):
        ix = rng.choice(len(full), size=64, replace=False)
        assert _equal_batches(cs.batch(ix), make_batch(full, ix))
    # The whole subset, not only samples: the packed labels round-trip exactly.
    back = cs.records(np.arange(len(cs)))
    for k in (*STAGE_B_KEYS, "level"):
        assert np.array_equal(back[k], full.arrays[k]), k


# --------------------------------------------------------------------------- curriculum, sampling

def test_curriculum_shares_per_step_range():
    rows = [r[2] for r in STAGE_B_CURRICULUM]
    assert rows[0] == (0.5, 0.5, 0, 0, 0) and rows[3] == (0.1, 0.2, 0.2, 0.25, 0.25)
    for step, row in ((0, 0), (1999, 0), (2000, 1), (7999, 1), (8000, 2), (13999, 2), (14000, 3),
                      (19999, 3), (25000, 3)):
        assert curriculum_shares(step) == rows[row], step
    for step, row in ((999, 0), (1000, 1), (3999, 1), (4000, 2), (7000, 3), (9999, 3)):
        assert curriculum_shares(step, 10_000) == rows[row], step      # stretched to 10K steps


def test_sampled_levels_follow_the_curriculum():
    levels = np.repeat(np.arange(5), 200)
    sampler = LevelSampler(levels, seed=0)
    for step, allowed in ((0, {0, 1}), (2500, {0, 1, 2}), (9000, {0, 1, 2, 3}),
                          (15000, {0, 1, 2, 3, 4})):
        drawn = np.concatenate([levels[sampler.indices(s, 64, curriculum_shares(s))]
                                for s in range(step, step + 40)])
        assert set(drawn.tolist()) == allowed, step
        share = np.bincount(drawn, minlength=5) / len(drawn)
        assert np.allclose(share, curriculum_shares(step), atol=0.04), step


def test_batches_depend_only_on_seed_and_step(dataset, tmp_path):
    a = open_compact_split(dataset, "train", tmp_path / "c1", workers=1)
    b = compact_split(load_split(dataset, "train"))
    sa, sb = LevelSampler(a.level, 3), LevelSampler(b.level, 3)
    for step in (0, 5, 2100, 15000):
        ia, ib = (s.indices(step, 8, curriculum_shares(step)) for s in (sa, sb))
        assert np.array_equal(ia, ib)
        assert _equal_batches(a.batch(ia), b.batch(ib))
    other = LevelSampler(a.level, 4).indices(5, 8, curriculum_shares(5))
    assert not np.array_equal(other, sa.indices(5, 8, curriculum_shares(5)))
    assert not np.array_equal(sa.indices(6, 8, curriculum_shares(6)),
                              sa.indices(5, 8, curriculum_shares(5)))


# --------------------------------------------------------------------------- model start

def _args(mod, dataset, out, *extra):
    return mod.parse_args(["--stage", "B", "--data", str(dataset), "--out", str(out),
                           "--device", "cpu", "--threads", "2", "--precision", "fp32",
                           "--batch", "4", "--monitor-per-level", "2",
                           "--cache", str(Path(out).parent / "cache"), "--cache-workers", "1",
                           "--eval-workers", "0",
                           *extra])


def test_encoder_weights_are_loaded_and_heads_are_fresh(dataset, tmp_path, encoder_file):
    mod = _script()
    blob = torch.load(encoder_file, weights_only=False)
    model, init = mod.fresh_stage_b_model(
        _args(mod, dataset, tmp_path / "r", "--encoder", str(encoder_file), "--seed", "5"), ROWS, TINY)
    assert "encoder weights from" in init and "step 7" in init
    state = model.state_dict()
    assert model.masked_patch_head is None
    for k, v in blob["state"].items():
        assert torch.equal(state[k], v), k
    torch.manual_seed(5)
    fresh = ViTEncoder(ViTConfig(rows=ROWS, masked_patch_head=False, **TINY)).state_dict()
    heads = [k for k in state if not k.startswith(("embed.", "encoder."))]
    assert heads and all(k.split(".")[0].endswith("_head") for k in heads)
    for k in heads:
        assert torch.equal(state[k], fresh[k]), k
    # Without --encoder every parameter is the seed's fresh init (the no-pretraining baseline).
    plain, init = mod.fresh_stage_b_model(_args(mod, dataset, tmp_path / "r", "--seed", "5"),
                                          ROWS, TINY)
    assert init.startswith("random init")
    assert all(torch.equal(v, fresh[k]) for k, v in plain.state_dict().items())
    assert not torch.equal(plain.state_dict()["embed.proj.weight"], blob["state"]["embed.proj.weight"])


# --------------------------------------------------------------------------- monitor evaluation

def test_monitor_evaluation_reports_losses_and_oracle_metrics(dataset, eval_dataset):
    from harness.vit.data import monitor_windows
    mon = StageBMonitor("heldout_encodings", monitor_windows(eval_dataset, "heldout_encodings",
                                                             STAGE_B_KEYS, per_level=2))
    assert mon.sources() == {"L0": "heldout_programs", "L1": "heldout_encodings",
                             "L2": "heldout_encodings", "L3": "heldout_encodings",
                             "L4": "heldout_encodings"}
    torch.manual_seed(0)
    model = ViTEncoder(ViTConfig(rows=ROWS, masked_patch_head=False, **TINY))
    one = evaluate_stage_b_monitor(model, mon, device=torch.device("cpu"), batch_size=3,
                                   precision="fp32")
    two = evaluate_stage_b_monitor(model, mon, device=torch.device("cpu"), batch_size=3,
                                   precision="fp32", pad=True)
    par = evaluate_stage_b_monitor(model, mon, device=torch.device("cpu"), batch_size=3,
                                   precision="fp32", workers=2)
    assert par == one                                   # scoring in worker processes
    assert model.training
    assert list(one["losses"]) == ["all", "L0", "L1", "L2", "L3", "L4"]
    assert set(one["losses"]["all"]) == {"type", "group", "start", "len", "supcon", "total"}
    assert one["boundaries"].startswith("oracle")
    assert set(one["by_threshold"]) == {"1", "1.5"}
    s = one["summary"]["L1"]
    assert {"type_macro_f1", "field_f1", "exact_format", "length_acc", "ari"} <= set(s)
    assert one["metrics"]["all"]["windows"] == 10
    for k in one["losses"]:
        for t, v in one["losses"][k].items():
            assert v == pytest.approx(two["losses"][k][t], rel=1e-5, abs=1e-6)
    assert one["summary"] == two["summary"]
    # Pooled losses are the window-weighted mean of the levels' (2 windows each).
    assert one["losses"]["all"]["type"] == pytest.approx(
        np.mean([one["losses"][f"L{k}"]["type"] for k in range(5)]), rel=1e-6)


# --------------------------------------------------------------------------- the script

def _run(mod, dataset, out, *extra):
    try:
        return mod.run_stage_b(_args(mod, dataset, out, *extra), model_overrides=TINY)
    except mod.UsageError:
        return 2


def _log(out):
    return [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]


def test_short_run_lowers_the_loss_and_writes_outputs(dataset, eval_dataset, encoder_file, tmp_path):
    mod = _script()
    out = tmp_path / "run"
    assert _run(mod, dataset, out, "--encoder", str(encoder_file), "--eval-data", str(eval_dataset),
                "--steps", "30", "--lr", "3e-3", "--warmup", "3", "--log-every", "10",
                "--eval-every", "15", "--ckpt-every", "10", "--keep", "2") == 0
    recs = _log(out)
    start = recs[0]
    assert start["event"] == "start" and "encoder weights from" in start["init"]
    assert start["best_set"] == "heldout_encodings"
    evals = [r for r in recs if r["event"] == "eval"]
    train = [r for r in recs if r["event"] == "train"]
    assert [(r["step"], r["set"]) for r in evals] == [
        (s, n) for s in (0, 15, 30) for n in ("seen", "heldout_encodings")]
    assert [r["step"] for r in train] == [10, 20, 30]
    assert train[-1]["total"] < train[0]["total"]
    assert evals[-1]["losses"]["all"]["total"] < evals[1]["losses"]["all"]["total"]
    assert set(train[0]) >= {"type", "group", "start", "len", "supcon", "total", "lr", "grad_norm",
                             "patches_per_sec", "shares", "windows_by_level", "rss"}
    # 30 steps stretch the curriculum: steps 0-2 L0/L1 only, ..., steps 21-29 every level.
    assert train[0]["shares"] == list(curriculum_shares(9, 30)) == [0.1, 0.4, 0.5, 0, 0]
    assert sum(train[0]["windows_by_level"]) == 40 and sum(train[0]["windows_by_level"][3:]) == 0
    assert train[-1]["shares"] == [0.1, 0.2, 0.2, 0.25, 0.25]
    assert [s for s, _ in list_checkpoints(out)] == [20, 30]
    best = torch.load(out / "best.pt", weights_only=False)
    he = [r for r in evals if r["set"] == "heldout_encodings" and r["step"] > 0]
    top = max(he, key=lambda r: r["summary"]["all"]["exact_format"])
    assert best["best_set"] == "heldout_encodings" and best["step"] == top["step"]
    final = torch.load(out / "model.pt", weights_only=False)
    assert final["stage"] == "B" and final["step"] == 30
    model = ViTEncoder(ViTConfig(**final["config"]))
    model.load_state_dict(final["state"])
    assert not list(out.glob(".*.tmp"))


def test_best_falls_back_to_seen_and_random_init_is_logged(dataset, tmp_path, capsys):
    mod = _script()
    out = tmp_path / "run"
    assert _run(mod, dataset, out, "--steps", "4", "--warmup", "1", "--eval-every", "2",
                "--no-eval-at-start", "--accum", "2") == 0
    text = capsys.readouterr().out
    assert "random init (no pretraining)" in text and "no --eval-data given" in text
    recs = _log(out)
    assert recs[0]["best_set"] == "seen" and recs[0]["init"].startswith("random init")
    assert {r["set"] for r in recs if r["event"] == "eval"} == {"seen"}


COMMON = ("--steps", "8", "--lr", "2e-3", "--warmup", "2", "--log-every", "1",
          "--eval-every", "4", "--ckpt-every", "4")
MUON = ("--optimizer", "muon", "--muon-lr", "0.02", "--muon-wd", "0.01")


def _final_state(out, step):
    return torch.load(checkpoint_path(out, step), weights_only=False)["model"]


def _train_losses(out):
    return {r["step"]: (r["total"], r["grad_norm"]) for r in _log(out) if r["event"] == "train"}


@pytest.mark.parametrize("opt", [(), MUON], ids=["adamw", "muon"])
def test_resume_reproduces_the_uninterrupted_run(dataset, eval_dataset, encoder_file, tmp_path, opt):
    mod = _script()
    common = (*COMMON, *opt, "--encoder", str(encoder_file), "--eval-data", str(eval_dataset))
    assert _run(mod, dataset, tmp_path / "a", *common) == 0
    assert _run(mod, dataset, tmp_path / "b", *common, "--stop-at", "3") == 0
    assert [s for s, _ in list_checkpoints(tmp_path / "b")] == [3]
    assert _run(mod, dataset, tmp_path / "b", *common) == 2               # refuses to overwrite
    assert _run(mod, dataset, tmp_path / "b", *common, "--resume", "auto") == 0
    a, b = _final_state(tmp_path / "a", 8), _final_state(tmp_path / "b", 8)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert _train_losses(tmp_path / "a") == _train_losses(tmp_path / "b")
    ea = [r["summary"] for r in _log(tmp_path / "a") if r["event"] == "eval" and r["step"] == 8]
    eb = [r["summary"] for r in _log(tmp_path / "b") if r["event"] == "eval" and r["step"] == 8]
    assert ea == eb and len(ea) == 2
    assert any(r["event"] == "resume" and r["step"] == 3 for r in _log(tmp_path / "b"))


def test_signal_checkpoints_and_resume_continues(dataset, tmp_path, monkeypatch):
    mod = _script()
    assert _run(mod, dataset, tmp_path / "a", *COMMON) == 0
    real = mod.stage_b_train_step
    calls = {"n": 0}

    def interrupted(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 5:
            signal.raise_signal(signal.SIGTERM)
        return real(*a, **kw)

    monkeypatch.setattr(mod, "stage_b_train_step", interrupted)
    assert _run(mod, dataset, tmp_path / "b", *COMMON) == mod.EXIT_STOPPED
    assert [s for s, _ in list_checkpoints(tmp_path / "b")] == [4, 5]
    monkeypatch.setattr(mod, "stage_b_train_step", real)
    assert _run(mod, dataset, tmp_path / "b", *COMMON, "--resume", "auto") == 0
    a, b = _final_state(tmp_path / "a", 8), _final_state(tmp_path / "b", 8)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_refusals(dataset, eval_dataset, encoder_file, tmp_path, capsys):
    mod = _script()
    out = tmp_path / "b"
    base = (*COMMON, "--encoder", str(encoder_file))
    assert _run(mod, dataset, out, *base, "--stop-at", "2") == 0
    for changed in (("--seed", "1"), ("--eval-data", str(eval_dataset)), ("--batch", "8"),
                    ("--steps", "9")):
        with pytest.raises(mod.UsageError, match=changed[0]):
            mod.run_stage_b(_args(mod, dataset, out, *base, *changed, "--resume", "auto"), TINY)
    with pytest.raises(mod.UsageError, match="--encoder"):
        mod.run_stage_b(_args(mod, dataset, out, *COMMON, "--resume", "auto"), TINY)
    with pytest.raises(mod.UsageError, match="--optimizer adamw"):
        mod.run_stage_b(_args(mod, dataset, out, *base, *MUON, "--resume", "auto"), TINY)
    # A Stage A checkpoint is not a Stage B one.
    a_out = tmp_path / "a"
    save_atomic({"format": "ad-vit-stage-a/1", "step": 1}, checkpoint_path(a_out, 1))
    with pytest.raises(mod.UsageError, match="not a Stage B checkpoint"):
        mod.run_stage_b(_args(mod, dataset, a_out, *COMMON, "--resume", "auto"), TINY)
    # An encoder of another shape.
    with pytest.raises(mod.UsageError, match="--encoder"):
        mod.run_stage_b(_args(mod, dataset, tmp_path / "c", *base), {"d": 64, "blocks": 2, "heads": 2})
    assert mod.main(["--stage", "B", "--data", str(dataset), "--encoder", str(tmp_path / "nope.pt")]) == 2
    assert mod.main(["--stage", "A", "--data", str(dataset), "--encoder", str(encoder_file)]) == 2
    assert mod.main(["--stage", "B", "--data", str(dataset), "--eval-data", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "not found" in err and "Stage B option" in err and "dataset.json" in err
    assert _run(mod, dataset, out, *base, "--resume", "auto") == 0
