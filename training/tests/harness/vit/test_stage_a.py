"""Stage A: lean loading, device-side unpacking, schedule, accumulation, monitor evaluation,
checkpoints, and the training script end to end on a tiny synthetic dataset (CPU, fp32)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import signal
from pathlib import Path

import numpy as np
import pytest
import torch

from harness.corpus.labels import FT_FIXED, FT_IMMEDIATE, FT_NOT_CODE
from harness.corpus.windows import RECORD_FIELDS, ShardWriter
from harness.vit.data import (
    DATA_ENV, DATASET_FORMAT, STAGE_A_KEYS, load_split, load_windows, make_batch, monitor_sets,
    monitor_windows, resolve_data_dir, stage_a_inputs, window_set_from_records,
)
from harness.vit.losses import stage_a_loss
from harness.vit.model import STAGE_A_HEADS, ViTConfig, ViTEncoder
from harness.vit.train import (
    STAGE_A_LR, STAGE_A_STEPS, STAGE_A_WARMUP, build_monitor, checkpoint_path, encoder_state,
    evaluate_stage_a, list_checkpoints, load_encoder_weights, lr_at, prune_checkpoints, save_atomic,
    stage_a_accumulate, stage_a_mask,
)

W, K = 64, 2                      # 64-byte windows: 32 rows
ROWS = W // 2
TINY = {"d": 32, "blocks": 2, "heads": 2}
SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "train_encoder.py"


def _script():
    spec = importlib.util.spec_from_file_location("train_encoder_a", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record(i: int, level: int) -> dict[str, np.ndarray]:
    """A window whose rows repeat a 4-row pattern chosen by i (so masked patches are
    predictable from context); field types: bits 0..6 fixed, the rest immediate, last 2 rows
    not-code."""
    rng = np.random.default_rng(i)
    rec = {name: np.zeros(shape, dtype=dtype) for name, (dtype, shape) in RECORD_FIELDS(W, K).items()}
    pattern = np.random.default_rng(i % 3).integers(0, 1 << 16, 4)
    parcels = np.array([pattern[r % 4] for r in range(ROWS)], dtype=np.uint16)
    rec["bytes"][:] = parcels.astype("<u2").view(np.uint8)
    ft = np.full((ROWS, 16), FT_IMMEDIATE, dtype=np.uint8)
    ft[:, :7] = FT_FIXED
    ft[-2:] = FT_NOT_CODE
    rec["field_type"][:] = ft.ravel()
    rec["field_id"][:] = -1
    rec["instr_class"][:] = -1
    rec["level"] = np.asarray(level, dtype=np.uint8)
    rec["image_id"] = np.asarray(int(rng.integers(100)), dtype=np.int32)
    return rec


def _write_dataset(root: Path, splits: dict[str, list[int]], shard_size: int = 7) -> Path:
    meta = {"format": DATASET_FORMAT, "stage": "A", "shards": {}, "counts": {},
            "record_format": {name: {"dtype": np.dtype(dtype).name, "shape": list(shape)}
                              for name, (dtype, shape) in RECORD_FIELDS(W, K).items()}}
    for split, levels in splits.items():
        writer = ShardWriter(root / split, shard_size, W, K)
        for i, lv in enumerate(levels):
            writer.add(_record(i, lv))
        writer.flush()
        meta["shards"][split] = writer.shards
        meta["counts"][split] = {"windows": len(levels)}
    (root / "dataset.json").write_text(json.dumps(meta))
    return root


@pytest.fixture
def dataset(tmp_path):
    return _write_dataset(tmp_path / "data", {"train": [i % 5 for i in range(40)],
                                              "seen": [i % 5 for i in range(15)]})


# --------------------------------------------------------------------------- loading

def test_stage_a_inputs_equal_make_batch():
    rng = np.random.default_rng(0)
    recs = []
    for i in range(5):
        rec = _record(i, i)
        rec["bytes"][:] = rng.integers(0, 256, W)
        recs.append(rec)
    ws = window_set_from_records(recs)
    ref = make_batch(ws, np.arange(5))
    got = stage_a_inputs(torch.from_numpy(ws.arrays["bytes"]))
    assert got["bits"].dtype == ref["bits"].dtype and got["patch_value"].dtype == ref["patch_value"].dtype
    assert torch.equal(got["bits"], ref["bits"])
    assert torch.equal(got["patch_value"], ref["patch_value"])


def test_lean_loading_matches_full_loading(dataset):
    full = load_split(dataset, "train")
    lean = load_split(dataset, "train", keys=STAGE_A_KEYS)
    assert sorted(lean.arrays) == ["bytes", "level"]
    assert np.array_equal(lean.arrays["bytes"], full.arrays["bytes"])
    assert np.array_equal(lean.level, full.level)
    only_level = load_split(dataset, "train", shards=[1], keys=[])
    assert sorted(only_level.arrays) == ["level"] and len(only_level) == 7
    with pytest.raises(ValueError):
        load_split(dataset, "train", keys=["nope"])

    ix = np.array([33, 2, 9, 2])
    part = load_windows(dataset, "train", ix, ["field_type"])
    assert part.source.tolist() == [2, 9, 33]
    assert np.array_equal(part.arrays["field_type"], full.arrays["field_type"][[2, 9, 33]])

    want = monitor_sets(dataset, "seen", seed=3, per_level=2)
    got = monitor_windows(dataset, "seen", ["bytes", "field_type"], seed=3, per_level=2)
    assert sorted(got) == sorted(want)
    for k in want:
        assert np.array_equal(got[k].source, want[k].source)
        assert np.array_equal(got[k].arrays["bytes"], want[k].arrays["bytes"])
        assert np.array_equal(got[k].arrays["field_type"], want[k].arrays["field_type"])
        assert (got[k].level == k).all()


# --------------------------------------------------------------------------- schedule, masks

def test_stage_a_lr_schedule_endpoints():
    peak, warmup, total = STAGE_A_LR, STAGE_A_WARMUP, STAGE_A_STEPS
    assert (peak, warmup, total) == (5e-4, 1000, 20000)
    assert lr_at(0, peak, warmup, total) == pytest.approx(peak / 1000)
    assert lr_at(999, peak, warmup, total) == pytest.approx(peak)          # the 1,000th step
    assert lr_at(1000, peak, warmup, total) < peak
    assert lr_at(total - 1, peak, warmup, total) == pytest.approx(0.1 * peak)


def test_stage_a_mask_depends_only_on_seed_and_step():
    a = stage_a_mask(8, 512, 4, seed=1, step=7)
    assert torch.equal(a, stage_a_mask(8, 512, 4, seed=1, step=7))
    assert not torch.equal(a, stage_a_mask(8, 512, 4, seed=1, step=8))
    assert not torch.equal(a, stage_a_mask(8, 512, 4, seed=2, step=7))
    counts = a.flatten(1).sum(1)
    assert ((counts >= 307) & (counts <= 314)).all()


# --------------------------------------------------------------------------- accumulation

def _grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


@pytest.mark.parametrize("accum", [2, 4])
def test_accumulation_equals_the_full_batch(accum):
    torch.manual_seed(0)
    model = ViTEncoder(ViTConfig(rows=ROWS, **TINY))
    rng = np.random.default_rng(1)
    raw = torch.from_numpy(rng.integers(0, 256, (8, W), dtype=np.uint8))
    mask = stage_a_mask(8, ROWS, 4, seed=0, step=0, ratio=0.3)
    counts = mask.flatten(1).sum(1)
    assert len(set(counts.tolist())) > 1          # unequal masked counts per window

    model.zero_grad(set_to_none=True)
    full = stage_a_accumulate(model, raw, mask, accum=1, precision="fp32")
    g_full = _grads(model)
    # The full-batch value is the plain mean over every masked patch.
    with torch.no_grad():
        inputs = stage_a_inputs(raw)
        logits = model(inputs["bits"], mask, heads=STAGE_A_HEADS)["masked_patch"]
        ref = stage_a_loss(logits, inputs["patch_value"], mask)
    assert float(full["loss"]) == pytest.approx(float(ref["loss"]), rel=1e-6)
    assert float(full["acc"]) == pytest.approx(float(ref["acc"]), rel=1e-6)

    model.zero_grad(set_to_none=True)
    split = stage_a_accumulate(model, raw, mask, accum=accum, precision="fp32")
    g_split = _grads(model)
    assert float(split["loss"]) == pytest.approx(float(full["loss"]), rel=1e-6)
    assert float(split["acc"]) == pytest.approx(float(full["acc"]), rel=1e-6)
    assert torch.allclose(g_split, g_full, rtol=1e-4, atol=1e-7 * float(g_full.abs().max()))


# --------------------------------------------------------------------------- monitor

def test_monitor_evaluation_is_repeatable(dataset):
    sets = monitor_windows(dataset, "seen", ["bytes", "field_type"], per_level=2)
    mon = build_monitor(sets)
    again = build_monitor(monitor_windows(dataset, "seen", ["bytes", "field_type"], per_level=2))
    assert all(torch.equal(mon.mask[k], again.mask[k]) for k in mon.mask)
    torch.manual_seed(0)
    model = ViTEncoder(ViTConfig(rows=ROWS, **TINY))
    one = evaluate_stage_a(model, mon, device=torch.device("cpu"), batch_size=3, precision="fp32")
    two = evaluate_stage_a(model, again, device=torch.device("cpu"), batch_size=4, precision="fp32")
    assert one["by_level"].keys() == two["by_level"].keys() == {f"L{k}" for k in range(5)}
    assert one["loss"] == pytest.approx(two["loss"], rel=1e-6)
    assert one == evaluate_stage_a(model, mon, device=torch.device("cpu"), batch_size=3,
                                   precision="fp32")
    assert one["loss"] == pytest.approx(math.log(16), abs=0.3)               # near chance
    assert one["acc_by_type"]["other_variable"] is None                         # no such bits
    assert one["by_level"]["L1"]["bits_by_type"]["fixed"] > 0
    assert model.training


# --------------------------------------------------------------------------- checkpoints

def test_prune_keeps_the_last_three_plus_best(tmp_path):
    for step in (2000, 4000, 6000, 8000, 10000):
        save_atomic({"step": step}, checkpoint_path(tmp_path, step))
    save_atomic({"step": 2000}, tmp_path / "best.pt")
    removed = prune_checkpoints(tmp_path, keep=3)
    assert sorted(p.name for p in removed) == ["step-00002000.pt", "step-00004000.pt"]
    assert [s for s, _ in list_checkpoints(tmp_path)] == [6000, 8000, 10000]
    assert (tmp_path / "best.pt").is_file()
    assert not list(tmp_path.glob("*.tmp"))
    assert prune_checkpoints(tmp_path, keep=3) == []


def test_encoder_weights_round_trip(tmp_path):
    torch.manual_seed(0)
    src = ViTEncoder(ViTConfig(rows=ROWS, **TINY))
    cfg = dict(vars(src.cfg), masked_patch_head=False)
    save_atomic({"config": cfg, "state": encoder_state(src)}, tmp_path / "encoder.pt")
    assert not any(k.startswith(("masked_patch_head", "field_type_head")) for k in encoder_state(src))
    torch.manual_seed(1)
    dst = ViTEncoder(ViTConfig(rows=ROWS, masked_patch_head=False, **TINY))
    head_before = dst.field_type_head.weight.clone()
    load_encoder_weights(dst, tmp_path / "encoder.pt")
    for k, v in encoder_state(src).items():
        assert torch.equal(dst.state_dict()[k], v), k
    assert torch.equal(dst.field_type_head.weight, head_before)
    with pytest.raises(ValueError):
        load_encoder_weights(ViTEncoder(ViTConfig(rows=ROWS, d=64, blocks=2, heads=2)),
                             tmp_path / "encoder.pt")


# --------------------------------------------------------------------------- the script

def _args(mod, dataset, out, *extra):
    return mod.parse_args(["--stage", "A", "--data", str(dataset), "--out", str(out),
                           "--device", "cpu", "--threads", "2", "--precision", "fp32",
                           "--batch", "4", "--monitor-per-level", "2", *extra])


def _run(mod, dataset, out, *extra):
    try:
        return mod.run_stage_a(_args(mod, dataset, out, *extra), model_overrides=TINY)
    except mod.UsageError:
        return 2


def _log(out):
    return [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]


def test_short_run_lowers_the_loss_and_writes_outputs(dataset, tmp_path):
    mod = _script()
    out = tmp_path / "run"
    assert _run(mod, dataset, out, "--steps", "40", "--lr", "3e-3", "--warmup", "4",
                "--log-every", "10", "--eval-every", "20", "--ckpt-every", "10", "--keep", "2") == 0
    recs = _log(out)
    evals = [r for r in recs if r["event"] == "eval"]
    train = [r for r in recs if r["event"] == "train"]
    assert [r["step"] for r in evals] == [0, 20, 40]
    assert [r["step"] for r in train] == [10, 20, 30, 40]
    assert evals[0]["loss"] == pytest.approx(math.log(16), abs=0.3)
    assert evals[-1]["loss"] < evals[0]["loss"] - 0.5
    assert train[-1]["loss"] < train[0]["loss"]
    assert all(r["split"] == "seen" for r in evals)
    assert set(train[0]) >= {"loss", "acc", "lr", "grad_norm", "patches_per_sec", "elapsed"}
    assert [s for s, _ in list_checkpoints(out)] == [30, 40]
    best = torch.load(out / "best.pt", weights_only=False)
    assert best["step"] == 40 and best["best_monitor_loss"] == pytest.approx(evals[-1]["loss"])
    enc = torch.load(out / "encoder.pt", weights_only=False)
    assert enc["config"]["masked_patch_head"] is False and enc["step"] == 40
    model = ViTEncoder(ViTConfig(**enc["config"]))
    load_encoder_weights(model, out / "encoder.pt")
    assert not list(out.glob("*.tmp")) and not list(out.glob(".*.tmp"))


def _final_state(out, step):
    return torch.load(checkpoint_path(out, step), weights_only=False)["model"]


def _train_losses(out):
    return {r["step"]: r["loss"] for r in _log(out) if r["event"] == "train"}


COMMON = ("--steps", "8", "--lr", "2e-3", "--warmup", "2", "--log-every", "1",
          "--eval-every", "4", "--ckpt-every", "4")


def test_resume_reproduces_the_uninterrupted_run(dataset, tmp_path):
    mod = _script()
    assert _run(mod, dataset, tmp_path / "a", *COMMON) == 0
    assert _run(mod, dataset, tmp_path / "b", *COMMON, "--stop-at", "3") == 0
    assert [s for s, _ in list_checkpoints(tmp_path / "b")] == [3]
    assert _run(mod, dataset, tmp_path / "b", *COMMON) == 2               # refuses to overwrite
    assert _run(mod, dataset, tmp_path / "b", *COMMON, "--resume", "auto", "--seed", "1") == 2
    assert _run(mod, dataset, tmp_path / "b", *COMMON, "--resume", "auto") == 0
    a, b = _final_state(tmp_path / "a", 8), _final_state(tmp_path / "b", 8)
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert _train_losses(tmp_path / "a") == _train_losses(tmp_path / "b")
    assert any(r["event"] == "resume" and r["step"] == 3 for r in _log(tmp_path / "b"))


def test_signal_checkpoints_and_resume_continues(dataset, tmp_path, monkeypatch):
    mod = _script()
    assert _run(mod, dataset, tmp_path / "a", *COMMON) == 0
    real = mod.stage_a_train_step
    calls = {"n": 0}

    def interrupted(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 5:
            signal.raise_signal(signal.SIGTERM)       # arrives mid-step, as from `kill`
        return real(*a, **kw)

    monkeypatch.setattr(mod, "stage_a_train_step", interrupted)
    handler = signal.getsignal(signal.SIGTERM)
    assert _run(mod, dataset, tmp_path / "b", *COMMON) == mod.EXIT_STOPPED
    assert signal.getsignal(signal.SIGTERM) == handler          # handlers restored
    assert [s for s, _ in list_checkpoints(tmp_path / "b")] == [4, 5]
    assert any(r["event"] == "stop" and r["step"] == 5 for r in _log(tmp_path / "b"))
    monkeypatch.setattr(mod, "stage_a_train_step", real)
    assert _run(mod, dataset, tmp_path / "b", *COMMON, "--resume", "auto") == 0
    a, b = _final_state(tmp_path / "a", 8), _final_state(tmp_path / "b", 8)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_nonfinite_loss_stops_the_run(dataset, tmp_path, monkeypatch):
    mod = _script()
    real = mod.stage_a_train_step

    def poisoned(*a, **kw):
        res = real(*a, **kw)
        if kw["lr"] == mod.lr_at(2, 2e-3, 2, 8):
            res["loss"] = res["loss"] * float("nan")
        return res

    monkeypatch.setattr(mod, "stage_a_train_step", poisoned)
    assert _run(mod, dataset, tmp_path / "a", *COMMON) == mod.EXIT_NONFINITE
    err = [r for r in _log(tmp_path / "a") if r["event"] == "error"]
    assert err and err[0]["first_bad_step"] == 3
    assert list_checkpoints(tmp_path / "a") == []


# --------------------------------------------------------------------------- Muon

MUON = ("--optimizer", "muon", "--muon-lr", "0.02")


def test_muon_run_lowers_the_loss_and_records_the_optimizer(dataset, tmp_path):
    mod = _script()
    out = tmp_path / "run"
    assert _run(mod, dataset, out, *MUON, "--steps", "40", "--lr", "3e-3", "--warmup", "4",
                "--log-every", "10", "--eval-every", "20", "--ckpt-every", "20") == 0
    recs = _log(out)
    evals = [r for r in recs if r["event"] == "eval"]
    train = [r for r in recs if r["event"] == "train"]
    assert evals[-1]["loss"] < evals[0]["loss"] - 0.5
    assert train[-1]["loss"] < train[0]["loss"]
    assert train[0]["lr"] == pytest.approx(lr_at(9, 3e-3, 4, 40))
    assert train[0]["lr_muon"] == pytest.approx(lr_at(9, 0.02, 4, 40))
    ckpt = torch.load(checkpoint_path(out, 40), weights_only=False)
    assert ckpt["optimizer_kind"] == "muon"
    assert ckpt["muon"] == {"muon_lr": 0.02, "muon_momentum": 0.95, "muon_wd": 0.1,
                            "muon_lr_adjust": "original", "muon_qkv": "split"}
    assert set(ckpt["optimizer"]) == {"adamw", "muon"}
    assert ckpt["args"]["optimizer"] == "muon"


def test_adamw_checkpoints_carry_no_optimizer_fields(dataset, tmp_path):
    mod = _script()
    assert _run(mod, dataset, tmp_path / "a", *COMMON, "--stop-at", "4") == 0
    ckpt = torch.load(checkpoint_path(tmp_path / "a", 4), weights_only=False)
    assert "optimizer_kind" not in ckpt and "muon" not in ckpt
    assert not {"optimizer", "muon_lr", "muon_qkv"} & set(ckpt["args"])
    assert type(ckpt["optimizer"]["state"]) is dict and "param_groups" in ckpt["optimizer"]


def test_muon_resume_reproduces_the_uninterrupted_run(dataset, tmp_path):
    mod = _script()
    assert _run(mod, dataset, tmp_path / "a", *COMMON, *MUON) == 0
    assert _run(mod, dataset, tmp_path / "b", *COMMON, *MUON, "--stop-at", "3") == 0
    assert _run(mod, dataset, tmp_path / "b", *COMMON, *MUON, "--resume", "auto") == 0
    a, b = _final_state(tmp_path / "a", 8), _final_state(tmp_path / "b", 8)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert _train_losses(tmp_path / "a") == _train_losses(tmp_path / "b")
    oa = torch.load(checkpoint_path(tmp_path / "a", 8), weights_only=False)["optimizer"]["muon"]
    ob = torch.load(checkpoint_path(tmp_path / "b", 8), weights_only=False)["optimizer"]["muon"]
    assert all(torch.equal(oa["state"][i]["momentum_buffer"], ob["state"][i]["momentum_buffer"])
               for i in oa["state"])


def test_resume_refuses_an_optimizer_mismatch(dataset, tmp_path, capsys):
    mod = _script()
    adam, muon = tmp_path / "adam", tmp_path / "muon"
    assert _run(mod, dataset, adam, *COMMON, "--stop-at", "3") == 0
    assert _run(mod, dataset, muon, *COMMON, *MUON, "--stop-at", "3") == 0
    with pytest.raises(mod.UsageError, match="--optimizer adamw"):
        mod.run_stage_a(_args(mod, dataset, adam, *COMMON, *MUON, "--resume", "auto"), TINY)
    with pytest.raises(mod.UsageError, match="--optimizer muon"):
        mod.run_stage_a(_args(mod, dataset, muon, *COMMON, "--resume", "auto"), TINY)
    for changed in (("--muon-lr", "0.01"), ("--muon-qkv", "stacked"), ("--muon-wd", "0"),
                    ("--muon-momentum", "0.9"), ("--muon-lr-adjust", "match_rms_adamw")):
        with pytest.raises(mod.UsageError, match=changed[0]):
            mod.run_stage_a(_args(mod, dataset, muon, *COMMON, *MUON, *changed, "--resume", "auto"),
                            TINY)
    assert _run(mod, dataset, muon, *COMMON, *MUON, "--resume", "auto") == 0
    # Muon flags without --optimizer muon are an error.
    assert mod.main(["--stage", "0", "--data", str(dataset), "--muon-lr", "0.01"]) == 2
    assert "needs --optimizer muon" in capsys.readouterr().err


# --------------------------------------------------------------------------- real data

@pytest.mark.skipif(not os.environ.get(DATA_ENV), reason=f"${DATA_ENV} not set")
def test_lean_batch_equals_make_batch_on_a_real_shard():
    full = load_split(None, "train", shards=[0])
    lean = load_split(None, "train", shards=[0], keys=STAGE_A_KEYS)
    ix = np.random.default_rng(0).choice(len(full), size=16, replace=False)
    ref = make_batch(full, ix)
    got = stage_a_inputs(torch.from_numpy(lean.arrays["bytes"][ix]))
    assert torch.equal(got["bits"], ref["bits"])
    assert torch.equal(got["patch_value"], ref["patch_value"])
    assert resolve_data_dir() is not None
