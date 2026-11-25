"""Stage 0 integration: loader -> model -> Stage B losses -> optimizer step; schedule; gradient
accumulation; loss floors; the cut rule on a real batch (when $AD_TRAIN_DATA is set)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from harness.corpus.labels import FT_FIXED, FT_IMMEDIATE, FT_NOT_CODE, FT_REGISTER
from harness.corpus.windows import RECORD_FIELDS
from harness.vit.data import (
    DATA_ENV, check_batch, load_split, make_batch, resolve_data_dir, window_set_from_records,
)
from harness.vit.losses import (
    group_loss, instruction_cut, stage_b_losses, supcon_instr_row, supcon_loss,
)
from harness.vit.model import STAGE_B_HEADS, ViTConfig, ViTEncoder
from harness.vit.train import (
    accumulate_gradients, evaluate_stage_b, group_parts, group_reg_floor, lr_at, make_optimizer,
    micro_batches, stage_b_forward, supcon_floor, train_step,
)

W, K = 64, 2                      # 64-byte windows: 32 rows, two chunks of 16 rows
ROWS = W // 2
SMALL = ViTConfig(rows=ROWS, d=32, blocks=2, heads=2, masked_patch_head=False)
SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "train_encoder.py"


# --------------------------------------------------------------------------- synthetic records

def _label_instr(rec, row, length, klass, visible, rng):
    """Start row ``row`` of ``length`` parcels, ``visible`` of them inside the window's chunk.
    First row: bits 0..6 fixed (id 0), 7..11 register (id 1), 12..15 immediate (id 2);
    later rows: immediate (id 2) or a second register (id 3)."""
    rec["start"][row] = 1
    rec["length"][row] = length
    rec["instr_class"][row] = klass
    for i, r in enumerate(range(row, row + visible)):
        ft = rec["field_type"][16 * r:16 * r + 16]
        fi = rec["field_id"][16 * r:16 * r + 16]
        if i == 0:
            ft[:7], fi[:7] = FT_FIXED, 0
            ft[7:12], fi[7:12] = FT_REGISTER, 1
            ft[12:], fi[12:] = FT_IMMEDIATE, 2
        elif rng.random() < 0.5:
            ft[:], fi[:] = FT_IMMEDIATE, 2
        else:
            ft[:], fi[:] = FT_REGISTER, 3


def synthetic_record(seed: int, level: int = 1) -> dict[str, np.ndarray]:
    """A two-chunk 64-byte window. Chunk 0 (rows 0..15) ends with an instruction overrunning it
    (cut); chunk 1 (rows 16..31) starts with one head row and ends in not-code rows. Classes come
    from a small set so SupCon has positives; instruction counts vary with the seed."""
    rng = np.random.default_rng(seed)
    rec = {name: np.zeros(shape, dtype=dtype) for name, (dtype, shape) in RECORD_FIELDS(W, K).items()}
    rec["bytes"][:] = rng.integers(0, 256, W)
    rec["field_type"][:] = FT_NOT_CODE
    rec["field_id"][:] = -1
    rec["instr_class"][:] = -1
    rec["level"] = np.asarray(level, dtype=np.uint8)
    rec["chunk_id"][16:] = 1
    rec["offset"][:] = (0x1000, 0x8000)
    rec["head_rows"][1] = 1
    classes = (3, 5, 7)

    def tile(first, end):
        r = first
        while r < end:
            n = int(min(rng.choice([1, 2]), end - r))
            _label_instr(rec, r, n, int(rng.choice(classes)), n, rng)
            r += n

    over = 13 + int(rng.integers(0, 2))
    tile(0, over)
    _label_instr(rec, over, 4, 7, 16 - over, rng)   # runs past chunk 0's end: cut
    head = rec["field_type"][16 * 16:16 * 17]
    head[:] = FT_IMMEDIATE
    rec["field_id"][16 * 16:16 * 17] = 2
    code_end = 26 + int(rng.integers(0, 4))
    tile(17, code_end)
    return rec


def synthetic_batch(seeds) -> dict[str, torch.Tensor]:
    return window_set_from_records([synthetic_record(s, level=1 + s % 4) for s in seeds]).batch(
        np.arange(len(seeds)))


def test_synthetic_records_satisfy_the_data_contract():
    recs = [synthetic_record(s) for s in range(6)]
    ws = window_set_from_records(recs)
    batch = ws.batch(np.arange(len(recs)))
    raw = ws.records(np.arange(len(recs)))
    assert check_batch(batch, raw["bytes"], raw["head_rows"]) == []
    assert bool(batch["cut"].any(dim=1).all())                       # every window has cut rows
    assert bool(instruction_cut(batch["instr_row"], batch["cut"]).any(dim=1).all())


# --------------------------------------------------------------------------- (a) a few steps

def test_a_few_steps_reduce_the_loss_and_reach_every_parameter():
    torch.manual_seed(0)
    model = ViTEncoder(SMALL)
    batch = synthetic_batch(range(4))
    opt = make_optimizer(model, lr=1e-3)

    model.zero_grad(set_to_none=True)
    terms = accumulate_gradients(model, batch, precision="fp32")
    assert all(math.isfinite(float(v)) for v in terms.values())
    assert set(terms) == {"type", "group", "start", "len", "supcon", "total"}
    assert all(float(terms[k]) > 0 for k in ("type", "group", "start", "len", "supcon"))
    # Without a Stage A mask the mask token is unused; every other parameter gets a gradient.
    for name, p in model.named_parameters():
        if name == "embed.mask_token":
            assert p.grad is None
            continue
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name

    results = [train_step(model, opt, batch, lr=1e-3, precision="fp32") for _ in range(8)]
    for res in results:
        assert all(math.isfinite(res[k]) for k in ("type", "group", "start", "len", "supcon", "total",
                                                  "grad_norm"))
        assert res["skipped"] == 0
    after = evaluate_stage_b(model, batch, precision="fp32")
    assert after["total"] < results[0]["total"]
    assert after["total"] < float(terms["total"])


def test_train_step_clips_and_reports_the_preclip_norm():
    torch.manual_seed(0)
    model = ViTEncoder(SMALL)
    batch = synthetic_batch(range(2))
    opt = make_optimizer(model, lr=0.0)
    res = train_step(model, opt, batch, lr=0.0, precision="fp32", clip=1e-3)
    model.zero_grad(set_to_none=True)
    accumulate_gradients(model, batch, precision="fp32")
    norm = torch.linalg.vector_norm(torch.stack(
        [torch.linalg.vector_norm(p.grad) for p in model.parameters() if p.grad is not None]))
    assert res["grad_norm"] == pytest.approx(float(norm), rel=1e-5)
    assert res["grad_norm"] > 1e-3
    assert res["lr"] == 0.0


def test_muon_steps_reduce_the_loss_and_log_both_rates():
    torch.manual_seed(0)
    model = ViTEncoder(SMALL)
    batch = synthetic_batch(range(4))
    opt = make_optimizer(model, lr=1e-3, kind="muon", muon_lr=0.02)
    start = evaluate_stage_b(model, batch, precision="fp32")["total"]
    results = [train_step(model, opt, batch, lr={"adamw": 1e-3, "muon": 0.02}, precision="fp32")
               for _ in range(8)]
    assert all(r["skipped"] == 0 and math.isfinite(r["total"]) for r in results)
    assert results[-1]["lr"] == 1e-3 and results[-1]["lr_muon"] == 0.02
    assert evaluate_stage_b(model, batch, precision="fp32")["total"] < start
    # The logged norm is the pre-clip global norm over all parameters, as with AdamW.
    model.zero_grad(set_to_none=True)
    accumulate_gradients(model, batch, precision="fp32")
    norm = torch.linalg.vector_norm(torch.stack(
        [torch.linalg.vector_norm(p.grad) for p in model.parameters() if p.grad is not None]))
    res = train_step(model, opt, batch, lr={"adamw": 0.0, "muon": 0.0}, precision="fp32")
    assert res["grad_norm"] == pytest.approx(float(norm), rel=1e-5)


def test_bf16_step_is_finite():
    torch.manual_seed(0)
    model = ViTEncoder(SMALL)
    batch = synthetic_batch(range(2))
    res = train_step(model, make_optimizer(model, 1e-3), batch, precision="bf16")
    assert all(math.isfinite(v) for v in res.values())


# --------------------------------------------------------------------------- (b) schedule

def test_lr_schedule():
    peak, warmup, total = 3e-4, 50, 500
    assert lr_at(0, peak, warmup, total) == pytest.approx(peak / warmup)
    assert lr_at(warmup - 1, peak, warmup, total) == pytest.approx(peak)
    assert lr_at(total - 1, peak, warmup, total) == pytest.approx(0.1 * peak)
    assert lr_at(total + 10, peak, warmup, total) == pytest.approx(0.1 * peak)
    mid = warmup - 1 + (total - warmup) // 2
    assert lr_at(mid, peak, warmup, total) == pytest.approx(0.55 * peak, rel=1e-2)
    lrs = [lr_at(s, peak, warmup, total) for s in range(total)]
    assert all(a < b for a, b in zip(lrs[:warmup - 1], lrs[1:warmup]))
    assert all(a >= b for a, b in zip(lrs[warmup - 1:], lrs[warmup:]))
    # No warmup: the cosine starts at the peak on step 0.
    assert lr_at(0, peak, 0, total) == pytest.approx(peak)
    assert lr_at(total - 1, peak, 0, total) == pytest.approx(0.1 * peak)
    with pytest.raises(ValueError):
        lr_at(-1, peak, warmup, total)


# --------------------------------------------------------------------------- (c) accumulation

def _grads(model, batch, accum, term):
    model.zero_grad(set_to_none=True)
    accumulate_gradients(model, batch, accum=accum, precision="fp32", objective=lambda t: t[term])
    return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel())
                      for p in model.parameters()])


def _close(a, b):
    return torch.allclose(a, b, rtol=1e-4, atol=1e-7 * max(1.0, float(a.abs().max())))


@pytest.mark.parametrize("accum", [2, 4])
def test_accumulation_is_exact_for_per_window_means(accum):
    """L_type (all bits) and L_start (all rows) count the same items in every window, so the
    average of micro-batch means is the batch mean: gradients match."""
    torch.manual_seed(0)
    model = ViTEncoder(SMALL)
    batch = synthetic_batch(range(4))
    for term in ("type", "start"):
        assert _close(_grads(model, batch, 1, term), _grads(model, batch, accum, term)), term


def test_accumulation_reweights_count_dependent_terms():
    """L_len, L_group and L_SupCon are means over start rows, instructions and anchors, whose
    counts differ between windows: averaging micro-batch means weights micro-batches equally,
    so the gradient differs from the full batch's. When every micro-batch holds the same counts
    (here: the same two windows twice) they agree again."""
    torch.manual_seed(0)
    model = ViTEncoder(SMALL)
    seeds = [0, 1, 2, 3]
    batch = synthetic_batch(seeds)
    counts = (batch["start"] == 1).sum(1)
    assert len(set(counts.tolist())) > 1                       # windows differ in counts
    for term in ("len", "group", "supcon", "total"):
        assert not _close(_grads(model, batch, 1, term), _grads(model, batch, 4, term)), term
    same = synthetic_batch([0, 1, 0, 1])
    for term in ("type", "group", "start", "len", "supcon", "total"):
        assert _close(_grads(model, same, 1, term), _grads(model, same, 2, term)), term


def test_micro_batches_split_in_order():
    batch = synthetic_batch(range(4))
    parts = micro_batches(batch, 2)
    assert [int(p["level"].shape[0]) for p in parts] == [2, 2]
    assert torch.equal(torch.cat([p["bits"] for p in parts]), batch["bits"])
    with pytest.raises(ValueError):
        micro_batches(batch, 3)


# --------------------------------------------------------------------------- floors

def _simplex(k: int, dim: int) -> torch.Tensor:
    """k unit vectors with pairwise dot -1/(k-1), embedded in ``dim`` dimensions."""
    v = torch.eye(k) - 1.0 / k
    v = torch.nn.functional.normalize(v, dim=1)
    return torch.cat([v, torch.zeros(k, dim - k)], dim=1)


def test_supcon_floor_is_attained_by_a_class_simplex_and_bounds_random_vectors():
    batch = synthetic_batch(range(4))
    model = ViTEncoder(SMALL)
    with torch.no_grad():
        out = stage_b_forward(model, batch)
    ib, ist = out["instr_batch"], out["instr_start"]
    cls = batch["instr_class"][ib, ist]
    z = torch.zeros(len(ib), 128)
    for w in range(4):
        sel = ib == w
        classes = torch.unique(cls[sel])
        vert = _simplex(len(classes), 128)
        z[sel] = vert[torch.searchsorted(classes, cls[sel])]
    args = (ib, ist, batch["instr_class"], batch["instr_row"], batch["cut"])
    floor = supcon_floor(batch)
    assert floor["anchors"] > 0
    assert float(supcon_loss(z, *args)) == pytest.approx(floor["attained"], rel=1e-5)
    assert floor["lower"] <= floor["attained"]
    for seed in range(3):
        rand = torch.nn.functional.normalize(torch.randn(len(ib), 128, generator=torch.Generator().manual_seed(seed)), dim=1)
        assert float(supcon_loss(rand, *args)) >= floor["lower"]
    assert float(supcon_loss(out["instr_embed"], *args)) >= floor["lower"]


def test_group_parts_sum_to_the_loss_and_the_reg_floor_is_attained():
    batch = synthetic_batch(range(4))
    g = torch.randn(4, ROWS, 4, 4, 16, generator=torch.Generator().manual_seed(0))
    parts = group_parts(g, batch)
    total = group_loss(g, batch["field_id"], batch["instr_row"], batch["cut"])
    assert float(sum(parts.values())) == pytest.approx(float(total), rel=1e-5)
    assert all(float(v) > 0 for v in parts.values())
    # Each field's bits on its vertex of a regular simplex with edge 3 centred at 0: pull and
    # push vanish and the regularizer equals the "attained" floor.
    fid = batch["field_id"]
    ir = supcon_instr_row(batch)
    g = torch.zeros_like(g)
    for w in range(4):
        for s in torch.unique(ir[w][ir[w] >= 0]).tolist():
            rows = ir[w] == s
            ids = torch.unique(fid[w][rows][fid[w][rows] >= 0])
            f = len(ids)
            verts = _simplex(f, 16) * (3.0 * math.sqrt((f - 1) / (2 * f)) if f > 1 else 0.0)
            for j, i in enumerate(ids.tolist()):
                mask = rows[:, None, None] & (fid[w] == i)
                g[w][mask] = verts[j]
    parts = group_parts(g, batch)
    floor = group_reg_floor(batch)
    assert float(parts["pull"]) == pytest.approx(0.0, abs=1e-6)
    assert float(parts["push"]) == pytest.approx(0.0, abs=1e-6)
    assert float(parts["reg"]) == pytest.approx(floor["attained"], rel=1e-4)
    assert floor["lower"] <= floor["attained"]


def test_level_counts_cover_every_level():
    spec = importlib.util.spec_from_file_location("train_encoder", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    shares = (0.10, 0.20, 0.20, 0.25, 0.25)
    assert mod.level_counts(64, shares) == [6, 13, 13, 16, 16]
    assert mod.level_counts(5, shares) == [1, 1, 1, 1, 1]
    assert sum(mod.level_counts(4, shares)) == 4
    levels = np.repeat(np.arange(5), 100)
    ix = mod.fixed_batch_indices(levels, 64, shares, seed=0)
    assert np.bincount(levels[ix], minlength=5).tolist() == [6, 13, 13, 16, 16]
    assert len(np.unique(ix)) == 64
    assert np.array_equal(ix, mod.fixed_batch_indices(levels, 64, shares, seed=0))
    assert mod.main(["--stage", "A", "--data", "/nonexistent"]) == 2


# --------------------------------------------------------------------------- (d) real batch

def _real_batch() -> dict[str, torch.Tensor]:
    """8 windows among the last 1,024 records of the last train shard: 4 with a cut instruction,
    4 without."""
    n_shards = len(json.loads((resolve_data_dir() / "dataset.json").read_text())["shards"]["train"])
    ws = load_split(None, "train", shards=[n_shards - 1])
    pool = np.arange(max(0, len(ws) - 1024), len(ws))
    probe = make_batch(ws, pool)
    has_cut = instruction_cut(probe["instr_row"], probe["cut"]).any(dim=1).numpy()
    chosen = np.concatenate([pool[has_cut][:4], pool[~has_cut][:4]])
    assert len(chosen) == 8 and has_cut.sum() >= 4
    return ws.batch(chosen)


@pytest.mark.skipif(not os.environ.get(DATA_ENV), reason=f"${DATA_ENV} not set")
def test_cut_rule_on_a_real_batch():
    batch = _real_batch()
    instr_row, cut = batch["instr_row"].numpy(), batch["cut"].numpy()
    start, length, chunk = batch["start"].numpy(), batch["length"].numpy(), batch["chunk_id"].numpy()
    b, rows = instr_row.shape

    # Slow references: any row of the instruction cut; and, independently, start + length past
    # the end of the start row's chunk.
    ref = np.zeros((b, rows), dtype=bool)
    ref_overrun = np.zeros((b, rows), dtype=bool)
    for w in range(b):
        for r in range(rows):
            if instr_row[w, r] >= 0:
                ref[w, instr_row[w, r]] |= cut[w, r]
            if start[w, r] == 1 and instr_row[w, r] == r:
                chunk_end = r
                while chunk_end < rows and chunk[w, chunk_end] == chunk[w, r]:
                    chunk_end += 1
                ref_overrun[w, r] = r + length[w, r] > chunk_end
    got = instruction_cut(batch["instr_row"], batch["cut"]).numpy()
    assert np.array_equal(got, ref)
    assert np.array_equal(got, ref_overrun)
    assert got.sum() >= 4

    torch.manual_seed(0)
    model = ViTEncoder(ViTConfig(masked_patch_head=False)).eval()
    with torch.no_grad():
        out = stage_b_forward(model, batch)
        full = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=batch["instr_row"])
    uncut_starts = int(((start == 1) & ~ref).sum())
    assert out["instr_embed"].shape[0] == uncut_starts
    assert full["instr_embed"].shape[0] == int((start == 1).sum())
    terms = stage_b_losses(out, batch)
    assert all(math.isfinite(float(v)) for v in terms.values())
    assert float(terms["supcon"]) > 0 and float(terms["group"]) > 0

    # Perturb only predictions that belong to cut instructions or head rows.
    cut_owner = (instr_row >= 0) & np.take_along_axis(ref, np.maximum(instr_row, 0), axis=1)
    touched = torch.from_numpy(cut_owner | (cut & (instr_row < 0)))
    gen = torch.Generator().manual_seed(1)
    pert = dict(full)
    noise_g = torch.randn(full["grouping"].shape, generator=gen) * 5
    pert["grouping"] = torch.where(touched[:, :, None, None, None], full["grouping"] + noise_g, full["grouping"])
    noise_l = torch.randn(full["length"].shape, generator=gen) * 5
    pert["length"] = torch.where(touched[:, :, None], full["length"] + noise_l, full["length"])
    noise_t = torch.randn(full["field_type"].shape, generator=gen) * 5
    pert["field_type"] = torch.where(touched[:, :, None, None, None], full["field_type"] + noise_t,
                                     full["field_type"])
    emb_cut = torch.from_numpy(ref)[full["instr_batch"], full["instr_start"]]
    assert int(emb_cut.sum()) == int(ref.sum())
    rand = torch.nn.functional.normalize(torch.randn(full["instr_embed"].shape, generator=gen), dim=1)
    pert["instr_embed"] = torch.where(emb_cut[:, None], rand, full["instr_embed"])

    base = stage_b_losses(full, batch)
    moved = stage_b_losses(pert, batch)
    for k in ("group", "len", "supcon"):
        assert float(moved[k]) == pytest.approx(float(base[k]), rel=1e-6, abs=1e-7), k
    assert float(base["supcon"]) == pytest.approx(float(terms["supcon"]), rel=1e-5)
    assert float(moved["type"]) != pytest.approx(float(base["type"]), rel=1e-6)   # cut bits still in L_type
