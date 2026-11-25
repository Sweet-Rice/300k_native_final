"""Stage A masking and loss; the five Stage B losses (training.md; model.md "Decisions").

Each Stage B term is checked against a slow loop reference written here from the spec's
formulas, on a hand-built batch with not-code rows, head rows, a cut instruction and
instructions of 1 and 2 rows with one or several fields.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from harness.vit.losses import (
    group_loss, length_loss, span_mask, stage_a_loss, stage_b_losses, start_loss,
    supcon_instr_row, supcon_loss, type_loss,
)
from harness.vit.model import STAGE_A_HEADS, STAGE_B_HEADS, ViTConfig, ViTEncoder

SMALL = ViTConfig(rows=16, d=32, blocks=2, heads=2)
CUT_ROW = 8          # window 0: a 2-row instruction starts here and runs past its chunk end


# ---------------------------------------------------------------------------- batch builder

def _rand(gen, n):
    return int(torch.randint(0, n, (1,), generator=gen))


def make_batch(gen, batch=4, rows=16, cols=4, pbits=4):
    """Hand-built labels. Window 0 has a head row at 0, a cut instruction at CUT_ROW owning one
    row followed by a head row; window 1 starts with a head row; the last window is not code."""
    bits = torch.randint(0, 2, (batch, rows, cols, pbits), generator=gen).float() * 2 - 1
    field_type = torch.full((batch, rows, cols, pbits), 4, dtype=torch.long)
    field_id = torch.full((batch, rows, cols, pbits), -1, dtype=torch.long)
    start = torch.zeros(batch, rows, dtype=torch.long)
    length = torch.zeros(batch, rows, dtype=torch.long)
    instr_class = torch.full((batch, rows), -1, dtype=torch.long)
    instr_row = torch.full((batch, rows), -1, dtype=torch.long)
    cut = torch.zeros(batch, rows, dtype=torch.bool)

    def label_fields(b, rws, nf):
        for r in rws:
            for c in range(cols):
                for k in range(pbits):
                    f = _rand(gen, nf)
                    field_id[b, r, c, k] = f
                    field_type[b, r, c, k] = 0 if f == 0 else 1 + (f % 2)

    def head_row(b, r):
        cut[b, r] = True
        label_fields(b, [r], 3)

    for b in range(batch - 1):
        r = 0
        if b in (0, 1):
            head_row(b, 0)
            r = 1
        n_instr = 0
        while r < rows:
            if b == 0 and r == CUT_ROW:
                start[b, r], length[b, r], instr_class[b, r], instr_row[b, r] = 1, 2, 0, r
                cut[b, r] = True
                label_fields(b, [r], 3)
                head_row(b, r + 1)
                r += 2
                continue
            if _rand(gen, 5) == 0:
                r += 1                               # not-code row
                continue
            n = min(1 + _rand(gen, 2), rows - r)
            if b == 0 and r < CUT_ROW:
                n = min(n, CUT_ROW - r)
            start[b, r], length[b, r] = 1, n
            instr_class[b, r] = _rand(gen, 3)
            instr_row[b, r:r + n] = r
            nf = 1 if n_instr % 4 == 1 else 2 + _rand(gen, 3)        # some single-field ones
            label_fields(b, range(r, r + n), nf)
            n_instr += 1
            r += n
    shifts = torch.arange(pbits)
    patch_value = (((bits > 0).long()) << shifts).sum(-1)
    return {"bits": bits, "patch_value": patch_value, "field_type": field_type,
            "field_id": field_id, "start": start, "length": length, "instr_class": instr_class,
            "instr_row": instr_row, "cut": cut}


def _instructions(batch, b):
    """{start row: (rows, is_cut)} for window b, by plain loops."""
    out = {}
    rows = batch["instr_row"].shape[1]
    for r in range(rows):
        s = int(batch["instr_row"][b, r])
        if s < 0:
            continue
        rs, c = out.get(s, ([], False))
        out[s] = (rs + [r], c or bool(batch["cut"][b, r]))
    return out


# ---------------------------------------------------------------------------- references

def ref_type(logits, labels):
    logits = logits.detach().double()
    total, n = 0.0, 0
    for idx in torch.cartesian_prod(*[torch.arange(s) for s in labels.shape]):
        i = tuple(idx.tolist())
        total += -float(torch.log_softmax(logits[i], -1)[labels[i]])
        n += 1
    return total / n


def ref_start(logits, start):
    total, n = 0.0, 0
    for b in range(start.shape[0]):
        for r in range(start.shape[1]):
            p = 1 / (1 + math.exp(-float(logits[b, r])))
            total += -math.log(p) if start[b, r] == 1 else -math.log(1 - p)
            n += 1
    return total / n


def ref_len(logits, batch):
    total, n = 0.0, 0
    for b in range(logits.shape[0]):
        ins = _instructions(batch, b)
        for r in range(logits.shape[1]):
            if batch["start"][b, r] == 1 and not ins[r][1]:
                ls = torch.log_softmax(logits[b, r].double(), -1)
                total += -float(ls[batch["length"][b, r] - 1])
                n += 1
    return total / n if n else 0.0


def ref_group(g, batch, dv=0.5, dd=1.5, reg=0.001):
    g = g.double()
    losses = []
    for b in range(g.shape[0]):
        for s, (rows, is_cut) in _instructions(batch, b).items():
            if is_cut:
                continue
            fields = {}
            for r in rows:
                for c in range(g.shape[2]):
                    for k in range(g.shape[3]):
                        f = int(batch["field_id"][b, r, c, k])
                        if f >= 0:
                            fields.setdefault(f, []).append(g[b, r, c, k])
            if not fields:
                continue
            mus = {f: torch.stack(v).mean(0) for f, v in fields.items()}
            nf = len(fields)
            pull = sum(sum(max(float((mus[f] - gi).norm()) - dv, 0) ** 2 for gi in v) / len(v)
                       for f, v in fields.items()) / nf
            push = 0.0
            if nf > 1:
                push = sum(max(2 * dd - float((mus[f] - mus[h]).norm()), 0) ** 2
                           for f in mus for h in mus if f != h) / (nf * (nf - 1))
            regt = reg * sum(float(m.norm()) for m in mus.values()) / nf
            losses.append(pull + push + regt)
    return sum(losses) / len(losses) if losses else 0.0


def ref_supcon(z, ib, ist, batch, tau=0.1):
    z = z.double()
    anchors = []
    for b in range(batch["instr_row"].shape[0]):
        ins = _instructions(batch, b)
        kept = [(z[j], int(batch["instr_class"][b, int(ist[j])]))
                for j in range(z.shape[0]) if int(ib[j]) == b and not ins[int(ist[j])][1]]
        for i, (zi, ci) in enumerate(kept):
            pos = [p for p, (_, cp) in enumerate(kept) if p != i and cp == ci]
            if not pos:
                continue
            denom = sum(math.exp(float(zi @ za) / tau) for a, (za, _) in enumerate(kept) if a != i)
            anchors.append(-sum(float(zi @ kept[p][0]) / tau - math.log(denom) for p in pos) / len(pos))
    return sum(anchors) / len(anchors) if anchors else 0.0


def _model_out(seed=0, batch_seed=1, model=None):
    torch.manual_seed(seed)
    model = model or ViTEncoder(SMALL)
    batch = make_batch(torch.Generator().manual_seed(batch_seed))
    out = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=supcon_instr_row(batch))
    return model, batch, out


# ---------------------------------------------------------------------------- masking

@pytest.mark.parametrize("rows,cols", [(512, 4), (16, 4), (64, 2)])
def test_span_mask_ratio_and_spans(rows, cols):
    gen = torch.Generator().manual_seed(0)
    b = 64
    mask, spans = span_mask(b, rows, cols, gen, return_spans=True)
    assert mask.shape == (b, rows, cols) and mask.dtype == torch.bool
    target = round(0.15 * rows * cols)
    counts = mask.flatten(1).sum(1)
    assert (counts >= target).all() and (counts <= target + 2 * cols - 1).all()
    n_row = n_run = 0
    for w in range(b):
        union = torch.zeros(rows, cols, dtype=torch.bool)
        used = spans["used"][w].nonzero().flatten().tolist()
        for k in used:
            r, c, ln = (int(spans[x][w, k]) for x in ("row", "col", "length"))
            if spans["kind"][w, k]:
                n_row += 1
                assert c == 0 and ln == 2 * cols and 0 <= r <= rows - 2
                assert mask[w, r:r + 2].all()                       # whole rows
                union[r:r + 2] = True
            else:
                n_run += 1
                assert 1 <= ln <= min(4, cols) and 0 <= c and c + ln <= cols and 0 <= r < rows
                union[r, c:c + ln] = True
        assert torch.equal(union, mask[w])
        # The last used span is the one that reached the target.
        before = torch.zeros(rows, cols, dtype=torch.bool)
        for k in used[:-1]:
            r, c, ln = (int(spans[x][w, k]) for x in ("row", "col", "length"))
            if spans["kind"][w, k]:
                before[r:r + 2] = True
            else:
                before[r, c:c + ln] = True
        assert before.sum() < target
    assert 0.4 < n_row / (n_row + n_run) < 0.6


def test_span_mask_deterministic():
    a = span_mask(8, 512, 4, torch.Generator().manual_seed(5))
    b = span_mask(8, 512, 4, torch.Generator().manual_seed(5))
    c = span_mask(8, 512, 4, torch.Generator().manual_seed(6))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_span_mask_other_ratio():
    mask = span_mask(16, 512, 4, torch.Generator().manual_seed(0), ratio=0.5)
    counts = mask.flatten(1).sum(1)
    assert (counts >= 1024).all() and (counts <= 1031).all()


# ---------------------------------------------------------------------------- Stage A loss

def test_stage_a_loss_masked_only_and_chance():
    gen = torch.Generator().manual_seed(0)
    b, rows, cols = 2, 16, 4
    pv = torch.randint(0, 16, (b, rows, cols), generator=gen)
    mask = span_mask(b, rows, cols, gen)
    logits = torch.randn(b, rows * cols, 16, generator=gen)
    out = stage_a_loss(logits, pv, mask)
    flat = mask.flatten(1)
    want = sum(-float(torch.log_softmax(logits[w, t], -1)[pv.flatten(1)[w, t]])
               for w in range(b) for t in range(rows * cols) if flat[w, t]) / int(flat.sum())
    assert out["loss"].item() == pytest.approx(want, rel=1e-5)
    assert int(out["masked"]) == int(flat.sum())
    changed = logits.clone()
    changed[~flat] = torch.randn(int((~flat).sum()), 16, generator=gen) * 10
    assert torch.equal(stage_a_loss(changed, pv, mask)["loss"], out["loss"])
    assert stage_a_loss(torch.zeros_like(logits), pv, mask)["loss"].item() == pytest.approx(math.log(16))


def test_stage_a_accuracy_by_field_type():
    pv = torch.tensor([[[0b1010, 0b0001]]])                 # 1 window, 1 row, 2 patches
    mask = torch.tensor([[[True, False]]])
    logits = torch.zeros(1, 2, 16)
    logits[0, 0, 0b1011] = 5.0                              # bit 0 wrong, bits 1-3 right
    logits[0, 1, 0b0000] = 5.0                              # unmasked: ignored
    ft = torch.tensor([[[[0, 0, 2, 1], [4, 4, 4, 4]]]])
    out = stage_a_loss(logits, pv, mask, ft)
    assert out["acc"].item() == 0.0
    assert out["bit_count"].tolist() == [2, 1, 1, 0, 0]
    assert out["bit_correct"].tolist() == [1, 1, 1, 0, 0]
    acc = out["acc_by_type"]
    assert acc[:3].tolist() == [0.5, 1.0, 1.0] and torch.isnan(acc[3:]).all()


def test_stage_a_masked_patch_bits_do_not_change_logits():
    torch.manual_seed(0)
    model = ViTEncoder(SMALL).eval()
    gen = torch.Generator().manual_seed(3)
    batch = make_batch(gen)
    mask = span_mask(4, SMALL.rows, SMALL.cols, gen)
    flipped = batch["bits"].clone()
    flipped[mask] = -flipped[mask]
    with torch.no_grad():
        a = model(batch["bits"], mask, heads=STAGE_A_HEADS)["masked_patch"]
        b = model(flipped, mask, heads=STAGE_A_HEADS)["masked_patch"]
    assert torch.equal(a, b)
    pv_flipped = (((flipped > 0).long()) << torch.arange(4)).sum(-1)
    la = stage_a_loss(a, batch["patch_value"], mask)["loss"]
    assert torch.isfinite(la)
    assert not torch.equal(pv_flipped[mask], batch["patch_value"][mask])


# ---------------------------------------------------------------------------- Stage B terms

def test_batch_builder_shape():
    batch = make_batch(torch.Generator().manual_seed(1))
    ins0 = _instructions(batch, 0)
    assert ins0[CUT_ROW] == ([CUT_ROW], True)
    assert batch["cut"][0, 0] and batch["cut"][0, CUT_ROW + 1] and batch["instr_row"][0, 0] == -1
    assert (batch["field_type"][-1] == 4).all()
    lens = {len(r) for b in range(3) for r, _ in _instructions(batch, b).values()}
    assert {1, 2} <= lens
    nfields = {len({int(f) for r in rs for f in batch["field_id"][b, r].flatten()})
               for b in range(3) for rs, c in _instructions(batch, b).values() if not c}
    assert 1 in nfields and max(nfields) >= 3


def test_terms_match_reference():
    _, batch, out = _model_out()
    out = {k: v.detach() for k, v in out.items()}
    terms = stage_b_losses(out, batch)
    assert terms["type"].item() == pytest.approx(ref_type(out["field_type"], batch["field_type"]), rel=1e-5)
    assert terms["start"].item() == pytest.approx(ref_start(out["start"], batch["start"]), rel=1e-5)
    assert terms["len"].item() == pytest.approx(ref_len(out["length"], batch), rel=1e-5)
    assert terms["group"].item() == pytest.approx(ref_group(out["grouping"], batch), rel=1e-5)
    sc = ref_supcon(out["instr_embed"], out["instr_batch"], out["instr_start"], batch)
    assert sc > 0
    assert terms["supcon"].item() == pytest.approx(sc, rel=1e-5)
    total = sum(terms[k] for k in ("type", "group", "start", "len")) + 0.5 * terms["supcon"]
    assert terms["total"].item() == pytest.approx(total.item(), rel=1e-6)


def test_group_reference_on_random_vectors_with_tight_margins():
    # Larger random vectors so pull and push hinges are active and inactive in a mix.
    batch = make_batch(torch.Generator().manual_seed(4))
    g = torch.randn(4, 16, 4, 4, 16, generator=torch.Generator().manual_seed(0)) * 0.4
    got = group_loss(g, batch["field_id"], batch["instr_row"], batch["cut"])
    assert got.item() == pytest.approx(ref_group(g, batch), rel=1e-5)
    got = group_loss(g, batch["field_id"], batch["instr_row"], batch["cut"], 0.2, 0.3, 0.01)
    assert got.item() == pytest.approx(ref_group(g, batch, 0.2, 0.3, 0.01), rel=1e-5)


def test_supcon_uses_full_or_masked_instr_row_alike():
    model, batch, out = _model_out()
    full = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=batch["instr_row"])
    assert full["instr_embed"].shape[0] == out["instr_embed"].shape[0] + 1     # the cut one
    a = supcon_loss(out["instr_embed"], out["instr_batch"], out["instr_start"],
                    batch["instr_class"], batch["instr_row"], batch["cut"])
    b = supcon_loss(full["instr_embed"], full["instr_batch"], full["instr_start"],
                    batch["instr_class"], batch["instr_row"], batch["cut"])
    assert a.item() == pytest.approx(b.item(), rel=1e-6)


def test_cut_rule():
    model, batch, _ = _model_out()
    with torch.no_grad():
        out = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=batch["instr_row"])
    base = stage_b_losses(out, batch)
    gen = torch.Generator().manual_seed(9)
    changed = dict(out)
    for k in ("field_type", "grouping", "start", "length"):
        v = out[k].clone()
        v[0, CUT_ROW] = torch.randn(v[0, CUT_ROW].shape, generator=gen) * 3
        changed[k] = v
    z = out["instr_embed"].clone()
    j = int(((out["instr_batch"] == 0) & (out["instr_start"] == CUT_ROW)).nonzero())
    z[j] = F.normalize(torch.randn(z.shape[1], generator=gen), dim=0)
    changed["instr_embed"] = z
    new = stage_b_losses(changed, batch)
    assert new["type"] != base["type"] and new["start"] != base["start"]
    for k in ("group", "len", "supcon"):
        assert torch.equal(new[k], base[k]), k


def test_group_zero_when_separated_and_positive_when_collapsed():
    batch = make_batch(torch.Generator().manual_seed(2))
    gen = torch.Generator().manual_seed(0)
    fid = batch["field_id"].clamp_min(0)
    centers = 3.0 * F.one_hot(fid, 16).float()                       # fields >= 4.2 apart
    noise = torch.randn(centers.shape, generator=gen)
    noise = 0.2 * noise / noise.norm(dim=-1, keepdim=True)            # within 0.4 of the mean
    g = centers + noise
    reg_only = ref_group(g, batch, dv=0.5, dd=1.5, reg=0.001)
    got = group_loss(g, batch["field_id"], batch["instr_row"], batch["cut"])
    assert got.item() == pytest.approx(reg_only, rel=1e-5)
    assert got.item() == pytest.approx(
        ref_group(g, batch, reg=0.0) + reg_only, rel=1e-5)
    assert ref_group(g, batch, reg=0.0) == 0.0
    assert group_loss(g, batch["field_id"], batch["instr_row"], batch["cut"], reg=0.0).item() == 0.0
    collapsed = torch.where((fid == 2)[..., None], 3.0 * F.one_hot(torch.ones_like(fid), 16).float(), centers)
    hit = group_loss(collapsed, batch["field_id"], batch["instr_row"], batch["cut"], reg=0.0)
    assert hit.item() > 0.1
    assert hit.item() == pytest.approx(ref_group(collapsed, batch, reg=0.0), rel=1e-5)


def test_group_single_field_has_no_push():
    rows = 2
    g = torch.zeros(1, rows, 4, 4, 16)
    g[0, 0, :, :, 0] = torch.linspace(-1, 1, 16).view(4, 4)            # one field, spread out
    fid = torch.full((1, rows, 4, 4), -1)
    fid[0, 0] = 0
    instr_row = torch.tensor([[0, -1]])
    cut = torch.zeros(1, rows, dtype=torch.bool)
    d = torch.linspace(-1, 1, 16).abs()
    want = ((d - 0.5).clamp_min(0) ** 2).mean().item()                 # mean is 0: pull only
    got = group_loss(g, fid, instr_row, cut)
    assert got.item() == pytest.approx(want, rel=1e-5)


def test_supcon_windows_do_not_mix():
    gen = torch.Generator().manual_seed(0)
    rows = 8
    instr_row = torch.arange(rows).expand(2, rows).clone()
    cut = torch.zeros(2, rows, dtype=torch.bool)
    ib = torch.arange(2).repeat_interleave(rows)
    ist = torch.arange(rows).repeat(2)
    z = F.normalize(torch.randn(2 * rows, 16, generator=gen), dim=-1)
    # Each class once per window, same classes in both: no anchors anywhere.
    cls = torch.arange(rows).expand(2, rows).clone()
    zero = supcon_loss(z, ib, ist, cls, instr_row, cut)
    assert zero.item() == 0.0
    # Pairs of classes inside each window.
    cls = (torch.arange(rows) // 2).expand(2, rows).clone()
    cls[1, 0] = 99                                                       # no positive: not an anchor
    full = supcon_loss(z, ib, ist, cls, instr_row, cut)
    w0 = supcon_loss(z[:rows], ib[:rows], ist[:rows], cls[:1], instr_row[:1], cut[:1])
    w1 = supcon_loss(z[rows:], ib[:rows], ist[:rows], cls[1:], instr_row[1:], cut[1:])
    n0, n1 = rows, rows - 2                                              # anchors per window
    assert full.item() == pytest.approx((n0 * w0 + n1 * w1).item() / (n0 + n1), rel=1e-6)
    shuffled = z.clone()
    shuffled[rows:] = shuffled[rows:][torch.randperm(rows, generator=gen)]
    w1s = supcon_loss(shuffled[rows:], ib[:rows], ist[:rows], cls[1:], instr_row[1:], cut[1:])
    full_s = supcon_loss(shuffled, ib, ist, cls, instr_row, cut)
    assert full_s.item() == pytest.approx((n0 * w0 + n1 * w1s).item() / (n0 + n1), rel=1e-6)
    batch = {"instr_row": instr_row, "cut": cut, "instr_class": cls}
    assert full.item() == pytest.approx(ref_supcon(z, ib, ist, batch), rel=1e-6)


def test_empty_sets_give_finite_zero():
    torch.manual_seed(0)
    model = ViTEncoder(SMALL)
    gen = torch.Generator().manual_seed(0)
    batch = make_batch(gen, batch=1)                                     # the one window is not code
    assert (batch["instr_row"] == -1).all()
    out = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=supcon_instr_row(batch))
    terms = stage_b_losses(out, batch)
    for k in ("group", "len", "supcon"):
        assert terms[k].item() == 0.0 and terms[k].dtype == torch.float32, k
    assert torch.isfinite(terms["total"])
    terms["total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # Code but no positives: SupCon is zero, others are not.
    batch = make_batch(torch.Generator().manual_seed(1))
    batch["instr_class"] = torch.where(batch["start"] == 1, torch.arange(16).expand(4, 16),
                                       batch["instr_class"])
    out = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=supcon_instr_row(batch))
    terms = stage_b_losses(out, batch)
    assert terms["supcon"].item() == 0.0 and terms["group"].item() > 0
    terms["total"].backward()
    # Nothing masked in Stage A.
    logits = torch.randn(1, 64, 16, requires_grad=True)
    sa = stage_a_loss(logits, torch.zeros(1, 16, 4, dtype=torch.long),
                      torch.zeros(1, 16, 4, dtype=torch.bool))
    assert sa["loss"].item() == 0.0
    sa["loss"].backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize("autocast", [False, True])
def test_gradients_finite(autocast):
    torch.manual_seed(0)
    model = ViTEncoder(SMALL)
    batch = make_batch(torch.Generator().manual_seed(1))
    mask = span_mask(4, SMALL.rows, SMALL.cols, torch.Generator().manual_seed(0))
    ctx = torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast)
    with ctx:
        out = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=supcon_instr_row(batch))
        terms = stage_b_losses(out, batch)
        ref = stage_b_losses({k: v.float() if v.is_floating_point() else v for k, v in out.items()}, batch)
    for k, v in terms.items():
        assert v.dtype == torch.float32 and torch.isfinite(v), k
        assert v.item() == pytest.approx(ref[k].item(), rel=1e-6), k
    if autocast:
        assert out["field_type"].dtype == torch.bfloat16
        # The loss is the same as computing it on the bf16 outputs outside autocast.
        outside = stage_b_losses(out, batch)
        for k in terms:
            assert terms[k].item() == pytest.approx(outside[k].item(), rel=1e-6), k
    terms["total"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in (model.grouping_head.weight.grad, model.instr_head[0].weight.grad))
    model.zero_grad()
    with ctx:
        logits = model(batch["bits"], mask, heads=STAGE_A_HEADS)["masked_patch"]
        la = stage_a_loss(logits, batch["patch_value"], mask)["loss"]
    assert la.dtype == torch.float32 and torch.isfinite(la)
    la.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_single_bit_field_gradient_finite():
    # A one-bit field sits exactly on its mean, where |mu - g| has no derivative.
    g = torch.randn(1, 1, 4, 4, 16, requires_grad=True)
    fid = torch.arange(16).view(1, 1, 4, 4)
    loss = group_loss(g, fid, torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(g.grad).all()


def test_individual_functions_agree_with_total():
    _, batch, out = _model_out()
    t = stage_b_losses(out, batch)
    assert torch.equal(t["type"], type_loss(out["field_type"], batch["field_type"]))
    assert torch.equal(t["start"], start_loss(out["start"], batch["start"]))
    assert torch.equal(t["len"], length_loss(out["length"], batch["start"], batch["length"],
                                             batch["instr_row"], batch["cut"]))
