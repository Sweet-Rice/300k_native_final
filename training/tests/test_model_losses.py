import numpy as np
import torch

from vit.data.compact import STAGE_B_KEYS
from vit.data.loading import monitor_windows
from vit.losses import span_mask, stage_a_loss, stage_b_losses, supcon_instr_row
from vit.model import STAGE_A_HEADS, STAGE_B_HEADS, ViTConfig, ViTEncoder

from .conftest import DATA, need

SMALL = ViTConfig(rows=16, d=32, blocks=2, heads=2)


def test_forward_shapes_and_heads_on_request():
    model = ViTEncoder(SMALL)
    bits = torch.randint(0, 2, (3, 16, 4, 4)).float() * 2 - 1
    instr_row = torch.tensor([[0, 0, 2, -1] * 4] * 3)
    out = model(bits, heads=STAGE_B_HEADS, instr_row=instr_row)
    assert out["field_type"].shape == (3, 16, 4, 4, 5)
    assert out["grouping"].shape == (3, 16, 4, 4, 16)
    assert out["start"].shape == (3, 16) and out["length"].shape == (3, 16, 4)
    assert out["instr_embed"].shape == (6, 128)
    assert torch.allclose(out["instr_embed"].norm(dim=-1), torch.ones(6))
    assert set(model(bits)) == {"hidden"}
    assert model(bits, heads=STAGE_A_HEADS)["masked_patch"].shape == (3, 64, 16)


def test_span_mask_ratio():
    mask = span_mask(8, 512, 4, torch.Generator().manual_seed(0))
    per_window = mask.sum((1, 2))
    assert (per_window >= round(0.15 * 2048)).all() and (per_window < 0.17 * 2048).all()


def test_stage_a_loss_finite_and_empty():
    logits = torch.randn(2, 64, 16, requires_grad=True)
    pv = torch.randint(0, 16, (2, 16, 4))
    mask = span_mask(2, 16, 4, torch.Generator().manual_seed(1))
    res = stage_a_loss(logits, pv, mask)
    res["loss"].backward()
    assert torch.isfinite(res["loss"]) and 0 <= res["acc"] <= 1
    assert stage_a_loss(logits, pv, torch.zeros_like(mask))["loss"] == 0


def test_stage_b_losses_on_real_windows():
    sets = monitor_windows(need(DATA / "eval"), "heldout_both", STAGE_B_KEYS, per_level=4)
    batch = sets[3].batch(np.arange(4))
    torch.manual_seed(0)
    model = ViTEncoder(ViTConfig(masked_patch_head=False, d=32, blocks=1, heads=2))
    out = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=supcon_instr_row(batch))
    terms = stage_b_losses(out, batch)
    terms["total"].backward()
    assert all(torch.isfinite(v) for v in terms.values())
    assert torch.isclose(terms["total"], terms["type"] + terms["group"] + terms["start"] + terms["len"]
                         + 0.5 * terms["supcon"])
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
