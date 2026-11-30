from types import SimpleNamespace as NS

import pytest
import torch

from vit.optim import Muon, load_optimizer_state, lr_factor, make_optimizers, optimizer_state, set_lr
from vit.model import ViTConfig, ViTEncoder

from .conftest import MAIN, need

SMALL = ViTConfig(rows=16, d=32, blocks=2, heads=2, masked_patch_head=False)


def test_equals_torch_muon_on_plain_matrices():
    torch.manual_seed(0)
    a = torch.randn(32, 16, requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    ours = Muon([a], lr=0.02, weight_decay=0.1, momentum=0.95)
    ref = torch.optim.Muon([b], lr=0.02, weight_decay=0.1, momentum=0.95)
    for _ in range(3):
        g = torch.randn(32, 16)
        a.grad, b.grad = g.clone(), g.clone()
        ours.step()
        ref.step()
    assert torch.allclose(a, b, atol=1e-6)


def test_split_orthogonalises_each_block():
    w = torch.zeros(96, 32, requires_grad=True)
    opt = Muon([{"params": [w], "blocks": 3}], lr=1.0, weight_decay=0.0, momentum=0.0)
    w.grad = torch.randn(96, 32)
    opt.step()
    for block in (-w.detach()).split(32):
        s = torch.linalg.svdvals(block.float())
        assert s.min() > 0.3 and s.max() < 1.5


@pytest.mark.parametrize("name", ["wsd", "cosine"])
def test_schedule_endpoints_and_one_step(name):
    s = NS(name=name, warmup=10, total=100, final_ratio=0.1, decay=10)
    assert lr_factor(0, s) == pytest.approx(0.1) and lr_factor(9, s) == 1.0
    assert lr_factor(99, s) == pytest.approx(0.1)
    if name == "wsd":
        assert lr_factor(89, s) == 1.0 and lr_factor(90, s) < 1.0
    model = ViTEncoder(SMALL)
    opts = make_optimizers(model, 1e-3, 0.02, 0.95, 0.01)
    set_lr(opts, lr_factor(50, s))
    assert opts[0].param_groups[0]["lr"] == pytest.approx(1e-3 * lr_factor(50, s))
    assert opts[1].param_groups[1]["lr"] == pytest.approx(0.02 * lr_factor(50, s))
    before = [p.detach().clone() for p in model.parameters()]
    model(torch.randn(2, 16, 4, 4), heads=("field_type",))["field_type"].sum().backward()
    for opt in opts:
        opt.step()
    assert any(not torch.equal(a, p) for a, p in zip(before, model.parameters()))


def test_stage_b2_optimizer_state_loads():
    path = need(MAIN / "runs/stage-b2/best.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ViTEncoder(ViTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    opts = make_optimizers(model, 6e-4, 0.01, 0.95, 0.01)
    load_optimizer_state(opts, ckpt["optimizer"])
    assert [len(g["params"]) for g in opts[0].param_groups] == [7, 76]
    assert [g["blocks"] for g in opts[1].param_groups] == [3, 1]
    assert opts[1].param_groups[0]["peak"] == 0.01
    state = optimizer_state(opts)
    assert set(state) == {"adamw", "muon"}
