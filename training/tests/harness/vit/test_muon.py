"""Muon: equality with torch.optim.Muon, per-third orthogonalisation of the stacked attention
in-projection, the Newton-Schulz output's singular values, the Muon / AdamW parameter split,
and the two-group learning-rate schedule (CPU)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import torch

from harness.vit.model import ViTConfig, ViTEncoder, param_groups
from harness.vit.muon import Muon, newton_schulz
from harness.vit.train import MuonAdamW, lr_at, make_optimizer, muon_params, set_lr

SMALL = dict(rows=32, d=32, blocks=2, heads=2)
SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "train_encoder.py"


def _run(opt_cls, shapes, steps, grads_seed=1, **kw):
    """Parameters of ``shapes`` (seed 0) after ``steps`` steps with random gradients."""
    gen = torch.Generator().manual_seed(0)
    params = [torch.randn(s, generator=gen).requires_grad_() for s in shapes]
    opt = opt_cls(params, **kw)
    gen = torch.Generator().manual_seed(grads_seed)
    for _ in range(steps):
        for p in params:
            p.grad = torch.randn(p.shape, generator=gen)
        opt.step()
    return params


@pytest.mark.parametrize("adjust", ["original", "match_rms_adamw"])
@pytest.mark.parametrize("nesterov", [True, False])
def test_equals_torch_muon_on_plain_matrices(adjust, nesterov):
    shapes = [(64, 32), (32, 64), (48, 48), (96, 32)]
    kw = dict(lr=0.02, weight_decay=0.1, momentum=0.9, nesterov=nesterov)
    ref = _run(torch.optim.Muon, shapes, 4, adjust_lr_fn=adjust, **kw)
    got = _run(Muon, shapes, 4, adjust_lr=adjust, **kw)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)
    # Default settings agree too.
    ref = _run(torch.optim.Muon, shapes, 3)
    got = _run(Muon, shapes, 3)
    assert all(torch.equal(a, b) for a, b in zip(ref, got))


@pytest.mark.parametrize("adjust", ["original", "match_rms_adamw"])
def test_split_orthogonalises_each_third_as_its_own_matrix(adjust):
    d = 32
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(3 * d, d, generator=gen)
    stacked = w.clone().requires_grad_()
    whole = w.clone().requires_grad_()
    thirds = [w[i * d:(i + 1) * d].clone().requires_grad_() for i in range(3)]
    kw = dict(lr=0.02, weight_decay=0.1, momentum=0.95)
    split_opt = Muon([stacked], blocks=3, adjust_lr=adjust, **kw)
    whole_opt = Muon([whole], blocks=1, adjust_lr=adjust, **kw)
    ref_split = torch.optim.Muon(thirds, adjust_lr_fn=adjust, **kw)
    ref_whole_p = w.clone().requires_grad_()
    ref_whole = torch.optim.Muon([ref_whole_p], adjust_lr_fn=adjust, **kw)
    for _ in range(3):
        g = torch.randn(3 * d, d, generator=gen)
        stacked.grad, whole.grad, ref_whole_p.grad = g.clone(), g.clone(), g.clone()
        for i, p in enumerate(thirds):
            p.grad = g[i * d:(i + 1) * d].clone()
        for opt in (split_opt, whole_opt, ref_split, ref_whole):
            opt.step()
    assert torch.equal(stacked, torch.cat(thirds))
    assert torch.equal(whole, ref_whole_p)
    assert not torch.allclose(stacked, whole, atol=1e-4)


def _conditioned(rows, cols, seed):
    """A random matrix with singular values spread over [0.2, 1]."""
    gen = torch.Generator().manual_seed(seed)
    k = min(rows, cols)
    u, _ = torch.linalg.qr(torch.randn(rows, k, generator=gen))
    v, _ = torch.linalg.qr(torch.randn(cols, k, generator=gen))
    s = torch.linspace(0.2, 1.0, k)
    return (u * s) @ v.T


@pytest.mark.parametrize("shape", [(64, 64), (128, 32), (32, 128)])
def test_update_singular_values_are_in_the_documented_range(shape):
    """The Newton-Schulz docstring: U S' V^T with S' roughly Uniform(0.5, 1.5). With momentum 0
    and no decay the step is -lr' NS(g); its singular values over lr' must lie in that range."""
    g = _conditioned(*shape, seed=0)
    p = torch.zeros(shape, requires_grad=True)
    p.grad = g.clone()
    Muon([p], lr=1.0, weight_decay=0.0, momentum=0.0).step()
    lr_adj = max(1.0, shape[0] / shape[1]) ** 0.5
    s = torch.linalg.svdvals(-p.detach().double() / lr_adj)
    assert float(s.min()) > 0.5 and float(s.max()) < 1.5
    # Per block when split: a 3d x d matrix of three conditioned thirds.
    d = 32
    g = torch.cat([_conditioned(d, d, seed=i) for i in range(3)])
    p = torch.zeros(3 * d, d, requires_grad=True)
    p.grad = g
    Muon([p], lr=1.0, weight_decay=0.0, momentum=0.0, blocks=3).step()
    for i in range(3):
        s = torch.linalg.svdvals(-p.detach()[i * d:(i + 1) * d].double())
        assert float(s.min()) > 0.5 and float(s.max()) < 1.5


def test_newton_schulz_dtype():
    g = _conditioned(128, 32, seed=3)
    lo = newton_schulz(g)
    hi = newton_schulz(g, dtype=torch.float32)
    assert lo.dtype == torch.bfloat16 and hi.dtype == torch.float32
    cos = float((lo.float() * hi).sum() / (lo.float().norm() * hi.norm()))
    assert cos > 0.999
    # A float32 run does not write into the momentum buffer (no in-place normalisation).
    p = torch.zeros(64, 32, requires_grad=True)
    opt = Muon([p], nesterov=False, ns_dtype=torch.float32)
    p.grad = torch.randn(64, 32)
    opt.step()
    assert torch.allclose(opt.state[p]["momentum_buffer"], 0.05 * p.grad)


def test_muon_rejects_bad_parameters():
    with pytest.raises(ValueError):
        Muon([torch.zeros(4, requires_grad=True)])
    with pytest.raises(ValueError):
        Muon([torch.zeros(8, 4, requires_grad=True)], blocks=3)
    with pytest.raises(ValueError):
        Muon([torch.zeros(8, 4, requires_grad=True)], adjust_lr="nope")


# --------------------------------------------------------------------------- split, schedule

@pytest.mark.parametrize("head", [True, False])
@pytest.mark.parametrize("qkv", ["split", "stacked"])
def test_parameter_split_is_a_partition(head, qkv):
    model = ViTEncoder(ViTConfig(masked_patch_head=head, **SMALL))
    model.embed.row.weight.requires_grad_(False)              # frozen parameters are left out
    opt = make_optimizer(model, 1e-3, kind="muon", muon_qkv=qkv)
    assert isinstance(opt, MuonAdamW)
    seen = [id(p) for g in opt.param_groups for p in g["params"]]
    trainable = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(seen) == len(set(seen)) and set(seen) == set(trainable)

    muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]}
    names = {id(p): n for n, p in model.named_parameters()}
    want = set()
    for i in range(SMALL["blocks"]):
        for suffix in ("self_attn.in_proj_weight", "self_attn.out_proj.weight",
                       "linear1.weight", "linear2.weight"):
            want.add(f"encoder.layers.{i}.{suffix}")
    assert {names[i] for i in muon_ids} == want
    qkv_group, other_group = opt.muon.param_groups
    assert qkv_group["blocks"] == (3 if qkv == "split" else 1) and other_group["blocks"] == 1
    assert all(names[id(p)].endswith("in_proj_weight") for p in qkv_group["params"])

    # AdamW keeps param_groups' weight decay for everything it holds.
    decay = {id(p): g["weight_decay"] for g in param_groups(model, 0.01) for p in g["params"]}
    for g in opt.adamw.param_groups:
        for p in g["params"]:
            assert g["weight_decay"] == decay[id(p)]
    assert opt.adamw.defaults["betas"] == (0.9, 0.98) and opt.adamw.defaults["eps"] == 1e-6
    assert muon_params(model)[0] == [layer.self_attn.in_proj_weight for layer in model.encoder.layers]


def test_adamw_kind_is_unchanged():
    model = ViTEncoder(ViTConfig(**SMALL))
    opt = make_optimizer(model, 1e-3)
    assert type(opt) is torch.optim.AdamW
    ref = param_groups(model, 0.01)
    assert [[id(p) for p in g["params"]] for g in opt.param_groups] == \
        [[id(p) for p in g["params"]] for g in ref]
    with pytest.raises(ValueError):
        make_optimizer(model, 1e-3, kind="sgd")


def test_schedule_sets_both_groups():
    model = ViTEncoder(ViTConfig(**SMALL))
    opt = make_optimizer(model, 5e-4, kind="muon", muon_lr=0.02)
    for step in (0, 3, 9, 50, 99):
        lrs = {"adamw": lr_at(step, 5e-4, 10, 100), "muon": lr_at(step, 0.02, 10, 100)}
        set_lr(opt, lrs)
        assert all(g["lr"] == lrs["adamw"] for g in opt.adamw.param_groups)
        assert all(g["lr"] == lrs["muon"] for g in opt.muon.param_groups)
        assert opt.lrs() == lrs
        assert lrs["muon"] / lrs["adamw"] == pytest.approx(0.02 / 5e-4)
    with pytest.raises(TypeError):
        set_lr(opt, 1e-3)


def test_state_dict_round_trip():
    torch.manual_seed(0)
    model = ViTEncoder(ViTConfig(**SMALL))
    opt = make_optimizer(model, 1e-3, kind="muon")
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    state = opt.state_dict()
    assert set(state) == {"adamw", "muon"}
    other = make_optimizer(model, 1e-3, kind="muon")
    other.load_state_dict(state)
    for a, b in zip(opt.muon.param_groups[0]["params"], other.muon.param_groups[0]["params"]):
        assert torch.equal(opt.muon.state[a]["momentum_buffer"], other.muon.state[b]["momentum_buffer"])
    with pytest.raises(ValueError):
        other.load_state_dict(state["adamw"])


# --------------------------------------------------------------------------- real checkpoint

CKPT_ENV = "AD_STAGE_A_CHECKPOINT"


@pytest.mark.skipif(not os.environ.get(CKPT_ENV), reason=f"${CKPT_ENV} not set")
def test_a_real_adamw_checkpoint_loads_into_a_fresh_adamw_optimizer():
    """$AD_STAGE_A_CHECKPOINT: a Stage A step checkpoint written before Muon existed (use a copy
    of a running run's file)."""
    ckpt = torch.load(os.environ[CKPT_ENV], map_location="cpu", weights_only=False)
    assert "optimizer_kind" not in ckpt
    model = ViTEncoder(ViTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    opt = make_optimizer(model, ckpt["args"]["lr"])
    opt.load_state_dict(ckpt["optimizer"])
    assert type(opt) is torch.optim.AdamW
    # Stage A trains the embedding, the encoder and the masked-patch head; the Stage B heads
    # get no gradient and so no AdamW state.
    names = {id(p): n for n, p in model.named_parameters()}
    with_state = set()
    for g in opt.param_groups:
        for p in g["params"]:
            if p in opt.state:
                assert opt.state[p]["exp_avg"].shape == p.shape
                with_state.add(names[id(p)])
    assert with_state == {n for n in names.values()
                          if n.startswith(("embed.", "encoder.", "masked_patch_head."))}
    spec = importlib.util.spec_from_file_location("train_encoder_muon", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.parse_args(["--stage", "A", "--data", ckpt["args"]["data"], "--device", "cpu",
                           "--batch", str(ckpt["args"]["batch"])])
    assert all(ckpt["args"][k] == getattr(args, k) for k in mod.RESUME_FIXED)
    mod.check_resume_optimizer(ckpt, "ckpt", args)                   # accepted
    args.optimizer = "muon"
    with pytest.raises(mod.UsageError):
        mod.check_resume_optimizer(ckpt, "ckpt", args)
