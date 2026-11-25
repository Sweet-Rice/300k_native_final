"""Attention implementations and compilation: "mha", "sdpa" and "flex" compute the same outputs
and gradients from the same parameters, share one state dict, and the training script runs and
resumes with --attention / --compile without either leaking into checkpoints. CPU, fp32;
the compiled flex path runs on the GPU only (skipped without one)."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from harness.vit.data import monitor_windows
from harness.vit.model import ALL_HEADS, ATTENTION, ViTConfig, ViTEncoder
from harness.vit.train import build_monitor, checkpoint_path, evaluate_stage_a, make_optimizer

from .test_stage_a import COMMON, ROWS, TINY, _args, _log, _run, _script, dataset  # noqa: F401

CFG = ViTConfig(rows=16, d=32, blocks=2, heads=2)


def _inputs(cfg, batch, seed=1):
    gen = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 2, (batch, cfg.rows, cfg.cols, cfg.patch_bits), generator=gen).float() * 2 - 1
    mask = torch.rand(batch, cfg.rows, cfg.cols, generator=gen) < 0.15
    instr_row = torch.full((batch, cfg.rows), -1, dtype=torch.long)
    instr_row[:, 0:2] = 0
    instr_row[:, 2] = 2
    instr_row[:, 4:8] = 4
    return bits, mask, instr_row


def _forward_backward(model, bits, mask, instr_row):
    model.zero_grad(set_to_none=True)
    out = model(bits, mask, heads=ALL_HEADS, instr_row=instr_row)
    loss = sum(v.pow(2).mean() for v in out.values() if v.is_floating_point())
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return out, grads


def _copy(model, attention):
    other = ViTEncoder(model.cfg, attention=attention)
    other.load_state_dict(model.state_dict())
    return other


@pytest.mark.parametrize("attention", ["sdpa", "flex"])
def test_attention_modes_match_mha_outputs_and_gradients(attention):
    torch.manual_seed(0)
    ref_model = ViTEncoder(CFG)
    bits, mask, instr_row = _inputs(CFG, 3)
    ref, ref_grads = _forward_backward(ref_model, bits, mask, instr_row)
    out, grads = _forward_backward(_copy(ref_model, attention), bits, mask, instr_row)
    assert out.keys() == ref.keys()
    for k in ref:
        if ref[k].is_floating_point():
            torch.testing.assert_close(out[k], ref[k], rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(out[k], ref[k])
    assert grads.keys() == ref_grads.keys()
    for n in ref_grads:
        torch.testing.assert_close(grads[n], ref_grads[n], rtol=1e-4, atol=1e-6)
    # Evaluation mode without gradients (mha takes nn.TransformerEncoder's fast path there).
    ref_model.eval()
    model = _copy(ref_model, attention).eval()
    with torch.no_grad():
        torch.testing.assert_close(model(bits, mask)["hidden"], ref_model(bits, mask)["hidden"],
                                   rtol=1e-5, atol=1e-5)


def test_state_dict_is_the_same_in_every_mode():
    torch.manual_seed(0)
    models = {a: ViTEncoder(CFG, attention=a) for a in ATTENTION}
    shapes = {a: {k: v.shape for k, v in m.state_dict().items()} for a, m in models.items()}
    assert shapes["mha"] == shapes["sdpa"] == shapes["flex"]
    for a, m in models.items():
        m.load_state_dict(models["mha"].state_dict())        # strict
        assert m.cfg == CFG and dataclasses.asdict(m.cfg) == dataclasses.asdict(CFG)
    model = models["mha"]
    model.set_attention("flex")
    assert model.attention == "flex"
    with pytest.raises(ValueError):
        model.set_attention("fast")
    with pytest.raises(ValueError):
        ViTEncoder(dataclasses.replace(CFG, dropout=0.1), attention="sdpa")


@pytest.mark.parametrize("attention", ["mha", "sdpa"])
def test_compiled_encoder_matches_and_keeps_its_parameters(attention):
    torch.manual_seed(0)
    ref_model = ViTEncoder(CFG)
    model = _copy(ref_model, attention)
    keys = list(model.state_dict())
    params = [id(p) for p in model.parameters()]
    model.compile_encoder()
    assert list(model.state_dict()) == keys and not any("_orig_mod" in k for k in keys)
    assert [id(p) for p in model.parameters()] == params
    optimizer = make_optimizer(model, 1e-3)
    held = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert held == {id(p) for p in model.parameters()}

    bits, mask, instr_row = _inputs(CFG, 3)
    ref, ref_grads = _forward_backward(ref_model, bits, mask, instr_row)
    out, grads = _forward_backward(model, bits, mask, instr_row)
    for k in ref:
        if ref[k].is_floating_point():
            torch.testing.assert_close(out[k], ref[k], rtol=1e-5, atol=1e-5)
    for n in ref_grads:
        torch.testing.assert_close(grads[n], ref_grads[n], rtol=1e-4, atol=1e-6)
    # An optimizer step through the compiled model moves the model's own parameters.
    before = model.encoder.layers[0].linear1.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(model.encoder.layers[0].linear1.weight, before)
    out2, _ = _forward_backward(model, bits, mask, instr_row)
    ref_model.load_state_dict(model.state_dict())
    ref2, _ = _forward_backward(ref_model, bits, mask, instr_row)
    torch.testing.assert_close(out2["hidden"], ref2["hidden"], rtol=1e-5, atol=1e-5)
    # Without gradients the encoder runs uncompiled: exactly the eager result.
    eager = _copy(model, attention)
    with torch.no_grad():
        assert torch.equal(model(bits, mask)["hidden"], eager(bits, mask)["hidden"])


def test_padded_evaluation_matches(dataset):  # noqa: F811
    mon = build_monitor(monitor_windows(dataset, "seen", ["bytes", "field_type"], per_level=3))
    torch.manual_seed(0)
    model = ViTEncoder(ViTConfig(rows=ROWS, **TINY))
    kw = dict(device=torch.device("cpu"), batch_size=2, precision="fp32")
    plain = evaluate_stage_a(model, mon, **kw)
    padded = evaluate_stage_a(model, mon, pad=True, **kw)
    assert padded["masked"] == plain["masked"]
    assert padded["loss"] == pytest.approx(plain["loss"], rel=1e-6)
    assert padded["acc"] == pytest.approx(plain["acc"], rel=1e-6)
    for k, v in plain["by_level"].items():
        assert padded["by_level"][k]["bits_by_type"] == v["bits_by_type"]
        assert padded["by_level"][k]["loss"] == pytest.approx(v["loss"], rel=1e-6)


def test_script_switches_attention_and_compile_across_a_resume(dataset, tmp_path):  # noqa: F811
    mod = _script()
    a, b = tmp_path / "a", tmp_path / "b"
    assert _run(mod, dataset, a, *COMMON) == 0
    assert _run(mod, dataset, b, *COMMON, "--stop-at", "3") == 0
    assert _run(mod, dataset, b, *COMMON, "--attention", "sdpa", "--compile", "--eval-batch", "3",
                "--resume", "auto") == 0
    starts = [r for r in _log(b) if r["event"] in ("start", "resume")]
    assert [(r["event"], r["args"]["attention"], r["args"]["compile"]) for r in starts] == [
        ("start", "mha", False), ("resume", "sdpa", True)]
    ca = torch.load(checkpoint_path(a, 8), weights_only=False)
    cb = torch.load(checkpoint_path(b, 8), weights_only=False)
    assert list(cb["model"]) == list(ca["model"])
    for k in ca["model"]:
        torch.testing.assert_close(cb["model"][k], ca["model"][k], rtol=1e-4, atol=1e-5)
    assert cb["optimizer"]["param_groups"][0]["params"] == ca["optimizer"]["param_groups"][0]["params"]
    enc = torch.load(b / "encoder.pt", weights_only=False)
    assert not any("_orig_mod" in k for k in enc["state"])


def test_flex_compile_needs_a_gpu(dataset, capsys):  # noqa: F811
    mod = _script()
    assert mod.main(["--stage", "0", "--data", str(dataset), "--device", "cpu",
                     "--attention", "flex", "--compile"]) == 2
    assert "needs a GPU" in capsys.readouterr().err


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_compiled_flex_on_the_gpu_matches_mha():
    dev = torch.device("cuda")
    cfg = ViTConfig(rows=64, d=128, blocks=2, heads=2)
    torch.manual_seed(0)
    ref_model = ViTEncoder(cfg).to(dev)
    model = _copy(ref_model, "flex").to(dev)
    model.compile_encoder()
    bits, mask, instr_row = (t.to(dev) for t in _inputs(cfg, 4))
    ref, ref_grads = _forward_backward(ref_model, bits, mask, instr_row)       # fp32
    with torch.autocast("cuda", dtype=torch.bfloat16):                       # flex trains in bf16
        out, grads = _forward_backward(model, bits, mask, instr_row)
        mha16, mha16_grads = _forward_backward(ref_model, bits, mask, instr_row)
    # Flex in bf16 is as close to mha fp32 as mha in bf16 is (within a factor of 2).
    for k in ref:
        if ref[k].is_floating_point():
            scale = float((mha16[k].float() - ref[k]).abs().max()) + 1e-6
            assert float((out[k].float() - ref[k]).abs().max()) <= 2 * scale, k
    for n in ref_grads:
        scale = float((mha16_grads[n].float() - ref_grads[n]).norm()) + 1e-9
        assert float((grads[n].float() - ref_grads[n]).norm()) <= 2 * scale, n
