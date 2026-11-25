"""ViT model: forward-pass shapes, bit probe, mask invariance, token layout, parameter budget,
decay groups and instruction pooling (architecture.md, "Tests before training")."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from harness.vit.model import (
    ALL_HEADS, STAGE_A_HEADS, STAGE_B_HEADS, ViTConfig, ViTEncoder, count_parameters, param_groups,
)

SMALL = ViTConfig(rows=8, d=32, blocks=2, heads=2)


def _bits(gen, batch, cfg):
    return torch.randint(0, 2, (batch, cfg.rows, cfg.cols, cfg.patch_bits), generator=gen).float() * 2 - 1


def _all_values():
    """The 16 patch values as B=16 x 4 bits (+1/-1), value v has bit k = (v >> k) & 1."""
    return torch.tensor([[1.0 if (v >> k) & 1 else -1.0 for k in range(4)] for v in range(16)])


def _grid_from_bytes(data: bytes, rows: int) -> torch.Tensor:
    """Grid layout rules 1-3: bytes in memory order, each byte low nybble first, 4 nybbles a row."""
    nybbles = []
    for byte in data:
        nybbles += [byte & 0xF, byte >> 4]
    nybbles += [0] * (4 * rows - len(nybbles))
    bits = torch.tensor([[1.0 if (n >> k) & 1 else -1.0 for k in range(4)] for n in nybbles])
    return bits.view(1, rows, 4, 4)


def _instr_row(cfg, batch):
    instr_row = torch.full((batch, cfg.rows), -1, dtype=torch.long)
    instr_row[:, 0:2] = 0
    instr_row[:, 2] = 2
    instr_row[:, 4:8] = 4
    return instr_row


def test_forward_shapes_full_size():
    torch.manual_seed(0)
    cfg = ViTConfig()
    model = ViTEncoder(cfg).eval()
    gen = torch.Generator().manual_seed(1)
    bits = _bits(gen, 1, cfg)
    mask = torch.zeros(1, 512, 4, dtype=torch.bool)
    mask[0, 10:12] = True
    instr_row = _instr_row(cfg, 1)
    with torch.no_grad():
        assert bits.shape == (1, 512, 4, 4)                                   # 3
        assert model.embed.content(bits, mask).shape == (1, 512, 4, 256)
        x = model.embed(bits, mask)
        assert x.shape == (1, 2048, 256)                                      # 4, 5
        out = model(bits, mask, heads=ALL_HEADS, instr_row=instr_row)
    assert out["hidden"].shape == (1, 2048, 256)                              # 6
    assert out["field_type"].shape == (1, 512, 4, 4, 5)                       # 7a: 8,192 bits x 5
    assert out["grouping"].shape == (1, 512, 4, 4, 16)                        # 7b
    assert out["start"].shape == (1, 512)                                     # 7c
    assert out["length"].shape == (1, 512, 4)
    assert out["instr_embed"].shape == (3, 128)                               # 7d
    assert out["masked_patch"].shape == (1, 2048, 16)                         # 7e
    assert all(torch.isfinite(v.float()).all() for v in out.values())


def test_heads_run_only_when_asked():
    torch.manual_seed(0)
    model = ViTEncoder(SMALL)
    bits = _bits(torch.Generator().manual_seed(0), 2, SMALL)
    out = model(bits, heads=STAGE_A_HEADS)
    assert set(out) == {"hidden", "masked_patch"}
    out["masked_patch"].sum().backward()
    for head in (model.field_type_head, model.grouping_head, model.start_length_head, model.instr_head):
        assert all(p.grad is None for p in head.parameters())
    model.zero_grad(set_to_none=True)
    model.discard_masked_patch_head()
    out = model(bits, heads=STAGE_B_HEADS, instr_row=_instr_row(SMALL, 2))
    loss = sum(out[k].sum() for k in ("field_type", "grouping", "start", "length", "instr_embed"))
    loss.backward()
    assert all(p.grad is not None for n, p in model.named_parameters() if n != "embed.mask_token")
    with pytest.raises(RuntimeError):
        model(bits, heads=STAGE_A_HEADS)
    with pytest.raises(ValueError):
        model(bits, heads=("instr_embed",))


def test_linear_probe_recovers_bits():
    torch.manual_seed(0)
    model = ViTEncoder(ViTConfig())
    bits = _all_values()                                                      # 16 x 4
    with torch.no_grad():
        e = model.embed.content(bits.view(1, 1, 16, 4)).view(16, -1).double()
    x = torch.cat([e, torch.ones(16, 1, dtype=torch.double)], dim=1)          # readout with bias
    w = torch.linalg.lstsq(x, bits.double(), driver="gelsd").solution
    pred = torch.where(x @ w > 0, 1.0, -1.0).float()
    assert torch.equal(pred, bits)                                            # 64 / 64 bits


def test_masked_patch_bits_change_no_output():
    torch.manual_seed(0)
    model = ViTEncoder(SMALL).eval()
    gen = torch.Generator().manual_seed(2)
    bits = _bits(gen, 2, SMALL)
    mask = torch.zeros(2, SMALL.rows, SMALL.cols, dtype=torch.bool)
    mask[0, 3, 1:3] = True
    mask[1, 5:7] = True
    instr_row = _instr_row(SMALL, 2)
    keys = ("hidden", "field_type", "grouping", "start", "length", "instr_embed", "masked_patch")
    with torch.no_grad():
        base = model(bits, mask, heads=ALL_HEADS, instr_row=instr_row)
        hidden_changed = bits.clone()
        hidden_changed[mask] = -hidden_changed[mask]
        same = model(hidden_changed, mask, heads=ALL_HEADS, instr_row=instr_row)
        visible_changed = bits.clone()
        visible_changed[0, 3, 0] = -visible_changed[0, 3, 0]
        visible_changed[1, 1, 2, 3] = -visible_changed[1, 1, 2, 3]
        diff = model(visible_changed, mask, heads=ALL_HEADS, instr_row=instr_row)
    def per_window(out, k, b):
        return out[k][out["instr_batch"] == b] if k == "instr_embed" else out[k][b]

    for k in keys:
        assert torch.equal(base[k], same[k]), k
        for b in range(2):
            assert not torch.allclose(per_window(base, k, b), per_window(diff, k, b)), (k, b)


def test_add_example_token_layout():
    # add x1, x2, x3 = 0x003100B3, bytes B3 00 31 00, placed at rows 5 and 6.
    r = 5
    cfg = ViTConfig()
    data = bytes(2 * r) + bytes([0xB3, 0x00, 0x31, 0x00])
    bits = _grid_from_bytes(data, cfg.rows)
    table = {(0, 0): 0x3, (0, 1): 0xB, (0, 2): 0x0, (0, 3): 0x0,
             (1, 0): 0x1, (1, 1): 0x3, (1, 2): 0x0, (1, 3): 0x0}
    torch.manual_seed(0)
    model = ViTEncoder(cfg).eval()
    e = model.embed
    with torch.no_grad():
        x = e(bits)                                                           # 1 x 2048 x d
        values = _all_values()
        candidates = e.proj(values)                                           # 16 x d
        for (dr, c), nybble in table.items():
            row = r + dr
            content = x[0, 4 * row + c] - e.row.weight[row] - e.col.weight[c]
            decoded = int(torch.cdist(content[None], candidates).argmin())
            assert decoded == nybble, (row, c)
            parcel = data[2 * row] | data[2 * row + 1] << 8
            assert decoded == (parcel >> (4 * c)) & 0xF                       # col c = parcel bits 4c+3:4c
        # The per-bit heads use the same layout: field_type[b, r, c] reads token 4r + c.
        h = model.encode(bits)
        ft = model.field_type(h)
        for (dr, c) in table:
            row = r + dr
            assert torch.allclose(ft[0, row, c], model.field_type_head(h[0, 4 * row + c]).view(4, 5),
                                  atol=1e-6)
    assert [int(sum(((bits[0, r + dr, c, k] > 0).long() << k) for k in range(4))) for (dr, c) in table] \
        == list(table.values())


DOC_BUDGET = {                       # architecture.md "Parameter budget", value and rounding unit
    "patch_embed_and_mask_token": (1_500, 100),
    "position_tables": (132_000, 1_000),
    "attention_per_block": (263_000, 1_000),
    "mlp_per_block": (526_000, 1_000),
    "block": (790_000, 10_000),       # "about 12 d^2"
    "blocks": (6_320_000, 10_000),
    "finetuning_heads": (190_000, 10_000),
    "total_without_masked_patch": (6_600_000, 100_000),
    "masked_patch_head": (70_000, 1_000),
}


def test_parameter_budget():
    d = 256
    counts = count_parameters(ViTEncoder(ViTConfig()))
    exact = {
        "patch_embed_and_mask_token": 6 * d,
        "position_tables": 516 * d,
        "attention_per_block": 4 * d * d + 4 * d,
        "mlp_per_block": 8 * d * d + 5 * d,
        "block": 12 * d * d + 9 * d + 4 * d,                                 # + 2 LayerNorms
        "final_layernorm": 2 * d,
        "field_type_head": d * 20 + 20,
        "grouping_head": d * 64 + 64,
        "start_length_head": d * d + d + d * 5 + 5,
        "instr_embed_head": d * d + d + d * 128 + 128,
        "masked_patch_head": d * d + d + 2 * d + d * 16 + 16,
    }
    exact["blocks"] = 8 * exact["block"]
    for k, v in exact.items():
        assert counts[k] == v, k
    assert counts["total_without_masked_patch"] == 6_639_577
    assert counts["masked_patch_head"] == 70_416
    for k, (doc, unit) in DOC_BUDGET.items():
        assert abs(counts[k] - doc) <= unit / 2, (k, counts[k], doc)


def test_param_groups_cover_every_parameter_once():
    model = ViTEncoder(ViTConfig(rows=8, d=32, blocks=2, heads=2))
    decay, no_decay = (g["params"] for g in param_groups(model, weight_decay=0.01))
    ids = [id(p) for p in decay + no_decay]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.parameters()}
    no_decay_ids = {id(p) for p in no_decay}
    e = model.embed
    for p in (e.row.weight, e.col.weight, e.mask_token, e.proj.bias):
        assert id(p) in no_decay_ids
    for name, p in model.named_parameters():
        is_norm = any(isinstance(m, nn.LayerNorm) and any(q is p for q in m.parameters())
                      for m in model.modules())
        if is_norm or name.endswith("bias"):
            assert id(p) in no_decay_ids, name
        elif name not in ("embed.row.weight", "embed.col.weight", "embed.mask_token"):
            assert id(p) not in no_decay_ids, name


def test_instr_embed_pooling():
    torch.manual_seed(0)
    cfg = SMALL
    model = ViTEncoder(cfg)
    hidden = torch.randn(2, cfg.tokens, cfg.d)
    instr_row = torch.tensor([[-1, 1, 1, 3, -1, 5, 5, 5],
                              [0, 0, -1, -1, 4, 4, 4, 4]])
    with torch.no_grad():
        emb, batch, start = model.instr_embed(hidden, instr_row)
        assert batch.tolist() == [0, 0, 0, 1, 1]
        assert start.tolist() == [1, 3, 5, 0, 4]
        assert torch.allclose(emb.norm(dim=-1), torch.ones(5))
        grid = hidden.view(2, cfg.rows, cfg.cols, cfg.d)
        groups = [(0, [1, 2]), (0, [3]), (0, [5, 6, 7]), (1, [0, 1]), (1, [4, 5, 6, 7])]
        for i, (b, rows) in enumerate(groups):
            pooled = grid[b, rows].reshape(-1, cfg.d).mean(dim=0)          # all the patches
            assert torch.allclose(emb[i], F.normalize(model.instr_head(pooled), dim=-1), atol=1e-6)
        # Rows owned by no instruction do not enter any embedding.
        noisy = grid.clone()
        noisy[0, [0, 4]] += 100.0
        noisy[1, [2, 3]] -= 100.0
        emb2, _, _ = model.instr_embed(noisy.view(2, cfg.tokens, cfg.d), instr_row)
        assert torch.equal(emb, emb2)
        empty, eb, es = model.instr_embed(hidden, torch.full((2, cfg.rows), -1))
        assert empty.shape == (0, cfg.instr_width) and eb.numel() == es.numel() == 0
