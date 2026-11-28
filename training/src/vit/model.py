"""ViT encoder over the parcel grid. bits B x R x 4 x 4 (+1/-1) -> hidden B x 4R x d (token 4r + c);
heads run only when asked for."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE_A_HEADS = ("masked_patch",)
STAGE_B_HEADS = ("field_type", "grouping", "start_length", "instr_embed")


@dataclass(frozen=True)
class ViTConfig:
    rows: int = 512
    cols: int = 4
    patch_bits: int = 4
    d: int = 256
    blocks: int = 8
    heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.0              # always 0; kept because checkpoints carry it
    field_types: int = 5              # fixed, register, immediate, other variable, not-code
    group_width: int = 16
    lengths: int = 4                  # 1 to 4 parcels
    instr_width: int = 128
    masked_patch_head: bool = True    # Stage A only

    @property
    def tokens(self) -> int:
        return self.rows * self.cols

    @property
    def patch_values(self) -> int:
        return 1 << self.patch_bits


class PatchEmbed(nn.Module):
    """W b + beta per patch, the mask token for hidden patches, plus row and column tables."""

    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.proj = nn.Linear(cfg.patch_bits, cfg.d)
        self.mask_token = nn.Parameter(torch.zeros(cfg.d))
        self.row = nn.Embedding(cfg.rows, cfg.d)
        self.col = nn.Embedding(cfg.cols, cfg.d)

    def forward(self, bits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.proj(bits)
        if mask is not None:
            x = torch.where(mask[..., None], self.mask_token.to(x.dtype), x)
        x = x + self.row.weight[:, None, :] + self.col.weight[None, :, :]
        return x.flatten(1, 2)


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def encoder_block(layer: nn.TransformerEncoderLayer, x: torch.Tensor) -> torch.Tensor:
    """The pre-norm layer written out over its own parameters, attention by SDPA."""
    attn = layer.self_attn
    b, n, d = x.shape
    h = attn.num_heads
    qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.view(b, n, 3, h, d // h).permute(2, 0, 3, 1, 4)
    o = F.scaled_dot_product_attention(q, k, v)
    x = x + attn.out_proj(o.transpose(1, 2).reshape(b, n, d))
    return x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))


class ViTEncoder(nn.Module):
    def __init__(self, cfg: ViTConfig = ViTConfig()):
        super().__init__()
        self.cfg = cfg
        self._compiled_encode = None
        d = cfg.d
        self.embed = PatchEmbed(cfg)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.heads, dim_feedforward=cfg.mlp_ratio * d, dropout=cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=cfg.blocks, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.field_type_head = nn.Linear(d, cfg.patch_bits * cfg.field_types)
        self.grouping_head = nn.Linear(d, cfg.patch_bits * cfg.group_width)
        self.start_length_head = _mlp(d, d, 1 + cfg.lengths)
        self.instr_head = _mlp(d, d, cfg.instr_width)
        self.masked_patch_head = (
            nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d), nn.Linear(d, cfg.patch_values))
            if cfg.masked_patch_head else None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Truncated normal 0.02 for linears, attention and tables; Xavier for the 4 -> d projection.
        tn = lambda w: nn.init.trunc_normal_(w, std=0.02, a=-0.04, b=0.04)  # noqa: E731
        for m in self.modules():
            if isinstance(m, nn.Linear):
                tn(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.MultiheadAttention):
                tn(m.in_proj_weight)
                nn.init.zeros_(m.in_proj_bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                tn(m.weight)
        nn.init.xavier_uniform_(self.embed.proj.weight)
        nn.init.zeros_(self.embed.proj.bias)
        tn(self.embed.mask_token)

    def compile_encoder(self) -> None:
        self._compiled_encode = torch.compile(self._encode, dynamic=False)

    def encode(self, bits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self._compiled_encode is not None and torch.is_grad_enabled():
            if mask is None:  # compiled graph with mask=None gave NaN on ROCm; an all-False mask does not
                mask = torch.zeros(bits.shape[:3], dtype=torch.bool, device=bits.device)
            return self._compiled_encode(bits, mask)
        return self._encode(bits, mask)

    def _encode(self, bits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        x = self.embed(bits, mask)
        for layer in self.encoder.layers:
            x = encoder_block(layer, x)
        return self.encoder.norm(x)

    def row_vectors(self, hidden: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        return hidden.view(hidden.shape[0], c.rows, c.cols, c.d).mean(dim=2)

    def field_type(self, hidden: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        return self.field_type_head(hidden).view(hidden.shape[0], c.rows, c.cols, c.patch_bits, c.field_types)

    def grouping(self, hidden: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        return self.grouping_head(hidden).view(hidden.shape[0], c.rows, c.cols, c.patch_bits, c.group_width)

    def start_length(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.start_length_head(self.row_vectors(hidden))
        return out[..., 0], out[..., 1:]

    def masked_patch(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.masked_patch_head(hidden)

    def instr_embed(self, hidden: torch.Tensor, instr_row: torch.Tensor):
        """Mean of each instruction's row vectors, MLP, L2-normalised. Returns (N x width,
        window N, start row N) sorted by (window, start row)."""
        rows = self.row_vectors(hidden)
        b_idx, r_idx = (instr_row >= 0).nonzero(as_tuple=True)
        if b_idx.shape[0] == 0:
            empty = torch.zeros(0, dtype=torch.long, device=hidden.device)
            return hidden.new_zeros(0, self.cfg.instr_width), empty, empty
        keys = torch.stack([b_idx, instr_row[b_idx, r_idx]], dim=1)
        uniq, inverse = torch.unique(keys, dim=0, return_inverse=True)
        vecs = rows[b_idx, r_idx]
        sums = vecs.new_zeros(uniq.shape[0], vecs.shape[1]).index_add_(0, inverse, vecs)
        counts = vecs.new_zeros(uniq.shape[0]).index_add_(0, inverse, vecs.new_ones(inverse.shape[0]))
        emb = F.normalize(self.instr_head(sums / counts[:, None]), dim=-1)
        return emb, uniq[:, 0], uniq[:, 1]

    def forward(self, bits: torch.Tensor, mask: torch.Tensor | None = None, heads=(),
                instr_row: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        assert set(heads) <= set(STAGE_A_HEADS + STAGE_B_HEADS), heads
        hidden = self.encode(bits, mask)
        out = {"hidden": hidden}
        if "field_type" in heads:
            out["field_type"] = self.field_type(hidden)
        if "grouping" in heads:
            out["grouping"] = self.grouping(hidden)
        if "start_length" in heads:
            out["start"], out["length"] = self.start_length(hidden)
        if "instr_embed" in heads:
            out["instr_embed"], out["instr_batch"], out["instr_start"] = self.instr_embed(hidden, instr_row)
        if "masked_patch" in heads:
            out["masked_patch"] = self.masked_patch(hidden)
        return out
