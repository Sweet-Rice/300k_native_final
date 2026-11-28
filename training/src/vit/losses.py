"""Stage A span mask and masked-patch loss; the five Stage B terms. Losses run in float32, and an
empty set gives a zero still connected to the graph."""
# Cut instructions (a row cut by a chunk edge) count in type and start, not in group, len, supcon.
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MASK_RATIO = 0.15
TERMS = ("type", "group", "start", "len", "supcon", "total")
DELTA_V = 0.5
DELTA_D = 1.5
GROUP_REG = 0.001
TAU = 0.1
SUPCON_WEIGHT = 0.5
MAX_RUN = 4                 # in-row spans are 1 to 4 patches
_FIELD_KEY = 1 << 16        # field_id is int16, so < 2^15
_EPS_SQ = 1e-12


def _fp32(device: torch.device):
    return torch.autocast(device_type=device.type, enabled=False)


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).sum(-1).clamp_min(_EPS_SQ).sqrt()


def _zero(*tensors: torch.Tensor) -> torch.Tensor:
    return sum(t.float().sum() * 0.0 for t in tensors)


# ---------------------------------------------------------------------------------- Stage A

def _sample_spans(batch, rows, cols, k, generator, device):
    """k candidate spans per window: half are 2 full rows, half a 1-4 patch run in one row."""
    u = torch.rand(batch, k, 4, generator=generator, device=device)
    kind = u[..., 0] < 0.5
    max_run = min(MAX_RUN, cols)
    run_len = (u[..., 1] * max_run).long().clamp_max(max_run - 1) + 1
    run_col = (u[..., 2] * (cols - run_len + 1)).long().clamp_max(cols - run_len)
    row_pair = (u[..., 3] * (rows - 1)).long().clamp_max(rows - 2)
    row_run = (u[..., 3] * rows).long().clamp_max(rows - 1)
    row = torch.where(kind, row_pair, row_run)
    col = torch.where(kind, torch.zeros_like(run_col), run_col)
    length = torch.where(kind, torch.full_like(run_len, 2 * cols), run_len)
    return kind, row, col, length


def span_mask(batch: int, rows: int, cols: int, generator: torch.Generator,
              ratio: float = MASK_RATIO) -> torch.Tensor:
    """B x rows x cols bool (True = hidden): spans added in order until round(ratio * patches)
    distinct patches are hidden; the span that reaches the target is kept whole."""
    device = generator.device
    n = rows * cols
    target = min(n, max(1, round(ratio * n))) if ratio > 0 else 0
    if target == 0:
        return torch.zeros(batch, rows, cols, dtype=torch.bool, device=device)
    mean_span = 0.5 * 2 * cols + 0.5 * (min(MAX_RUN, cols) + 1) / 2
    k = math.ceil(2.0 * target / mean_span) + 16
    offs = torch.arange(max(2 * cols, MAX_RUN), device=device)
    while True:
        kind, row, col, length = _sample_spans(batch, rows, cols, k, generator, device)
        pos = (row * cols + col)[..., None] + offs
        pos = torch.where(offs < length[..., None], pos, torch.full_like(pos, n))
        idx = torch.arange(k, device=device).view(1, k, 1).expand_as(pos)
        first = torch.full((batch, n + 1), k, dtype=torch.long, device=device)
        first.scatter_reduce_(1, pos.reshape(batch, -1), idx.reshape(batch, -1), "amin")
        first = first[:, :n]
        hist = torch.zeros(batch, k + 1, dtype=torch.long, device=device)
        hist.scatter_add_(1, first, torch.ones_like(first))
        reached = hist[:, :k].cumsum(1) >= target
        if bool(reached[:, -1].all()):
            break
        k *= 2
    last = (~reached).sum(1)
    return (first <= last[:, None]).view(batch, rows, cols)


def stage_a_loss(logits, patch_value, mask) -> dict[str, torch.Tensor]:
    """Mean cross-entropy over masked patches and masked-patch accuracy."""
    with _fp32(logits.device):
        logits = logits.float()
        b, t, _ = logits.shape
        flat_mask = mask.reshape(b, t)
        sel = logits[flat_mask]
        tgt = patch_value.reshape(b, t)[flat_mask]
        if sel.shape[0] == 0:
            return {"loss": _zero(logits), "acc": logits.new_tensor(float("nan"))}
        return {"loss": F.cross_entropy(sel, tgt), "acc": (sel.detach().argmax(-1) == tgt).float().mean()}


# ---------------------------------------------------------------------------------- Stage B

def instruction_cut(instr_row: torch.Tensor, cut: torch.Tensor) -> torch.Tensor:
    """B x R bool, True at the start row of every instruction with any row cut."""
    src = (cut & (instr_row >= 0)).long()
    out = torch.zeros_like(src)
    out.scatter_reduce_(1, instr_row.clamp_min(0), src, "amax")
    return out.bool()


def supcon_instr_row(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """instr_row with the rows of cut instructions set to -1 (what model.instr_embed pools)."""
    instr_row = batch["instr_row"]
    icut = instruction_cut(instr_row, batch["cut"])
    row_cut = torch.gather(icut, 1, instr_row.clamp_min(0)) & (instr_row >= 0)
    return torch.where(row_cut, torch.full_like(instr_row, -1), instr_row)


def type_loss(logits: torch.Tensor, field_type: torch.Tensor) -> torch.Tensor:
    with _fp32(logits.device):
        logits = logits.float()
        if field_type.numel() == 0:
            return _zero(logits)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), field_type.reshape(-1))


def start_loss(logits: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    with _fp32(logits.device):
        logits = logits.float()
        if start.numel() == 0:
            return _zero(logits)
        return F.binary_cross_entropy_with_logits(logits, start.float())


def length_loss(logits, start, length, instr_row, cut) -> torch.Tensor:
    """Cross-entropy over length - 1 at start rows of uncut instructions."""
    with _fp32(logits.device):
        logits = logits.float()
        sel = (start == 1) & (length > 0) & ~instruction_cut(instr_row, cut)
        if not bool(sel.any()):
            return _zero(logits)
        return F.cross_entropy(logits[sel], length[sel] - 1)


def group_loss(g, field_id, instr_row, cut) -> torch.Tensor:
    """Per uncut instruction: pull (bits to their field mean, hinge DELTA_V) + push (field means
    apart, hinge 2 DELTA_D) + GROUP_REG |mu|; mean over instructions."""
    with _fp32(g.device):
        g = g.float()
        b, r, c, p, w = g.shape
        inst = torch.arange(b, device=g.device)[:, None] * r + instr_row
        keep_row = (instr_row >= 0) & ~torch.gather(instruction_cut(instr_row, cut), 1, instr_row.clamp_min(0))
        keep = keep_row[:, :, None, None] & (field_id >= 0)
        if not bool(keep.any()):
            return _zero(g)
        key = inst[:, :, None, None].expand_as(field_id)[keep] * _FIELD_KEY + field_id[keep].long()
        vec = g[keep]
        fkey, field_of = torch.unique(key, sorted=True, return_inverse=True)
        n_fields = fkey.shape[0]
        size = torch.zeros(n_fields, device=g.device).index_add_(
            0, field_of, torch.ones_like(field_of, dtype=torch.float32))
        mu = vec.new_zeros(n_fields, w).index_add_(0, field_of, vec) / size[:, None]
        _, instr_of, fcount = torch.unique_consecutive(fkey // _FIELD_KEY, return_inverse=True, return_counts=True)
        n_instr = fcount.shape[0]
        fc = fcount.float()
        hinge = (_norm(mu[field_of] - vec) - DELTA_V).clamp_min(0).pow(2)
        pull_f = vec.new_zeros(n_fields).index_add_(0, field_of, hinge) / size
        pull = vec.new_zeros(n_instr).index_add_(0, instr_of, pull_f) / fc
        reg_t = vec.new_zeros(n_instr).index_add_(0, instr_of, _norm(mu)) / fc
        # push over field pairs f < f' of each instruction (twice the sum, as f != f')
        first_field = torch.cumsum(fcount, 0) - fcount
        j = torch.arange(n_fields, device=g.device) - first_field[instr_of]
        partners = fcount[instr_of] - 1 - j
        n_pairs = int(partners.sum())
        push = vec.new_zeros(n_instr)
        if n_pairs > 0:
            a = torch.repeat_interleave(torch.arange(n_fields, device=g.device), partners)
            offset = torch.cumsum(partners, 0) - partners
            bb = a + 1 + (torch.arange(n_pairs, device=g.device) - offset[a])
            ph = (2 * DELTA_D - _norm(mu[a] - mu[bb])).clamp_min(0).pow(2)
            push = push.index_add(0, instr_of[a], 2 * ph) / (fc * (fc - 1)).clamp_min(1)
        return (pull + push + GROUP_REG * reg_t).mean()


def supcon_loss(z, instr_batch, instr_start, instr_class, instr_row, cut) -> torch.Tensor:
    """Supervised contrastive loss over uncut instructions, within each window (positives:
    same instr_class); mean over anchors with at least one positive."""
    with _fp32(z.device):
        z = z.float()
        bsz = instr_class.shape[0]
        if z.shape[0] == 0:
            return _zero(z)
        keep = ~instruction_cut(instr_row, cut)[instr_batch, instr_start]
        z, wb, ws = z[keep], instr_batch[keep], instr_start[keep]
        if z.shape[0] == 0:
            return _zero(z)
        cls = instr_class[wb, ws]
        order = torch.argsort(wb, stable=True)
        z, wb, cls = z[order], wb[order], cls[order]
        counts = torch.bincount(wb, minlength=bsz)
        slot = torch.arange(wb.shape[0], device=z.device) - (torch.cumsum(counts, 0) - counts)[wb]
        n = int(counts.max())
        zp = z.new_zeros(bsz, n, z.shape[1])
        zp[wb, slot] = z
        valid = torch.zeros(bsz, n, dtype=torch.bool, device=z.device)
        valid[wb, slot] = True
        cp = torch.full((bsz, n), -1, dtype=cls.dtype, device=z.device)
        cp[wb, slot] = cls
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        cand = valid[:, :, None] & valid[:, None, :] & ~eye
        pos = cand & (cp[:, :, None] == cp[:, None, :])
        npos = pos.sum(-1)
        anchor = npos > 0
        if not bool(anchor.any()):
            return _zero(z)
        logits = torch.bmm(zp, zp.transpose(1, 2)) / TAU
        logits = logits.masked_fill(~cand, -1e4)   # finite fill keeps backward finite
        log_prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        mean_pos = (log_prob * pos).sum(-1) / npos.clamp_min(1)
        return -mean_pos[anchor].mean()


def stage_b_losses(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """type, group, start, len, supcon and total = sum + SUPCON_WEIGHT * supcon."""
    instr_row, cut = batch["instr_row"], batch["cut"]
    terms = {
        "type": type_loss(out["field_type"], batch["field_type"]),
        "group": group_loss(out["grouping"], batch["field_id"], instr_row, cut),
        "start": start_loss(out["start"], batch["start"]),
        "len": length_loss(out["length"], batch["start"], batch["length"], instr_row, cut),
        "supcon": supcon_loss(out["instr_embed"], out["instr_batch"], out["instr_start"],
                              batch["instr_class"], instr_row, cut),
    }
    terms["total"] = (terms["type"] + terms["group"] + terms["start"] + terms["len"]
                      + SUPCON_WEIGHT * terms["supcon"])
    return terms
