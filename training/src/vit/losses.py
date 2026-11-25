"""Training losses: Stage A span masking and masked-patch loss; the five Stage B losses.

Follows training.md ("Stage A, masked patch modeling", "Stage B, fine-tuning"), the owner's
rulings in model.md ("Decisions"; items 1-2) and an open point (item 3):

1. Cut instructions (cut by a chunk edge) keep their bit labels in L_type and their rows in
   L_start, and are excluded from L_group, L_len and SupCon. An instruction is cut when any of
   its rows has ``cut`` set; head rows (``cut`` set, ``instr_row`` = -1) belong to no
   instruction.
2. The field-type head has 5 classes; class 3 never occurs, which cross-entropy does not mind.
3. L_group takes fields from ``field_id`` as stored. The labels give opcode, funct and
   fixed-mask bits separate ids (2-5 fixed ids per instruction), so an instruction's fixed
   bits form several fields. Whether to merge them into one is an open decision.

Batch keys (B windows, R rows, C columns, P = 4 bits per patch):
    bits B x R x C x P (+1/-1), patch_value B x R x C, field_type B x R x C x P,
    field_id B x R x C x P, start B x R, length B x R, instr_class B x R, instr_row B x R,
    cut B x R (bool).

Every loss runs in float32 with autocast disabled inside, so the result is the same whether it
is called inside or outside a bf16 autocast block. A term whose set is empty returns a zero
that is still connected to the graph (``x.sum() * 0``), so backward works and never sees NaN.
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F

# Spec values (training.md).
MASK_RATIO = 0.15
DELTA_V = 0.5
DELTA_D = 1.5
GROUP_REG = 0.001
TAU = 0.1
SUPCON_WEIGHT = 0.5
MAX_RUN = 4                 # in-row spans are 1 to 4 patches
_FIELD_KEY = 1 << 16        # field_id is int16 in the data, so < 2^15
_EPS_SQ = 1e-12             # norms are sqrt(max(|x|^2, eps)): finite gradient at x = 0


def _fp32(device: torch.device):
    """Disable autocast so matmuls and reductions inside a loss stay in float32."""
    if device.type in ("cuda", "cpu", "xpu", "mps"):
        return torch.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _norm(x: torch.Tensor) -> torch.Tensor:
    """L2 norm over the last dim with a finite gradient at 0 (a 1-bit field has g_i = mu_f)."""
    return x.pow(2).sum(-1).clamp_min(_EPS_SQ).sqrt()


def _zero(*tensors: torch.Tensor) -> torch.Tensor:
    """A float32 zero connected to the graph of the given tensors."""
    return sum(t.float().sum() * 0.0 for t in tensors)


# --------------------------------------------------------------------------------------------
# Stage A
# --------------------------------------------------------------------------------------------

def _sample_spans(batch, rows, cols, k, generator, device):
    """k candidate spans per window, in order. Returns (kind, row, col, length), each B x k.

    kind True = 2 full consecutive rows (2 * cols patches), False = a run of 1 to min(4, cols)
    patches inside one row. Each span's kind is a fair coin flip.
    """
    u = torch.rand(batch, k, 4, generator=generator, device=device)
    kind = u[..., 0] < 0.5
    max_run = min(MAX_RUN, cols)
    run_len = (u[..., 1] * max_run).long().clamp_max(max_run - 1) + 1
    run_col = (u[..., 2] * (cols - run_len + 1)).long().clamp_max(cols - run_len)
    row_pair = (u[..., 3] * (rows - 1)).long().clamp_max(rows - 2)    # first of 2 rows
    row_run = (u[..., 3] * rows).long().clamp_max(rows - 1)
    row = torch.where(kind, row_pair, row_run)
    col = torch.where(kind, torch.zeros_like(run_col), run_col)
    length = torch.where(kind, torch.full_like(run_len, 2 * cols), run_len)
    return kind, row, col, length


def span_mask(
    batch: int,
    rows: int,
    cols: int,
    generator: torch.Generator,
    ratio: float = MASK_RATIO,
    return_spans: bool = False,
):
    """Stage A mask, B x rows x cols bool (True = hidden), built from spans.

    Spans per training.md: each span is, with probability 1/2, two full consecutive rows
    (2 * cols patches; 8 at cols = 4, one 32-bit instruction), otherwise a run of 1 to 4 patches
    (uniform length, uniform start) inside one row. Positions are uniform over the window.

    How "15%" is met: target T = round(ratio * rows * cols) (at least 1 when ratio > 0; 307 of
    2,048 at the default size). Spans are drawn in order and added to the window until the
    number of distinct selected patches reaches T; overlaps are not double-counted, and the
    span that reaches T is kept whole. So every window has T to T + 2 * cols - 1 selected
    patches (307 to 314 of 2,048, i.e. 15.0% to 15.3%).

    Vectorized: a fixed number of candidate spans per window is drawn at once, each patch gets
    the index of the first candidate covering it (scatter amin), and a cumulative count over
    candidates picks the cut-off span per window. Runs on the generator's device.

    With return_spans=True also returns a dict of B x K tensors ``kind`` (True = 2-row span),
    ``row``, ``col``, ``length`` (patches) and ``used`` (span is part of the mask).
    """
    if rows < 2 or cols < 1:
        raise ValueError("span masking needs at least 2 rows")
    device = generator.device
    n = rows * cols
    target = min(n, max(1, round(ratio * n))) if ratio > 0 else 0
    if target == 0:
        mask = torch.zeros(batch, rows, cols, dtype=torch.bool, device=device)
        return (mask, None) if return_spans else mask
    mean_span = 0.5 * 2 * cols + 0.5 * (min(MAX_RUN, cols) + 1) / 2
    k = math.ceil(2.0 * target / mean_span) + 16
    width = max(2 * cols, MAX_RUN)
    offs = torch.arange(width, device=device)
    while True:
        kind, row, col, length = _sample_spans(batch, rows, cols, k, generator, device)
        pos = (row * cols + col)[..., None] + offs                      # B x k x width
        pos = torch.where(offs < length[..., None], pos, torch.full_like(pos, n))
        idx = torch.arange(k, device=device).view(1, k, 1).expand_as(pos)
        first = torch.full((batch, n + 1), k, dtype=torch.long, device=device)
        first.scatter_reduce_(1, pos.reshape(batch, -1), idx.reshape(batch, -1), "amin")
        first = first[:, :n]
        hist = torch.zeros(batch, k + 1, dtype=torch.long, device=device)
        hist.scatter_add_(1, first, torch.ones_like(first))
        reached = hist[:, :k].cumsum(1) >= target                       # B x k
        if bool(reached[:, -1].all()):
            break
        k *= 2          # practically never: some window's candidates covered < target patches
    last = (~reached).sum(1)                                             # index of the last span
    mask = (first <= last[:, None]).view(batch, rows, cols)
    if not return_spans:
        return mask
    used = torch.arange(k, device=device)[None] <= last[:, None]
    return mask, {"kind": kind, "row": row, "col": col, "length": length, "used": used}


def stage_a_loss(
    logits: torch.Tensor,
    patch_value: torch.Tensor,
    mask: torch.Tensor,
    field_type: torch.Tensor | None = None,
    field_types: int = 5,
) -> dict[str, torch.Tensor]:
    """Masked patch loss L_A = mean over selected patches of -log p_i(x_i).

    logits B x (R*C) x 16 in token order (token = C*r + c), patch_value B x R x C, mask
    B x R x C. Unselected positions do not enter the loss or the metrics.

    Returns "loss" (graph-safe 0 if nothing is masked), "acc" (masked patch accuracy, argmax of
    the 16 logits equals the value; NaN if nothing is masked), "masked" (count).
    With field_type (B x R x C x P labels) also per-bit accuracy by field type: the predicted
    value's bit b is compared with the true bit b, and counted under that bit's own field type,
    so a patch holding bits of several types contributes to each. "bit_correct" and "bit_count"
    are float tensors of length field_types (sum them over batches to aggregate);
    "acc_by_type" = their ratio, NaN where a type has no masked bits.
    """
    with _fp32(logits.device):
        logits = logits.float()
        b, t, v = logits.shape
        flat_mask = mask.reshape(b, t)
        target = patch_value.reshape(b, t)
        sel = logits[flat_mask]                                          # M x 16
        tgt = target[flat_mask]
        count = sel.shape[0]
        if count == 0:
            loss = _zero(logits)
            acc = logits.new_tensor(float("nan"))
        else:
            loss = F.cross_entropy(sel, tgt)
            pred = sel.detach().argmax(-1)
            acc = (pred == tgt).float().mean()
        out = {"loss": loss, "acc": acc, "masked": torch.tensor(count)}
        if field_type is not None:
            p = field_type.shape[-1]
            pred = sel.detach().argmax(-1) if count else tgt
            shifts = torch.arange(p, device=logits.device)
            right = ((pred[:, None] >> shifts) & 1) == ((tgt[:, None] >> shifts) & 1)  # M x P
            types = field_type.reshape(b, t, p)[flat_mask]                             # M x P
            n_bits = torch.zeros(field_types, device=logits.device)
            n_right = torch.zeros(field_types, device=logits.device)
            n_bits.index_add_(0, types.reshape(-1), torch.ones_like(types.reshape(-1), dtype=torch.float32))
            n_right.index_add_(0, types.reshape(-1), right.reshape(-1).float())
            out["bit_correct"] = n_right
            out["bit_count"] = n_bits
            out["acc_by_type"] = torch.where(
                n_bits > 0, n_right / n_bits.clamp_min(1), torch.full_like(n_bits, float("nan")))
        return out


# --------------------------------------------------------------------------------------------
# Stage B helpers
# --------------------------------------------------------------------------------------------

def instruction_cut(instr_row: torch.Tensor, cut: torch.Tensor) -> torch.Tensor:
    """B x R bool, True at the start row s of every instruction with any row cut.

    Rows with instr_row = -1 (not code, head rows) belong to no instruction and are ignored.
    """
    valid = instr_row >= 0
    src = (cut & valid).long()
    out = torch.zeros_like(src)
    out.scatter_reduce_(1, instr_row.clamp_min(0), src, "amax")
    return out.bool()


def supcon_instr_row(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """instr_row with every row of a cut instruction set to -1; pass this to model.instr_embed.

    supcon_loss also drops cut instructions itself, so the full instr_row would give the same
    loss; this just saves pooling them.
    """
    instr_row = batch["instr_row"]
    icut = instruction_cut(instr_row, batch["cut"])
    row_cut = torch.gather(icut, 1, instr_row.clamp_min(0)) & (instr_row >= 0)
    return torch.where(row_cut, torch.full_like(instr_row, -1), instr_row)


# --------------------------------------------------------------------------------------------
# Stage B losses
# --------------------------------------------------------------------------------------------

def type_loss(logits: torch.Tensor, field_type: torch.Tensor) -> torch.Tensor:
    """L_type: 5-way cross-entropy, mean over all bits (cut instructions included).

    logits B x R x C x P x 5, field_type B x R x C x P.
    """
    with _fp32(logits.device):
        logits = logits.float()
        if field_type.numel() == 0:
            return _zero(logits)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), field_type.reshape(-1))


def start_loss(logits: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """L_start: binary cross-entropy with logits, mean over all rows. logits, start B x R."""
    with _fp32(logits.device):
        logits = logits.float()
        if start.numel() == 0:
            return _zero(logits)
        return F.binary_cross_entropy_with_logits(logits, start.float())


def length_loss(
    logits: torch.Tensor, start: torch.Tensor, length: torch.Tensor,
    instr_row: torch.Tensor, cut: torch.Tensor,
) -> torch.Tensor:
    """L_len: 4-way cross-entropy (class = length - 1), mean over start rows of uncut instructions.

    logits B x R x 4; start, length, instr_row, cut B x R.
    """
    with _fp32(logits.device):
        logits = logits.float()
        sel = (start == 1) & (length > 0) & ~instruction_cut(instr_row, cut)
        if not bool(sel.any()):
            return _zero(logits)
        return F.cross_entropy(logits[sel], length[sel] - 1)


def group_loss(
    g: torch.Tensor,
    field_id: torch.Tensor,
    instr_row: torch.Tensor,
    cut: torch.Tensor,
    delta_v: float = DELTA_V,
    delta_d: float = DELTA_D,
    reg: float = GROUP_REG,
) -> torch.Tensor:
    """L_group: pull + push + reg per instruction, averaged over instructions in the batch.

    g B x R x C x P x W grouping vectors; field_id B x R x C x P; instr_row, cut B x R.
    An instruction is the set of rows sharing (window, instr_row >= 0); its fields are its
    bits with the same field_id >= 0. Cut instructions are excluded. Per instruction with F
    fields, means mu_f:
        pull = 1/F sum_f 1/|f| sum_{i in f} [|mu_f - g_i| - delta_v]_+^2
        push = 1/(F(F-1)) sum_{f != f'} [2 delta_d - |mu_f - mu_f'|]_+^2   (0 when F = 1)
        reg  = reg * 1/F sum_f |mu_f|
    The batch loss is the plain mean of (pull + push + reg) over the instructions that have at
    least one field (every instruction counts once, whatever its size).

    Vectorized: fields are found with one torch.unique over (window, start row, field_id) keys;
    field pairs f < f' of each instruction are enumerated with repeat_interleave (the sum over
    f != f' is twice the sum over f < f').
    """
    with _fp32(g.device):
        g = g.float()
        b, r, c, p, w = g.shape
        inst = torch.arange(b, device=g.device)[:, None] * r + instr_row          # B x R
        keep_row = (instr_row >= 0) & ~torch.gather(
            instruction_cut(instr_row, cut), 1, instr_row.clamp_min(0))
        keep = keep_row[:, :, None, None] & (field_id >= 0)                       # B x R x C x P
        if not bool(keep.any()):
            return _zero(g)
        inst_bits = inst[:, :, None, None].expand_as(field_id)[keep]
        key = inst_bits * _FIELD_KEY + field_id[keep].long()
        vec = g[keep]                                                             # N x W
        fkey, field_of = torch.unique(key, sorted=True, return_inverse=True)      # G fields
        n_fields = fkey.shape[0]
        size = torch.zeros(n_fields, device=g.device).index_add_(
            0, field_of, torch.ones_like(field_of, dtype=torch.float32))
        mu = vec.new_zeros(n_fields, w).index_add_(0, field_of, vec) / size[:, None]
        _, instr_of, fcount = torch.unique_consecutive(
            fkey // _FIELD_KEY, return_inverse=True, return_counts=True)        # per field
        n_instr = fcount.shape[0]
        fc = fcount.float()

        # Pull: per bit hinge, mean within field, mean over the instruction's fields.
        hinge = (_norm(mu[field_of] - vec) - delta_v).clamp_min(0).pow(2)
        pull_f = vec.new_zeros(n_fields).index_add_(0, field_of, hinge) / size
        pull = vec.new_zeros(n_instr).index_add_(0, instr_of, pull_f) / fc

        # Regularizer.
        reg_t = vec.new_zeros(n_instr).index_add_(0, instr_of, _norm(mu)) / fc

        # Push over unordered field pairs within each instruction.
        first_field = torch.cumsum(fcount, 0) - fcount                          # per instr
        j = torch.arange(n_fields, device=g.device) - first_field[instr_of]     # slot in instr
        partners = fcount[instr_of] - 1 - j                                      # later fields
        n_pairs = int(partners.sum())
        push = vec.new_zeros(n_instr)
        if n_pairs > 0:
            a = torch.repeat_interleave(torch.arange(n_fields, device=g.device), partners)
            offset = torch.cumsum(partners, 0) - partners
            bb = a + 1 + (torch.arange(n_pairs, device=g.device) - offset[a])
            ph = (2 * delta_d - _norm(mu[a] - mu[bb])).clamp_min(0).pow(2)
            push = push.index_add(0, instr_of[a], 2 * ph) / (fc * (fc - 1)).clamp_min(1)
        return (pull + push + reg * reg_t).mean()


def supcon_loss(
    z: torch.Tensor,
    instr_batch: torch.Tensor,
    instr_start: torch.Tensor,
    instr_class: torch.Tensor,
    instr_row: torch.Tensor,
    cut: torch.Tensor,
    tau: float = TAU,
) -> torch.Tensor:
    """L_SupCon over instruction embeddings, compared within each window only.

    z N x D unit vectors with their window (instr_batch) and start row (instr_start), as
    returned by model.instr_embed; instr_class, instr_row, cut B x R from the batch.
    Instructions whose start row is cut are dropped first (neither anchors nor candidates).
    For anchor i: P(i) = other kept instructions in the same window with the same class,
    denominator over all other kept instructions in the same window:
        l_i = -1/|P(i)| sum_{p in P(i)} log( exp(z_i.z_p/tau) / sum_{a != i} exp(z_i.z_a/tau) )
    The loss is the mean of l_i over anchors (instructions with |P(i)| >= 1).

    Vectorized by padding each window's instructions to the largest count in the batch:
    a B x n x n similarity tensor with invalid pairs masked out.
    """
    with _fp32(z.device):
        z = z.float()
        bsz, r = instr_class.shape
        if z.shape[0] == 0:
            return _zero(z)
        icut = instruction_cut(instr_row, cut)
        keep = ~icut[instr_batch, instr_start]
        z, wb, ws = z[keep], instr_batch[keep], instr_start[keep]
        if z.shape[0] == 0:
            return _zero(z)
        cls = instr_class[wb, ws]
        # Slot of each instruction within its window (stable sort by window).
        order = torch.argsort(wb, stable=True)
        z, wb, cls = z[order], wb[order], cls[order]
        counts = torch.bincount(wb, minlength=bsz)
        first = torch.cumsum(counts, 0) - counts
        slot = torch.arange(wb.shape[0], device=z.device) - first[wb]
        n = int(counts.max())
        zp = z.new_zeros(bsz, n, z.shape[1])
        zp[wb, slot] = z
        valid = torch.zeros(bsz, n, dtype=torch.bool, device=z.device)
        valid[wb, slot] = True
        cp = torch.full((bsz, n), -1, dtype=cls.dtype, device=z.device)
        cp[wb, slot] = cls
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        cand = valid[:, :, None] & valid[:, None, :] & ~eye                     # a != i
        pos = cand & (cp[:, :, None] == cp[:, None, :])
        npos = pos.sum(-1)                                                       # B x n
        anchor = npos > 0
        if not bool(anchor.any()):
            return _zero(z)
        logits = torch.bmm(zp, zp.transpose(1, 2)) / tau
        # Finite fill (not -inf) so rows with no candidate stay finite in backward.
        logits = logits.masked_fill(~cand, -1e4)
        log_prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        mean_pos = (log_prob * pos).sum(-1) / npos.clamp_min(1)
        return -mean_pos[anchor].mean()


def stage_b_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    delta_v: float = DELTA_V,
    delta_d: float = DELTA_D,
    group_reg: float = GROUP_REG,
    tau: float = TAU,
    supcon_weight: float = SUPCON_WEIGHT,
) -> dict[str, torch.Tensor]:
    """All Stage B terms and the total L_type + L_group + L_start + L_len + 0.5 L_SupCon.

    out: model outputs with keys field_type, grouping, start, length, instr_embed, instr_batch,
    instr_start (run the model with instr_row=supcon_instr_row(batch)). Returns a dict with
    "type", "group", "start", "len", "supcon" and "total", all float32 scalars.
    """
    instr_row, cut = batch["instr_row"], batch["cut"]
    terms = {
        "type": type_loss(out["field_type"], batch["field_type"]),
        "group": group_loss(out["grouping"], batch["field_id"], instr_row, cut,
                            delta_v, delta_d, group_reg),
        "start": start_loss(out["start"], batch["start"]),
        "len": length_loss(out["length"], batch["start"], batch["length"], instr_row, cut),
        "supcon": supcon_loss(out["instr_embed"], out["instr_batch"], out["instr_start"],
                              batch["instr_class"], instr_row, cut, tau),
    }
    terms["total"] = (terms["type"] + terms["group"] + terms["start"] + terms["len"]
                      + supcon_weight * terms["supcon"])
    return terms
