"""Stage B eval metrics with true starts and lengths: type macro-F1, field F1, exact-format rate,
length accuracy and ARI. The C++ core (_native_metrics) is faster; where it declines, numpy runs."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

try:
    from . import _native_metrics as _native_mod  # type: ignore[attr-defined]
except ImportError:
    _native_mod = None

TYPE_CLASSES = 5
NOT_CODE = 4
SCORED_TYPES = (0, 1, 2, 4)
PARCEL_BITS = 16
MAX_PARCELS = 4
MAX_BITS = PARCEL_BITS * MAX_PARCELS
_CHUNK = 2048             # instructions per vectorized block


def _np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def connected_components(adj: np.ndarray) -> np.ndarray:
    """...xn labels (smallest node index of the component) of ...xnxn adjacency."""
    a = np.asarray(adj, dtype=bool)
    n = a.shape[-1]
    a = a | np.swapaxes(a, -1, -2) | np.eye(n, dtype=bool)
    label = np.broadcast_to(np.arange(n, dtype=np.int64), a.shape[:-1]).copy()
    while True:
        new = np.where(a, label[..., None, :], n).min(axis=-1)
        if np.array_equal(new, label):
            return label
        label = new


def _instruction_rows(instr_row: np.ndarray):
    """(window, start row, visible rows) of every instruction."""
    rows = instr_row.shape[1]
    w, r = np.nonzero(instr_row >= 0)
    uniq, counts = np.unique(w * rows + instr_row[w, r], return_counts=True)
    return uniq // rows, uniq % rows, counts


def _gather(per_bit: np.ndarray, w, s, nrows, fill):
    """nx64 values of per_bit (BxRx16[xk]) over rows s..s+nrows-1, fill past them."""
    rows = per_bit.shape[1]
    k = np.arange(MAX_PARCELS)
    r = np.minimum(s[:, None] + k, rows - 1)
    valid = np.repeat(k < nrows[:, None], PARCEL_BITS, axis=1)
    vals = per_bit[w[:, None], r].reshape(len(w), MAX_BITS, *per_bit.shape[3:])
    return np.where(valid.reshape(valid.shape + (1,) * (vals.ndim - 2)), vals, fill), valid


def _decode_chunk(flat, w, s, nrows, threshold):
    vec, valid = _gather(flat, w, s, nrows, 0)
    sq = (vec * vec).sum(-1)
    d2 = sq[:, :, None] + sq[:, None, :] - 2 * np.einsum("nig,njg->nij", vec, vec)
    return connected_components((d2 < threshold * threshold) & valid[:, :, None] & valid[:, None, :])


def _decode_native(flat, ir, w, s, nrows, threshold):
    if _native_mod is None or len(w) == 0:
        return None
    if ir.max() >= ir.shape[1] or (s + np.minimum(nrows, MAX_PARCELS) > ir.shape[1]).any():
        return None
    lab = np.empty((len(w), MAX_BITS), dtype=np.int64)
    amb = np.zeros(len(w), dtype=bool)
    c = np.ascontiguousarray
    if _native_mod.decode_labels(c(flat), c(w), c(s), c(nrows), float(threshold), lab, amb) is None:
        return None
    redo = np.flatnonzero(amb)   # too close to call: numpy decides
    for lo in range(0, len(redo), _CHUNK):
        r = redo[lo:lo + _CHUNK]
        lab[r] = _decode_chunk(flat, w[r], s[r], nrows[r], threshold)
    return lab


def decode_fields(grouping: Any, instr_row: Any, threshold: float = 1.0) -> np.ndarray:
    """BxRx4x4 field labels: within an instruction, bits closer than threshold are joined
    (connected components); -1 on rows owned by no instruction."""
    g = _np(grouping).astype(np.float32)
    ir = _np(instr_row).astype(np.int64)
    b, rows = ir.shape
    out = np.full((b, rows, PARCEL_BITS), -1, dtype=np.int64)
    w, s, nrows = _instruction_rows(ir)
    flat = g.reshape(b, rows, PARCEL_BITS, -1)
    labels = _decode_native(flat, ir, w, s, nrows, threshold)
    for lo in range(0, len(w), _CHUNK):
        sl = slice(lo, lo + _CHUNK)
        lab = _decode_chunk(flat, w[sl], s[sl], nrows[sl], threshold) if labels is None else labels[sl]
        for k in range(MAX_PARCELS):
            ok = k < nrows[sl]
            out[w[sl][ok], s[sl][ok] + k] = lab[ok, PARCEL_BITS * k:PARCEL_BITS * (k + 1)]
    return out.reshape(b, rows, 4, 4)


def _canon(lab, valid):
    """Index of the first bit with the same label (MAX_BITS outside the instruction)."""
    first = ((lab[:, :, None] == lab[:, None, :]) & valid[:, None, :]).argmax(axis=2)
    return np.where(valid, first, MAX_BITS)


def _majority(canon, ptype, valid):
    """Majority predicted type of each bit's field (ties: lowest type)."""
    n = len(canon)
    i = np.repeat(np.arange(n), MAX_BITS).reshape(n, MAX_BITS)
    idx = ((i * (MAX_BITS + 1) + canon) * TYPE_CLASSES + ptype)[valid]
    counts = np.bincount(idx, minlength=n * (MAX_BITS + 1) * TYPE_CLASSES)
    maj = counts.reshape(n, MAX_BITS + 1, TYPE_CLASSES).argmax(axis=2)
    return np.where(valid, np.take_along_axis(maj, canon, axis=1), NOT_CODE)


def _field_scores(ct, tt, cp, pt):
    """Per instruction: (matched fields, predicted fields, true fields)."""
    pos = np.arange(MAX_BITS)
    same = ((ct[:, None, :] == pos[None, :, None]) == (cp[:, None, :] == pos[None, :, None])).all(axis=2)
    return ((ct == pos) & same & (tt == pt)).sum(1), (cp == pos).sum(1), (ct == pos).sum(1)


def _layout_keys(length, canon, ftype):
    arr = np.ascontiguousarray(np.concatenate([length[:, None], canon, ftype], axis=1).astype(np.uint8))
    return arr.view(np.dtype((np.void, arr.shape[1]))).ravel()


def _mode(group, ids):
    """Per group: (group, most common id, whether strictly most common); ties give the smallest."""
    pairs, counts = np.unique(np.stack([group, ids], 1), axis=0, return_counts=True)
    order = np.lexsort((pairs[:, 1], -counts, pairs[:, 0]))
    pairs, counts = pairs[order], counts[order]
    first = np.ones(len(pairs), dtype=bool)
    first[1:] = pairs[1:, 0] != pairs[:-1, 0]
    top = np.flatnonzero(first)
    nxt = np.minimum(top + 1, len(pairs) - 1)
    tie = (top + 1 < len(pairs)) & ~first[nxt] & (counts[nxt] == counts[top])
    return pairs[top, 0], pairs[top, 1], ~tie


def _votes(group, true_id, pred_id) -> tuple[int, int]:
    """(formats, correct): a format is right when its strict majority prediction is its true layout."""
    if len(group) == 0:
        return 0, 0
    _, t_mode, _ = _mode(group, true_id)
    _, p_mode, strict = _mode(group, pred_id)
    return len(t_mode), int((strict & (p_mode == t_mode)).sum())


def _score_instructions_py(ft, fid, pt, pf, w, s, L):
    tp = npred = ntrue = 0
    keys_t, keys_p = [], []
    for lo in range(0, len(w), _CHUNK):
        sl = slice(lo, lo + _CHUNK)
        tt, valid = _gather(ft, w[sl], s[sl], L[sl], NOT_CODE)
        tid, _ = _gather(fid, w[sl], s[sl], L[sl], -1)
        pty, _ = _gather(pt, w[sl], s[sl], L[sl], NOT_CODE)
        pfl, _ = _gather(pf, w[sl], s[sl], L[sl], -1)
        ct, cp = _canon(tid, valid), _canon(pfl, valid)
        ptf = _majority(cp, pty, valid)
        t, p, n = _field_scores(ct, tt, cp, ptf)
        tp, npred, ntrue = tp + int(t.sum()), npred + int(p.sum()), ntrue + int(n.sum())
        keys_t.append(_layout_keys(L[sl], ct, tt))
        keys_p.append(_layout_keys(L[sl], cp, ptf))
    if len(w):
        _, ids = np.unique(np.concatenate(keys_t + keys_p), return_inverse=True)
        t_id, p_id = ids[:len(w)], ids[len(w):]
    else:
        t_id = p_id = np.zeros(0, dtype=np.int64)
    return (tp, npred, ntrue), _votes(w * (1 << 20) + t_id, t_id, p_id)


def adjusted_rand_index(a: Any, b: Any) -> float:
    x, y = _np(a).ravel(), _np(b).ravel()
    n = len(x)
    if n < 2:
        return 1.0
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    _, nij = np.unique(xi.astype(np.int64) * (yi.max() + 1) + yi, return_counts=True)
    c2 = lambda v: float((np.asarray(v, dtype=np.float64) * (np.asarray(v) - 1) / 2).sum())  # noqa: E731
    sa, sb = c2(np.bincount(xi)), c2(np.bincount(yi))
    expected = sa * sb / c2(n)
    top = (sa + sb) / 2
    return 1.0 if top == expected else (c2(nij) - expected) / (top - expected)


def _threshold_clusters(z: np.ndarray, min_cos: float = 0.5) -> np.ndarray:
    z = z.astype(np.float64)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    return connected_components((z @ z.T) >= min_cos)


def clusters_from_embeddings(emb: Any, win: Any, row: Any, shape: tuple[int, int]) -> np.ndarray:
    """BxR cluster ids: per window, components of cosine >= 0.5 between instruction embeddings."""
    z, wi, ri = _np(emb), _np(win).astype(np.int64), _np(row).astype(np.int64)
    out = np.full(shape, -1, dtype=np.int64)
    windows = np.unique(wi)
    if _native_mod is not None and z.ndim == 2 and z.dtype in (np.float32, np.float64):
        c = np.ascontiguousarray
        left = _native_mod.cluster_windows(c(z), c(wi), c(ri), out, 0.5)
        if left is not None:
            windows = np.asarray(left, dtype=np.int64)
    for w in windows:
        sel = wi == w
        out[w, ri[sel]] = _threshold_clusters(z[sel])
    return out


def score_batch(batch: Mapping[str, Any], pred_type: Any, pred_field: Any, pred_length: Any,
                pred_cluster: Any) -> dict[str, Any]:
    """Counts for one batch; pred_type BxRx4x4 types, pred_length BxRx4 logits."""
    ft = _np(batch["field_type"]).astype(np.int64)
    b, rows = ft.shape[:2]
    ft = ft.reshape(b, rows, PARCEL_BITS)
    pt = _np(pred_type).astype(np.int64).reshape(b, rows, PARCEL_BITS)
    fid = _np(batch["field_id"]).astype(np.int64).reshape(b, rows, PARCEL_BITS)
    pf = _np(pred_field).astype(np.int64).reshape(b, rows, PARCEL_BITS)
    length = _np(batch["length"]).astype(np.int64)
    klass = _np(batch["instr_class"]).astype(np.int64)
    w, s = np.nonzero((_np(batch["start"]) == 1) & ~_np(batch["cut"]).astype(bool))
    L = length[w, s]
    c = np.ascontiguousarray
    res = None
    if _native_mod is not None and len(w):
        res = _native_mod.score_instructions(c(ft), c(fid), c(pt), c(pf), c(w), c(s), c(L), c(klass[w, s]))
    if res is not None:
        (tp, _), (npred, _), (ntrue, _), _, ef, _, _ = res
        field, exact = (tp, npred, ntrue), tuple(ef[:2])
    else:
        field, exact = _score_instructions_py(ft, fid, pt, pf, w, s, L)
    pc = _np(pred_cluster).astype(np.int64)
    ari = _native_mod.ari_sum(c(pc[w, s]), c(klass[w, s]), c(w), b) if _native_mod is not None else None
    if ari is None:
        total, used, skipped = 0.0, 0, 0
        for win in range(b):
            sel = w == win
            if sel.sum() < 2:
                skipped += 1
                continue
            total += adjusted_rand_index(pc[win, s[sel]], klass[win, s[sel]])
            used += 1
        ari = (total, used, skipped)
    pl = _np(pred_length).argmax(-1) + 1
    conf = np.bincount((ft * TYPE_CLASSES + pt).ravel(), minlength=TYPE_CLASSES ** 2)
    return {"confusion": conf.reshape(TYPE_CLASSES, TYPE_CLASSES), "field": field, "exact_format": exact,
            "length": (int((pl[w, s] == L).sum()), len(w)), "ari": tuple(ari)}


def _macro_f1(conf: np.ndarray) -> float | None:
    """Mean F1 over the scored types that occur (true or predicted)."""
    f1s = []
    for k in SCORED_TYPES:
        pred, true = conf[:, k].sum(), conf[k].sum()
        if not (pred or true):
            continue
        p = conf[k, k] / pred if pred else 0.0
        r = conf[k, k] / true if true else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s)) if f1s else None


def _div(a, b) -> float | None:
    return a / b if b else None


class MetricAccumulator:
    """score_batch counts per level; result() gives the headline numbers per level."""

    def __init__(self) -> None:
        self.levels: dict[int, dict[str, Any]] = {}

    def add(self, batch, pred_type, pred_field, pred_length, pred_cluster) -> None:
        lv = _np(batch["level"]).astype(np.int64).ravel()
        for level in np.unique(lv):
            ix = np.flatnonzero(lv == level)
            sub = {k: _np(v)[ix] for k, v in batch.items()}
            self.add_counts(int(level), score_batch(sub, *(_np(x)[ix] for x in
                                                           (pred_type, pred_field, pred_length, pred_cluster))))

    def add_counts(self, level: int, counts: Mapping[str, Any]) -> None:
        acc = self.levels.get(level)
        if acc is None:
            self.levels[level] = dict(counts)
            return
        for k, v in counts.items():
            acc[k] = acc[k] + v if k == "confusion" else tuple(a + b for a, b in zip(acc[k], v))

    def pooled(self) -> MetricAccumulator:
        out = MetricAccumulator()
        for counts in self.levels.values():
            out.add_counts(-1, counts)
        return out

    def result(self) -> dict[str, dict[str, float | None]]:
        out = {}
        for level, a in sorted(self.levels.items()):
            tp, npred, ntrue = a["field"]
            p, r = (tp / npred if npred else 0.0), (tp / ntrue if ntrue else 0.0)
            out[f"L{level}"] = {"type_macro_f1": _macro_f1(a["confusion"]),
                                "field_f1": 2 * p * r / (p + r) if p + r else 0.0,
                                "exact_format": _div(a["exact_format"][1], a["exact_format"][0]),
                                "length_acc": _div(*a["length"]),
                                "ari": _div(a["ari"][0], a["ari"][1])}
        return out
