"""Stage B eval metrics with true starts and lengths (numpy)."""
from __future__ import annotations

import numpy as np

TYPE_CLASSES = 5
SCORED_TYPES = (0, 1, 2, 4)
NOT_CODE = 4
PARCEL_BITS = 16
MAX_PARCELS = 4
MAX_BITS = PARCEL_BITS * MAX_PARCELS
CHUNK = 2048


def connected_components(adj: np.ndarray) -> np.ndarray:
    """...xn labels (smallest node index of the component) of ...xnxn adjacency."""
    reach = (adj | np.swapaxes(adj, -1, -2) | np.eye(adj.shape[-1], dtype=bool)).astype(np.float32)
    while True:   # transitive closure by squaring; counts <= 64 are exact in float32
        new = (reach @ reach > 0).astype(np.float32)
        if np.array_equal(new, reach):
            return reach.argmax(-1)
        reach = new


def decode_fields(grouping, instr_row, threshold=1.0):
    """BxRx4x4 field labels: within an instruction, bits closer than threshold are joined; -1 on
    rows owned by no instruction. A sequence of thresholds gives a list of label arrays."""
    ths = [threshold] if np.isscalar(threshold) else list(threshold)
    ir = np.asarray(instr_row, dtype=np.int64)
    b, rows = ir.shape
    flat = np.asarray(grouping, dtype=np.float32).reshape(b, rows, PARCEL_BITS, -1)
    bw, br = np.nonzero(ir >= 0)
    uniq, nrows = np.unique(bw * rows + ir[bw, br], return_counts=True)
    w, s, m = uniq // rows, uniq % rows, np.minimum(nrows, MAX_PARCELS)
    outs = [np.full((b, rows, PARCEL_BITS), -1, dtype=np.int64) for _ in ths]
    for size in range(1, MAX_PARCELS + 1):   # instructions of `size` rows: only their 16 x size bits
        idx = np.flatnonzero(m == size)
        for lo in range(0, len(idx), CHUNK):
            cw, cs = w[idx[lo:lo + CHUNK]], s[idx[lo:lo + CHUNK]]
            vec = flat[cw[:, None], cs[:, None] + np.arange(size)].reshape(len(cw), PARCEL_BITS * size, -1)
            sq = (vec * vec).sum(-1)
            d2 = sq[:, :, None] + sq[:, None, :] - 2 * np.einsum("nig,njg->nij", vec, vec)
            for out, th in zip(outs, ths):
                lab = connected_components(d2 < th * th)
                for k in range(size):
                    out[cw, cs + k] = lab[:, PARCEL_BITS * k:PARCEL_BITS * (k + 1)]
    outs = [o.reshape(b, rows, 4, 4) for o in outs]
    return outs[0] if np.isscalar(threshold) else outs


def clusters_from_embeddings(emb, win, row, shape: tuple[int, int]) -> np.ndarray:
    """BxR cluster ids: per window, components of cosine >= 0.5 between instruction embeddings."""
    z, wi, ri = np.asarray(emb), np.asarray(win, np.int64), np.asarray(row, np.int64)
    out = np.full(shape, -1, dtype=np.int64)
    for w in np.unique(wi):
        sel = wi == w
        zw = z[sel].astype(np.float64)
        zw /= np.maximum(np.linalg.norm(zw, axis=1, keepdims=True), 1e-12)
        out[w, ri[sel]] = connected_components((zw @ zw.T) >= 0.5)
    return out


def _canon(lab):
    """Index of the first bit with the same label."""
    return (lab[:, :, None] == lab[:, None, :]).argmax(axis=2)


def _majority(canon, ptype):
    """Majority predicted type of each bit's field (ties: lowest type)."""
    n, nb = canon.shape
    idx = (np.arange(n)[:, None] * nb + canon) * TYPE_CLASSES + ptype
    maj = np.bincount(idx.ravel(), minlength=n * nb * TYPE_CLASSES).reshape(n, nb, TYPE_CLASSES).argmax(axis=2)
    return np.take_along_axis(maj, canon, axis=1)


def _score_instructions(ft, fid, pt, pf, w, s, L):
    """(matched, predicted, true) fields and (formats, correct) exact-format votes; a format (window,
    true layout) is right when its strict majority predicted layout is the true one."""
    if not len(w):
        return (0, 0, 0), (0, 0)
    tp = npred = ntrue = 0
    keys = np.zeros((2, len(w), 1 + 2 * MAX_BITS), dtype=np.uint8)   # length, canon, type (true; pred)
    keys[:, :, 0] = L
    keys[:, :, 1:1 + MAX_BITS], keys[:, :, 1 + MAX_BITS:] = MAX_BITS, NOT_CODE
    m = np.minimum(L, MAX_PARCELS)
    for size in range(1, MAX_PARCELS + 1):   # instructions of `size` rows: only their 16 x size bits
        idx = np.flatnonzero(m == size)
        nb = PARCEL_BITS * size
        for lo in range(0, len(idx), CHUNK):
            ix = idx[lo:lo + CHUNK]
            r = np.minimum(s[ix, None] + np.arange(size), ft.shape[1] - 1)
            tt, tid, pty, pfl = (x[w[ix, None], r].reshape(len(ix), nb) for x in (ft, fid, pt, pf))
            ct, cp = _canon(tid), _canon(pfl)
            ptf = _majority(cp, pty)
            pos = np.arange(nb)
            same = ((ct[:, None, :] == pos[None, :, None]) == (cp[:, None, :] == pos[None, :, None])).all(axis=2)
            tp += int(((ct == pos) & same & (tt == ptf)).sum())
            npred, ntrue = npred + int((cp == pos).sum()), ntrue + int((ct == pos).sum())
            for k, (c, t) in enumerate(((ct, tt), (cp, ptf))):
                keys[k, ix, 1:1 + nb], keys[k, ix, 1 + MAX_BITS:1 + MAX_BITS + nb] = c, t
    flat = keys.reshape(2 * len(w), -1)
    _, ids = np.unique(flat.view(np.dtype((np.void, flat.shape[1]))).ravel(), return_inverse=True)
    t_id, p_id = ids[:len(w)], ids[len(w):]
    group = w * (1 << 20) + t_id
    formats = len(np.unique(group))
    pairs, counts = np.unique(np.stack([group, p_id], 1), axis=0, return_counts=True)
    order = np.lexsort((-counts, pairs[:, 0]))
    pairs, counts = pairs[order], counts[order]
    first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
    top = np.flatnonzero(first)
    nxt = np.minimum(top + 1, len(pairs) - 1)
    tie = (top + 1 < len(pairs)) & ~first[nxt] & (counts[nxt] == counts[top])
    correct = int((~tie & (pairs[top, 1] == pairs[top, 0] % (1 << 20))).sum())
    return (tp, npred, ntrue), (formats, correct)


def _c2(v) -> float:
    v = np.asarray(v, dtype=np.float64)
    return float((v * (v - 1) / 2).sum())


def adjusted_rand_index(x, y) -> float:
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    _, nij = np.unique(xi * (yi.max() + 1) + yi, return_counts=True)
    sa, sb = _c2(np.bincount(xi)), _c2(np.bincount(yi))
    expected = sa * sb / _c2(len(x))
    top = (sa + sb) / 2
    return 1.0 if top == expected else (_c2(nij) - expected) / (top - expected)


def score_batch(batch, pred_type, pred_field, pred_length, pred_cluster) -> dict:
    """Counts for one batch; pred_type BxRx4x4 types, pred_length BxRx4 logits."""
    i64 = lambda x: np.asarray(x).astype(np.int64)  # noqa: E731
    ft = i64(batch["field_type"])
    b, rows = ft.shape[:2]
    ft, pt, fid, pf = (i64(x).reshape(b, rows, PARCEL_BITS)
                       for x in (ft, pred_type, batch["field_id"], pred_field))
    length, klass, pc = i64(batch["length"]), i64(batch["instr_class"]), i64(pred_cluster)
    w, s = np.nonzero((np.asarray(batch["start"]) == 1) & ~np.asarray(batch["cut"]).astype(bool))
    L = length[w, s]
    field, exact = _score_instructions(ft, fid, pt, pf, w, s, L)
    total, used = 0.0, 0
    for win in range(b):
        sel = w == win
        if sel.sum() >= 2:
            total += adjusted_rand_index(pc[win, s[sel]], klass[win, s[sel]])
            used += 1
    pl = np.asarray(pred_length).argmax(-1) + 1
    conf = np.bincount((ft * TYPE_CLASSES + pt).ravel(), minlength=TYPE_CLASSES ** 2)
    return {"confusion": conf.reshape(TYPE_CLASSES, TYPE_CLASSES), "field": field, "exact_format": exact,
            "length": (int((pl[w, s] == L).sum()), len(w)), "ari": (total, used, b - used)}


def _macro_f1(conf: np.ndarray) -> float | None:
    """Mean F1 over the scored types that occur (true or predicted)."""
    f1s = [2 * conf[k, k] / (conf[:, k].sum() + conf[k].sum()) for k in SCORED_TYPES
           if conf[:, k].sum() or conf[k].sum()]
    return float(np.mean(f1s)) if f1s else None


def _div(a, b) -> float | None:
    return a / b if b else None


class MetricAccumulator:
    """score_batch counts per level; result() gives the headline numbers per level and "all"."""

    def __init__(self) -> None:
        self.levels: dict[str, dict] = {}

    def add(self, batch, pred_type, pred_field, pred_length, pred_cluster) -> None:
        lv = np.asarray(batch["level"]).astype(np.int64).ravel()
        for level in np.unique(lv):
            ix = np.flatnonzero(lv == level)
            counts = score_batch({k: np.asarray(v)[ix] for k, v in batch.items()},
                                 *(np.asarray(x)[ix] for x in (pred_type, pred_field, pred_length, pred_cluster)))
            for key in (f"L{level}", "all"):
                self.add_counts(key, counts)

    def add_counts(self, key: str, counts: dict) -> None:
        acc = self.levels.setdefault(key, {})
        for k, v in counts.items():
            acc[k] = v if k not in acc else (acc[k] + v if k == "confusion" else
                                             tuple(a + b for a, b in zip(acc[k], v)))

    def merge(self, other_levels: dict) -> None:
        for key, counts in other_levels.items():
            self.add_counts(key, counts)

    def result(self) -> dict[str, dict[str, float | None]]:
        out = {}
        for key in sorted(self.levels, key=lambda k: (k == "all", k)):
            a = self.levels[key]
            tp, npred, ntrue = a["field"]
            out[key] = {"type_macro_f1": _macro_f1(a["confusion"]),
                        "field_f1": 2 * tp / (npred + ntrue) if npred + ntrue else 0.0,
                        "exact_format": _div(a["exact_format"][1], a["exact_format"][0]),
                        "length_acc": _div(*a["length"]),
                        "ari": _div(a["ari"][0], a["ari"][1])}
        return out
