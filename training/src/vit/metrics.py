"""Stage B eval metrics with true starts and lengths, scored by the C++ core (_native_metrics);
numpy decides only the cases the core leaves as too close to call."""
from __future__ import annotations

import numpy as np

try:
    from . import _native_metrics as _native_mod  # type: ignore[attr-defined]
except ImportError:
    _native_mod = None

TYPE_CLASSES = 5
SCORED_TYPES = (0, 1, 2, 4)
PARCEL_BITS = 16
MAX_PARCELS = 4
MAX_BITS = PARCEL_BITS * MAX_PARCELS
_c = np.ascontiguousarray


def _native():
    if _native_mod is None:
        raise RuntimeError("vit._native_metrics not built: python setup.py build_ext --inplace")
    return _native_mod


def connected_components(adj: np.ndarray) -> np.ndarray:
    """...xn labels (smallest node index of the component) of ...xnxn adjacency."""
    n = adj.shape[-1]
    a = adj | np.swapaxes(adj, -1, -2) | np.eye(n, dtype=bool)
    label = np.broadcast_to(np.arange(n, dtype=np.int64), a.shape[:-1]).copy()
    while True:
        new = np.where(a, label[..., None, :], n).min(axis=-1)
        if np.array_equal(new, label):
            return label
        label = new


def _decode_numpy(flat, w, s, nrows, threshold):
    """Field labels of the given instructions from their nx64 grouping vectors."""
    rows = flat.shape[1]
    k = np.arange(MAX_PARCELS)
    valid = np.repeat(k < nrows[:, None], PARCEL_BITS, axis=1)
    vec = flat[w[:, None], np.minimum(s[:, None] + k, rows - 1)].reshape(len(w), MAX_BITS, -1)
    vec = np.where(valid[..., None], vec, 0)
    sq = (vec * vec).sum(-1)
    d2 = sq[:, :, None] + sq[:, None, :] - 2 * np.einsum("nig,njg->nij", vec, vec)
    return connected_components((d2 < threshold * threshold) & valid[:, :, None] & valid[:, None, :])


def decode_fields(grouping, instr_row, threshold: float = 1.0) -> np.ndarray:
    """BxRx4x4 field labels: within an instruction, bits closer than threshold are joined; -1 on
    rows owned by no instruction."""
    ir = np.asarray(instr_row, dtype=np.int64)
    b, rows = ir.shape
    flat = np.asarray(grouping, dtype=np.float32).reshape(b, rows, PARCEL_BITS, -1)
    bw, br = np.nonzero(ir >= 0)
    uniq, nrows = np.unique(bw * rows + ir[bw, br], return_counts=True)
    w, s = uniq // rows, uniq % rows
    out = np.full((b, rows, PARCEL_BITS), -1, dtype=np.int64)
    if not len(w):
        return out.reshape(b, rows, 4, 4)
    lab = np.empty((len(w), MAX_BITS), dtype=np.int64)
    amb = np.zeros(len(w), dtype=bool)
    if _native().decode_labels(_c(flat), _c(w), _c(s), _c(nrows), float(threshold), lab, amb) is None:
        amb[:] = True
    redo = np.flatnonzero(amb)
    for lo in range(0, len(redo), 2048):
        r = redo[lo:lo + 2048]
        lab[r] = _decode_numpy(flat, w[r], s[r], nrows[r], threshold)
    for k in range(MAX_PARCELS):
        ok = k < nrows
        out[w[ok], s[ok] + k] = lab[ok, PARCEL_BITS * k:PARCEL_BITS * (k + 1)]
    return out.reshape(b, rows, 4, 4)


def clusters_from_embeddings(emb, win, row, shape: tuple[int, int]) -> np.ndarray:
    """BxR cluster ids: per window, components of cosine >= 0.5 between instruction embeddings."""
    z, wi, ri = np.asarray(emb, dtype=np.float32), np.asarray(win, np.int64), np.asarray(row, np.int64)
    out = np.full(shape, -1, dtype=np.int64)
    left = _native().cluster_windows(_c(z), _c(wi), _c(ri), out, 0.5)
    for w in np.unique(wi) if left is None else left:
        sel = wi == w
        zw = z[sel].astype(np.float64)
        zw /= np.maximum(np.linalg.norm(zw, axis=1, keepdims=True), 1e-12)
        out[w, ri[sel]] = connected_components((zw @ zw.T) >= 0.5)
    return out


def score_batch(batch, pred_type, pred_field, pred_length, pred_cluster) -> dict:
    """Counts for one batch; pred_type BxRx4x4 types, pred_length BxRx4 logits."""
    i64 = lambda x: np.asarray(x).astype(np.int64)  # noqa: E731
    ft = i64(batch["field_type"])
    b, rows = ft.shape[:2]
    ft, pt, fid, pf = (i64(x).reshape(b, rows, PARCEL_BITS)
                       for x in (ft, pred_type, batch["field_id"], pred_field))
    length, klass = i64(batch["length"]), i64(batch["instr_class"])
    w, s = np.nonzero((np.asarray(batch["start"]) == 1) & ~np.asarray(batch["cut"]).astype(bool))
    L = length[w, s]
    field, exact, ari = ((0, 0, 0), (0, 0), (0.0, 0, b))
    if len(w):
        res = _native().score_instructions(_c(ft), _c(fid), _c(pt), _c(pf), _c(w), _c(s), _c(L), _c(klass[w, s]))
        (tp, _), (npred, _), (ntrue, _), _, ef, _, _ = res
        field, exact = (tp, npred, ntrue), tuple(ef[:2])
        ari = _native().ari_sum(_c(i64(pred_cluster)[w, s]), _c(klass[w, s]), _c(w), b)
    pl = np.asarray(pred_length).argmax(-1) + 1
    conf = np.bincount((ft * TYPE_CLASSES + pt).ravel(), minlength=TYPE_CLASSES ** 2)
    return {"confusion": conf.reshape(TYPE_CLASSES, TYPE_CLASSES), "field": field, "exact_format": exact,
            "length": (int((pl[w, s] == L).sum()), len(w)), "ari": tuple(ari)}


def _macro_f1(conf: np.ndarray) -> float | None:
    """Mean F1 over the scored types that occur (true or predicted)."""
    f1s = []
    for k in SCORED_TYPES:
        pred, true = conf[:, k].sum(), conf[k].sum()
        if pred or true:
            f1s.append(2 * conf[k, k] / (pred + true))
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
