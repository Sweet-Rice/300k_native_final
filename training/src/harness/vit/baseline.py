"""B0, the bit-statistics baseline (evaluation.md): no learning, per-window statistics only.

"Per-column entropy across rows and mutual information between columns, thresholded into fields."
B0 is given the true instruction boundaries (``length`` and ``instr_row``; there is no segmenter
yet) and the window's bits. It never reads ``field_type``, ``field_id``,
``instr_class`` or ``level``. Per window:

1. **Align.** The window's instructions are grouped by length (1-4 parcels) and each becomes a
   0/1 vector over its bit positions (16 per parcel, grid bit order). Columns = bit positions,
   rows = instructions.
2. **Group instructions (a decoding tree).** Starting from all instructions of one length, a node
   is split on the bit position that carries the most information about the other positions:
   the position j maximizing ``sum_k MI(j, k)`` (mutual information in bits over the node's
   instructions), divided by the position's own entropy ``H_j`` when ``split_score`` is
   ``"gain_ratio"`` (as in C4.5; this keeps high-entropy immediate bits from winning). Splitting
   stops when a node has fewer than ``min_split`` instructions or the best score is below
   ``split_gain``. Leaves stand in for instruction classes; the split
   positions on a leaf's path act as its decoding (opcode) bits.
3. **Fixed bits.** A leaf's statistics come from the leaf, or from its nearest ancestor with at
   least ``min_stats`` instructions when the leaf is smaller. Fixed = the path's split positions
   plus every position whose entropy is at most ``fixed_entropy`` bits.
4. **Variable fields.** Remaining positions are joined when their normalized mutual information
   ``MI(j, k) / min(H_j, H_k)`` is at least ``field_nmi``, or at least ``adjacent_nmi`` for
   neighboring positions (j, j+1); fields are the connected components. Fixed positions form one
   field, or one field per contiguous run when ``fixed_runs``.
5. **Register or immediate.** A variable field of width ``reg_min_width``..``reg_max_width`` whose
   value entropy is at least ``reg_min_entropy`` of its maximum (``min(width, log2 n)`` bits) is
   a register; every other variable field is an immediate.
6. **Not-code.** Rows owned by no instruction (``instr_row`` = -1: not-code rows and the head
   rows of instructions begun before their chunk) are predicted not-code.

Instructions cut by a window or chunk edge (fewer visible rows than their length) descend the
tree only while the split position is visible and take that node's layout.

Clusters (for the clustering ARI) are the leaves of a second tree grown the same way with
``cluster_split_gain`` in place of ``split_gain``: the layout search favors few, large groups
(good statistics), while matching ``instr_class`` needs finer groups. Both are plain thresholds
on the same per-window statistics. B0 makes no length prediction: it is given the true
lengths, so length accuracy is n/a for it.

Thresholds were chosen by grid search on a sample of the ``train`` split only
(``scripts/eval_b0.py --tune``); ``DEFAULT_PARAMS`` holds the chosen values.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping

import numpy as np

__all__ = ["B0Params", "DEFAULT_PARAMS", "predict_batch", "predict_window"]

FIXED, REGISTER, IMMEDIATE, NOT_CODE = 0, 1, 2, 4
PARCEL_BITS = 16
_LOG2_EPS = 1e-12


@dataclass(frozen=True)
class B0Params:
    """B0 hyperparameters (see the module docstring). Entropies and MI are in bits."""

    split_score: str = "mi_sum"
    min_split: int = 2
    split_gain: float = 6.0
    min_stats: int = 2
    fixed_entropy: float = 0.4
    field_nmi: float = 0.9
    adjacent_nmi: float = 0.0
    fixed_runs: bool = True
    reg_min_width: int = 2
    reg_max_width: int = 8
    reg_min_entropy: float = 0.1
    cluster_split_gain: float = 1.5

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_PARAMS = B0Params()


def _entropy(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(q * np.log2(np.maximum(q, _LOG2_EPS)) + (1 - q) * np.log2(np.maximum(1 - q, _LOG2_EPS)))
    return np.where((q <= 0) | (q >= 1), 0.0, h)


def _stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-position entropy H (P) and pairwise mutual information MI (P×P), bits, for 0/1 rows."""
    n = len(x)
    xf = x.astype(np.float64)
    p1 = xf.mean(axis=0)
    p11 = (xf.T @ xf) / n
    pj, pk = p1[:, None], p1[None, :]
    joint = (p11, pj - p11, pk - p11, 1 - pj - pk + p11)
    marg = ((pj, pk), (pj, 1 - pk), (1 - pj, pk), (1 - pj, 1 - pk))
    mi = np.zeros_like(p11)
    for pab, (pa, pb) in zip(joint, marg):
        pab = np.maximum(pab, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = pab * np.log2(np.maximum(pab, _LOG2_EPS) / np.maximum(pa * pb, _LOG2_EPS))
        mi += np.where(pab > 0, term, 0.0)
    mi = np.maximum(mi, 0.0)
    np.fill_diagonal(mi, 0.0)
    return _entropy(p1), mi


@dataclass
class _Node:
    members: np.ndarray                 # row indices into the length class matrix
    path: tuple[int, ...]               # split positions from the root
    parent: "_Node | None"
    split: int = -1                     # position split on (-1 = leaf)
    children: dict[int, "_Node"] = field(default_factory=dict)
    leaf_id: int = -1
    _stats: tuple[np.ndarray, np.ndarray] | None = None
    _layout: tuple[np.ndarray, np.ndarray] | None = None


class _Tree:
    """Decoding tree and per-node layouts for the instructions of one length."""

    def __init__(self, x: np.ndarray, params: B0Params):
        self.x = x
        self.params = params
        self.width = x.shape[1]
        self.root = _Node(np.arange(len(x)), (), None)
        self.leaves: list[_Node] = []
        self._grow(self.root)

    def stats(self, node: _Node) -> tuple[np.ndarray, np.ndarray]:
        if node._stats is None:
            node._stats = _stats(self.x[node.members])
        return node._stats

    def _grow(self, node: _Node) -> None:
        p = self.params
        if len(node.members) >= max(p.min_split, 2):
            h, mi = self.stats(node)
            score = mi.sum(axis=1)
            if p.split_score == "gain_ratio":
                score = score / np.maximum(h, _LOG2_EPS)
            score = np.where(h > 0, score, -1.0)
            j = int(score.argmax())
            if score[j] >= p.split_gain and h[j] > 0:
                node.split = j
                col = self.x[node.members, j]
                for v in (0, 1):
                    child = _Node(node.members[col == v], node.path + (j,), node)
                    node.children[v] = child
                    self._grow(child)
                return
        node.leaf_id = len(self.leaves)
        self.leaves.append(node)

    def descend(self, bits: np.ndarray, visible: int) -> _Node:
        """Node reached by an instruction whose first ``visible`` positions are known."""
        node = self.root
        while node.split >= 0 and node.split < visible:
            node = node.children[int(bits[node.split])]
        return node

    def layout(self, node: _Node) -> tuple[np.ndarray, np.ndarray]:
        """(type per position, field label per position = first position of its field)."""
        if node._layout is not None:
            return node._layout
        p = self.params
        stat = node
        while len(stat.members) < p.min_stats and stat.parent is not None:
            stat = stat.parent
        h, mi = self.stats(stat)
        width = self.width
        fixed = h <= p.fixed_entropy
        fixed[list(node.path)] = True
        var = ~fixed
        with np.errstate(divide="ignore", invalid="ignore"):
            nmi = mi / np.minimum(h[:, None], h[None, :])
        nmi = np.where(np.isfinite(nmi), nmi, 0.0)
        adj = (nmi >= p.field_nmi) & var[:, None] & var[None, :]
        pos = np.arange(width - 1)
        near = var[pos] & var[pos + 1] & (nmi[pos, pos + 1] >= p.adjacent_nmi)
        adj[pos[near], pos[near] + 1] = True
        if p.fixed_runs:
            run = fixed[pos] & fixed[pos + 1]
            adj[pos[run], pos[run] + 1] = True
        else:
            adj |= fixed[:, None] & fixed[None, :]
        label = _components(adj)
        ftype = np.full(width, FIXED, dtype=np.int64)
        xs = self.x[stat.members]
        n = len(xs)
        for first in np.unique(label[var]):
            bits = np.flatnonzero(label == first)
            w = len(bits)
            values = (xs[:, bits].astype(np.int64) << np.arange(w)).sum(axis=1)
            _, counts = np.unique(values, return_counts=True)
            q = counts / n
            hv = float(-(q * np.log2(q)).sum())
            top = min(float(w), np.log2(n)) if n > 1 else 0.0
            is_reg = (p.reg_min_width <= w <= p.reg_max_width and top > 0
                      and hv >= p.reg_min_entropy * top)
            ftype[bits] = REGISTER if is_reg else IMMEDIATE
        node._layout = (ftype, label)
        return node._layout


def _components(adj: np.ndarray) -> np.ndarray:
    """Connected components (smallest member index) of a P×P adjacency."""
    a = adj | adj.T | np.eye(len(adj), dtype=bool)
    label = np.arange(len(adj))
    while True:
        new = np.where(a, label[None, :], len(adj)).min(axis=1)
        if np.array_equal(new, label):
            return label
        label = new


def predict_window(bits01: np.ndarray, length: np.ndarray, instr_row: np.ndarray,
                   params: B0Params = DEFAULT_PARAMS
                   ) -> dict[str, np.ndarray]:
    """B0 predictions for one window.

    Args:
        bits01: R×16 0/1, grid bits of each row (bit 4c+b = patch (r, c) bit b).
        length: R, true length in parcels on start rows (oracle boundaries).
        instr_row: R, start row of the instruction owning each row, -1 for none (oracle).
        params: Hyperparameters.

    Returns:
        ``field_type`` R×16, ``field`` R×16 (label = first in-instruction bit index of the field,
        -1 off instructions), ``cluster`` R (cluster id on start rows, -1 elsewhere).
    """
    rows = bits01.shape[0]
    ptype = np.full((rows, PARCEL_BITS), NOT_CODE, dtype=np.int64)
    pfield = np.full((rows, PARCEL_BITS), -1, dtype=np.int64)
    cluster = np.full(rows, -1, dtype=np.int64)
    owned = np.flatnonzero(instr_row >= 0)
    if not len(owned):
        return {"field_type": ptype, "field": pfield, "cluster": cluster}
    starts, visible = np.unique(instr_row[owned], return_counts=True)
    lengths = length[starts]
    next_cluster = 0
    for L in np.unique(lengths):
        L = int(L)
        sel = lengths == L
        s_all, v_all = starts[sel], visible[sel]
        full = v_all == L
        offs = np.arange(L)
        if full.any():
            x = bits01[s_all[full][:, None] + offs].reshape(-1, PARCEL_BITS * L).astype(np.uint8)
            tree = _Tree(x, params)
            ctree = (tree if params.cluster_split_gain == params.split_gain else
                     _Tree(x, replace(params, split_gain=params.cluster_split_gain)))
        else:
            tree = ctree = None
        node_cluster: dict[int, int] = {}
        for s, v in zip(s_all, v_all):
            s, v = int(s), int(v)
            flat = bits01[s:s + v].reshape(-1)
            if tree is None or ctree is None:
                ftype = np.full(PARCEL_BITS * L, FIXED, dtype=np.int64)
                label = np.zeros(PARCEL_BITS * L, dtype=np.int64)
                key = -1
            else:
                ftype, label = tree.layout(tree.descend(flat, PARCEL_BITS * v))
                key = id(ctree.descend(flat, PARCEL_BITS * v))
            if key not in node_cluster:
                node_cluster[key] = next_cluster
                next_cluster += 1
            cluster[s] = node_cluster[key]
            nb = PARCEL_BITS * v
            ptype[s:s + v] = ftype[:nb].reshape(v, PARCEL_BITS)
            pfield[s:s + v] = label[:nb].reshape(v, PARCEL_BITS)
    return {"field_type": ptype, "field": pfield, "cluster": cluster}


def predict_batch(batch: Mapping[str, Any], params: B0Params = DEFAULT_PARAMS
                  ) -> dict[str, np.ndarray]:
    """B0 over a model batch. Reads only ``bits``, ``length`` and ``instr_row``.

    Returns ``field_type`` and ``field`` (B×R×4×4) and ``cluster`` (B×R), ready for
    ``harness.vit.metrics``.
    """
    def arr(k: str) -> np.ndarray:
        v = batch[k]
        return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)

    bits = arr("bits")
    b, rows = bits.shape[:2]
    bits01 = (bits.reshape(b, rows, PARCEL_BITS) > 0).astype(np.uint8)
    length, instr_row = arr("length").astype(np.int64), arr("instr_row").astype(np.int64)
    out = {"field_type": np.empty((b, rows, PARCEL_BITS), np.int64),
           "field": np.empty((b, rows, PARCEL_BITS), np.int64),
           "cluster": np.empty((b, rows), np.int64)}
    for w in range(b):
        pred = predict_window(bits01[w], length[w], instr_row[w], params)
        for k in out:
            out[k][w] = pred[k]
    out["field_type"] = out["field_type"].reshape(b, rows, 4, 4)
    out["field"] = out["field"].reshape(b, rows, 4, 4)
    return out
