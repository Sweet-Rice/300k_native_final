"""Consistency checks of a model batch against its raw bytes."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from datagen.corpus.labels import CLASS_NAMES, FT_NOT_CODE

from .batches import chunk_geometry, head_mask


def _np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def check_batch(batch: Mapping[str, Any], raw_bytes: Any, head_rows: Any,
                ids: Sequence[Any] | None = None) -> list[str]:
    """Violations of the data contract in one batch (empty list when clean).

    ``raw_bytes`` (B×1024) and ``head_rows`` (B×K) are the windows' stored arrays; ``ids`` names
    the windows in messages (default 0..B-1). Checks, at most one message per window and check:

    - ``bits`` are ±1 and re-pack to ``raw_bytes``; ``patch_value`` matches ``bits``;
    - tiling under the cut rule: within a chunk, head rows are code rows with no start, length or
      class, and every later code row is covered by exactly one instruction (start rows with
      length 1..4 and a class, interior rows with start 0, length 0, class -1); an instruction may
      run past its chunk's end; not-code rows carry no labels and are covered by none;
      ``instr_row`` and ``cut`` equal what that tiling implies;
    - ``field_id == -1`` exactly where ``field_type == 4``; no row mixes code and not-code bits;
    - within one instruction, bits sharing a ``field_id`` share a ``field_type``.
    """
    bits = _np(batch["bits"])
    b, rows = bits.shape[:2]
    raw = _np(raw_bytes).astype(np.uint8).reshape(b, -1)
    heads = _np(head_rows).astype(np.int64).reshape(b, -1)
    names = list(range(b)) if ids is None else list(ids)
    out: list[str] = []

    def report(mask: np.ndarray, what: str) -> None:
        mask = mask.reshape(b, -1)
        for w in np.flatnonzero(mask.any(axis=1)):
            hits = np.flatnonzero(mask[w])
            out.append(f"window {names[w]}: {what} ({len(hits)} at {hits[:4].tolist()})")

    # (a) bits and bytes.
    report(np.abs(bits) != 1, "bit value not +1/-1")
    bits01 = (bits > 0).astype(np.uint8)
    repacked = np.packbits(bits01.reshape(b, -1), axis=1, bitorder="little")
    report(repacked != raw, "re-packed bits differ from bytes at byte")
    value = (bits01.astype(np.int64) * np.array([1, 2, 4, 8])).sum(axis=3)
    report(_np(batch["patch_value"]) != value, "patch_value disagrees with bits at token")

    # (c) not-code bits.
    ftype = _np(batch["field_type"]).astype(np.int64).reshape(b, rows, 16)
    fid = _np(batch["field_id"]).astype(np.int64).reshape(b, rows, 16)
    nc = ftype == FT_NOT_CODE
    report((fid == -1) != nc, "field_id -1 does not coincide with field_type 4 at bit")
    report((fid < -1) | (ftype < 0) | (ftype > FT_NOT_CODE), "field_type or field_id out of range at bit")
    code = ~nc.all(axis=2)
    report(nc.any(axis=2) & code, "row mixes code and not-code bits at row")

    # (b) tiling under the cut rule.
    chunk_id = _np(batch["chunk_id"]).astype(np.int64)
    start = _np(batch["start"]).astype(np.int64)
    length = _np(batch["length"]).astype(np.int64)
    klass = _np(batch["instr_class"]).astype(np.int64)
    bad_chunks = (chunk_id[:, 0] != 0) | ((np.diff(chunk_id, axis=1) < 0) | (np.diff(chunk_id, axis=1) > 1)).any(axis=1)
    bad_chunks |= chunk_id[:, -1] >= heads.shape[1]
    report(bad_chunks[:, None], "chunk_id is not 0..k-1 nondecreasing in steps of 1")
    chunk_id = np.where(bad_chunks[:, None], 0, chunk_id)
    report(heads > 3, "head_rows > 3 in chunk")
    chunk_first, chunk_end = chunk_geometry(chunk_id)
    head = head_mask(chunk_id, chunk_first, heads)
    is_start = start == 1
    report((start != 0) & ~is_start, "start not 0/1 at row")
    report(is_start & ((length < 1) | (length > 4) | (klass < 0) | (klass >= len(CLASS_NAMES))),
           "start row with length outside 1..4 or class out of range at row")
    report(~is_start & ((length != 0) | (klass != -1)), "non-start row carries length or class at row")
    report(head & (~code | is_start), "head row is not a non-start code row at row")
    # Coverage by difference arrays: count of covering starts, and sum of (start row + 1).
    sb, sr = np.nonzero(is_start & (length > 0))
    end = np.minimum(sr + length[sb, sr], chunk_end[sb, sr])
    n = b * (rows + 1)
    lo, hi = sb * (rows + 1) + sr, sb * (rows + 1) + end
    diff = np.bincount(lo, minlength=n) - np.bincount(hi, minlength=n)
    wdiff = np.bincount(lo, weights=sr + 1, minlength=n) - np.bincount(hi, weights=sr + 1, minlength=n)
    cover = np.cumsum(diff.reshape(b, rows + 1), axis=1)[:, :rows]
    owner = np.rint(np.cumsum(wdiff.reshape(b, rows + 1), axis=1)[:, :rows]).astype(np.int64) - 1
    report(head & (cover != 0), "head row covered by an instruction of its own chunk at row")
    report(code & ~head & (cover == 0), "gap: code row covered by no instruction at row")
    report(cover > 1, "overlap: row covered by several instructions at row")
    report(~code & (cover != 0), "not-code row inside an instruction at row")
    want_row = np.where(code & ~head & (cover == 1), owner, -1)
    report(_np(batch["instr_row"]).astype(np.int64) != want_row, "instr_row disagrees with the tiling at row")
    owner_len = np.take_along_axis(length, np.maximum(want_row, 0), axis=1)
    want_cut = head | ((want_row >= 0) & (want_row + owner_len > chunk_end))
    report(_np(batch["cut"]).astype(bool) != want_cut, "cut disagrees with the tiling at row")

    # (d) one field type per (instruction, field_id). Head rows of a chunk form one instruction.
    ikey = np.where(want_row >= 0, want_row, np.where(head, rows + chunk_id, -1))
    keyed = (ikey >= 0)[:, :, None] & ~nc
    bw, br, bk = np.nonzero(keyed)
    if len(bw):
        group = (bw * (2 * rows) + ikey[bw, br]) * 65536 + (fid[bw, br, bk] & 0xFFFF)
        combo = np.unique(group * 8 + ftype[bw, br, bk])
        g = combo >> 3
        mixed = g[1:][g[1:] == g[:-1]]
        if len(mixed):
            mixed_w = (mixed >> 16) // (2 * rows)
            mixed_mask = np.zeros((b, 1), dtype=bool)
            mixed_mask[np.unique(mixed_w), 0] = True
            report(mixed_mask, "a field_id within one instruction mixes field types")
    return out
