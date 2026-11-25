"""Model batches (make_batch) from window records."""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch

from datagen.corpus.labels import FT_NOT_CODE


def chunk_geometry(chunk_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: first row of its chunk and one past the chunk's last row (chunk_id nondecreasing)."""
    b, rows = chunk_id.shape
    r = np.arange(rows, dtype=np.int64)
    first = np.ones((b, rows), dtype=bool)
    first[:, 1:] = chunk_id[:, 1:] != chunk_id[:, :-1]
    chunk_first = np.maximum.accumulate(np.where(first, r, 0), axis=1)
    last = np.ones((b, rows), dtype=bool)
    last[:, :-1] = first[:, 1:]
    chunk_end = np.minimum.accumulate(np.where(last, r + 1, rows)[:, ::-1], axis=1)[:, ::-1]
    return chunk_first, chunk_end


def head_mask(chunk_id: np.ndarray, chunk_first: np.ndarray, head_rows: np.ndarray) -> np.ndarray:
    rows = chunk_id.shape[1]
    heads = np.take_along_axis(head_rows.astype(np.int64), chunk_id, axis=1)
    return (np.arange(rows) - chunk_first) < heads


def _bits01(raw_bytes: np.ndarray) -> np.ndarray:
    """B×R×4×4 uint8 0/1: [b, r, c, k] = parcel bit 4c+k of row r (bytes 2r, 2r+1 little-endian)."""
    b = raw_bytes.shape[0]
    flat = np.unpackbits(raw_bytes, axis=1, bitorder="little")  # byte 2r bits 0..7, then 2r+1
    return flat.reshape(b, -1, 4, 4)


def batch_arrays(rec: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Model batch as numpy arrays from stacked stored records (see the module docstring)."""
    raw = np.ascontiguousarray(rec["bytes"], dtype=np.uint8)
    b = raw.shape[0]
    rows = raw.shape[1] // 2
    bits01 = _bits01(raw)
    chunk_id = rec["chunk_id"].astype(np.int64)
    start = rec["start"].astype(np.int64)
    length = rec["length"].astype(np.int64)
    ftype = rec["field_type"].astype(np.int64).reshape(b, rows, 4, 4)
    fid = rec["field_id"].astype(np.int64).reshape(b, rows, 4, 4)
    chunk_first, chunk_end = chunk_geometry(chunk_id)
    head = head_mask(chunk_id, chunk_first, rec["head_rows"])
    code = (ftype != FT_NOT_CODE).reshape(b, rows, 16).any(axis=2)
    r = np.arange(rows, dtype=np.int64)
    last = np.maximum.accumulate(np.where((start == 1) & ~head, r, -1), axis=1)
    owner_len = np.take_along_axis(length, np.maximum(last, 0), axis=1)
    owned = (last >= chunk_first) & (r < last + owner_len) & code & ~head
    instr_row = np.where(owned, last, -1)
    cut = head | (owned & (last + owner_len > chunk_end))
    weights = np.array([1, 2, 4, 8], dtype=np.int64)
    return {
        "bits": bits01.astype(np.float32) * 2 - 1,
        "patch_value": (bits01.astype(np.int64) * weights).sum(axis=3),
        "field_type": ftype,
        "field_id": fid,
        "start": start,
        "length": length,
        "instr_class": rec["instr_class"].astype(np.int64),
        "chunk_id": chunk_id,
        "instr_row": instr_row,
        "cut": cut,
        "level": rec["level"].astype(np.int64),
    }


def to_torch(arrays: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()}


def stage_a_inputs(raw_bytes: torch.Tensor) -> dict[str, torch.Tensor]:
    """``bits`` and ``patch_value``, equal to ``make_batch``'s, from B x (2R) uint8 window bytes.

    Runs on the tensor's device, so a training loop can keep only the raw bytes (1 KB per
    window) in host memory and unpack on the GPU. Byte 2r holds parcel bits 0..7 of row r and
    byte 2r+1 bits 8..15, the order of ``np.unpackbits(bitorder="little")`` in ``_bits01``.
    """
    b = raw_bytes.shape[0]
    shifts = torch.arange(8, device=raw_bytes.device, dtype=torch.uint8)
    bits01 = ((raw_bytes[..., None] >> shifts) & 1).reshape(b, -1, 4, 4)
    weights = torch.tensor([1, 2, 4, 8], device=raw_bytes.device, dtype=torch.int64)
    return {"bits": bits01.float() * 2 - 1, "patch_value": (bits01.long() * weights).sum(dim=3)}
