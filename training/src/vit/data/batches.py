"""Model batches from stored window records: bits B x R x 4 x 4 (+1/-1), labels per bit or row,
instr_row (start row of the owning instruction, -1 for none) and cut (head rows, instructions past their chunk)."""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch

from datagen.corpus.labels import FT_NOT_CODE


def chunk_geometry(chunk_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: first row of its chunk and one past the chunk's last row."""
    b, rows = chunk_id.shape
    r = np.arange(rows, dtype=np.int64)
    first = np.ones((b, rows), dtype=bool)
    first[:, 1:] = chunk_id[:, 1:] != chunk_id[:, :-1]
    chunk_first = np.maximum.accumulate(np.where(first, r, 0), axis=1)
    last = np.ones((b, rows), dtype=bool)
    last[:, :-1] = first[:, 1:]
    chunk_end = np.minimum.accumulate(np.where(last, r + 1, rows)[:, ::-1], axis=1)[:, ::-1]
    return chunk_first, chunk_end


def batch_arrays(rec: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    raw = np.ascontiguousarray(rec["bytes"], dtype=np.uint8)
    b, rows = raw.shape[0], raw.shape[1] // 2
    bits01 = np.unpackbits(raw, axis=1, bitorder="little").reshape(b, -1, 4, 4)
    chunk_id = rec["chunk_id"].astype(np.int64)
    start = rec["start"].astype(np.int64)
    length = rec["length"].astype(np.int64)
    ftype = rec["field_type"].astype(np.int64).reshape(b, rows, 4, 4)
    fid = rec["field_id"].astype(np.int64).reshape(b, rows, 4, 4)
    chunk_first, chunk_end = chunk_geometry(chunk_id)
    heads = np.take_along_axis(rec["head_rows"].astype(np.int64), chunk_id, axis=1)
    head = (np.arange(rows) - chunk_first) < heads
    code = (ftype != FT_NOT_CODE).reshape(b, rows, 16).any(axis=2)
    r = np.arange(rows, dtype=np.int64)
    last = np.maximum.accumulate(np.where((start == 1) & ~head, r, -1), axis=1)
    owner_len = np.take_along_axis(length, np.maximum(last, 0), axis=1)
    owned = (last >= chunk_first) & (r < last + owner_len) & code & ~head
    return {
        "bits": bits01.astype(np.float32) * 2 - 1,
        "patch_value": (bits01.astype(np.int64) * np.array([1, 2, 4, 8])).sum(axis=3),
        "field_type": ftype,
        "field_id": fid,
        "start": start,
        "length": length,
        "instr_class": rec["instr_class"].astype(np.int64),
        "chunk_id": chunk_id,
        "instr_row": np.where(owned, last, -1),
        "cut": head | (owned & (last + owner_len > chunk_end)),
        "level": rec["level"].astype(np.int64),
    }


def to_torch(arrays: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()}


def stage_a_inputs(raw_bytes: torch.Tensor) -> dict[str, torch.Tensor]:
    """bits and patch_value from B x 2R uint8 bytes, on the tensor's device."""
    b = raw_bytes.shape[0]
    shifts = torch.arange(8, device=raw_bytes.device, dtype=torch.uint8)
    bits01 = ((raw_bytes[..., None] >> shifts) & 1).reshape(b, -1, 4, 4)
    weights = torch.tensor([1, 2, 4, 8], device=raw_bytes.device, dtype=torch.int64)
    return {"bits": bits01.float() * 2 - 1, "patch_value": (bits01.long() * weights).sum(dim=3)}
