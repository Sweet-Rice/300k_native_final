"""Evaluation on fixed monitor windows: Stage A masked-patch loss and accuracy, Stage B losses and
metrics with true boundaries. Each returns a record and the line printed for it."""
from __future__ import annotations

import concurrent.futures
import multiprocessing

import numpy as np
import torch

from vit.data.batches import stage_a_inputs
from vit.losses import TERMS, span_mask, stage_a_loss, stage_b_losses, supcon_instr_row
from vit.metrics import MetricAccumulator, clusters_from_embeddings, decode_fields
from vit.model import STAGE_A_HEADS, STAGE_B_HEADS

THRESHOLDS = (1.0, 1.5)   # field decoder; the first picks best.pt
_SCORE_KEYS = {"field_type": np.int8, "field_id": np.int16, "start": np.int8, "length": np.int8,
               "cut": bool, "instr_class": np.int16, "level": np.int8, "instr_row": np.int16}


def autocast(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def seed_of(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1, np.uint64)[0])


def stage_a_monitor(sets: dict, cols: int = 4) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Per level: (bytes, mask), the mask fixed by (0, level)."""
    out = {}
    for k, ws in sorted(sets.items()):
        raw = torch.from_numpy(np.ascontiguousarray(ws.arrays["bytes"], dtype=np.uint8))
        gen = torch.Generator().manual_seed(seed_of(0, k, 0x4D4F4E))
        out[k] = (raw, span_mask(len(ws), raw.shape[1] // 2, cols, gen))
    return out


@torch.no_grad()
def evaluate_stage_a(model, monitor: dict, device: torch.device, batch_size: int) -> tuple[dict, str]:
    loss, right, masked = {}, {}, {}
    for k, (raw_all, mask_all) in monitor.items():
        loss[k] = right[k] = 0.0
        masked[k] = 0
        for lo in range(0, len(raw_all), batch_size):
            raw = raw_all[lo:lo + batch_size].to(device)
            mask = mask_all[lo:lo + batch_size].to(device)
            inputs = stage_a_inputs(raw)
            with autocast(device):
                out = model(inputs["bits"], mask, heads=STAGE_A_HEADS)
            res = stage_a_loss(out["masked_patch"], inputs["patch_value"], mask)
            m = int(mask.sum())
            loss[k] += float(res["loss"]) * m
            right[k] += float(res["acc"]) * m
            masked[k] += m
    n = max(sum(masked.values()), 1)
    rec = {"loss": sum(loss.values()) / n, "acc": sum(right.values()) / n,
           "by_level": {f"L{k}": {"loss": loss[k] / max(masked[k], 1), "acc": right[k] / max(masked[k], 1)}
                        for k in monitor}}
    levels = "  ".join(f"{k} {v['loss']:.3f}/{100 * v['acc']:.1f}" for k, v in rec["by_level"].items())
    return rec, f"loss {rec['loss']:.4f} acc {100 * rec['acc']:.1f}%  per level loss/acc% {levels}"


def _score(batch, pred_type, grouping, pred_len, emb, emb_window, emb_row) -> list[dict]:
    """Per-level counts at each threshold; runs in a worker process."""
    cluster = clusters_from_embeddings(emb, emb_window, emb_row, batch["instr_row"].shape)
    out = []
    for th in THRESHOLDS:
        acc = MetricAccumulator()
        acc.add(batch, pred_type, decode_fields(grouping, batch["instr_row"], th), pred_len, cluster)
        out.append(acc.levels)
    return out


def _f(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


@torch.no_grad()
def evaluate_stage_b(model, sets: dict, device: torch.device, batch_size: int,
                     workers: int) -> tuple[dict, str]:
    """Losses (batch means weighted by windows) and metrics, overall ("all") and per level."""
    accs = [MetricAccumulator() for _ in THRESHOLDS]
    sums: dict[int, dict[str, float]] = {}
    windows: dict[int, int] = {}
    pool = (concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
            if workers > 0 else None)
    pending: list = []

    def merge(result: list[dict]) -> None:
        for acc, levels in zip(accs, result):
            for level, counts in levels.items():
                acc.add_counts(level, counts)
    try:
        for k, ws in sorted(sets.items()):
            for lo in range(0, len(ws), batch_size):
                cpu = ws.batch(np.arange(lo, min(lo + batch_size, len(ws))))
                batch = {key: v.to(device) for key, v in cpu.items()}
                with autocast(device):
                    out = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=supcon_instr_row(batch))
                terms = stage_b_losses(out, batch)
                b = len(cpu["bits"])
                s = sums.setdefault(k, dict.fromkeys(TERMS, 0.0))
                for t in TERMS:
                    s[t] += float(terms[t]) * b
                windows[k] = windows.get(k, 0) + b
                job = ({key: cpu[key].numpy().astype(dt) for key, dt in _SCORE_KEYS.items()},
                       out["field_type"].argmax(-1).to(torch.uint8).cpu().numpy(),
                       out["grouping"].float().cpu().numpy(), out["length"].float().cpu().numpy(),
                       out["instr_embed"].float().cpu().numpy(), out["instr_batch"].cpu().numpy(),
                       out["instr_start"].cpu().numpy())
                if pool is None:
                    merge(_score(*job))
                    continue
                pending.append(pool.submit(_score, *job))
                while len(pending) > 2 * workers:
                    merge(pending.pop(0).result())
        for f in pending:
            merge(f.result())
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    results = [{"all": acc.pooled().result()["L-1"], **acc.result()} for acc in accs]
    n = sum(windows.values())
    losses = {"all": {t: sum(s[t] for s in sums.values()) / n for t in TERMS},
              **{f"L{k}": {t: v / windows[k] for t, v in s.items()} for k, s in sums.items()}}
    rec = {"losses": losses, "summary": results[0],
           "exact_format_1.5": {k: v["exact_format"] for k, v in results[1].items()}}
    lo, su = losses["all"], results[0]["all"]
    levels = "  ".join(f"{k} {_f(v['exact_format'])}" for k, v in results[0].items() if k != "all")
    line = (f"loss {lo['total']:.4f} (type {lo['type']:.4f} group {lo['group']:.4f} start "
            f"{lo['start']:.4f} len {lo['len']:.4f} supcon {lo['supcon']:.4f}); oracle boundaries: "
            f"type macro-F1 {_f(su['type_macro_f1'])}, field F1 {_f(su['field_f1'])}, exact-format "
            f"{_f(su['exact_format'])} (threshold 1.5: {_f(results[1]['all']['exact_format'])}), "
            f"length acc {_f(su['length_acc'])}, ARI {_f(su['ari'])}; exact-format per level {levels}")
    return rec, line
