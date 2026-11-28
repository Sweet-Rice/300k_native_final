"""Evaluation on fixed monitor windows. Each function returns a record and the line printed for it."""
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
_SCORE_KEYS = ("field_type", "field_id", "start", "length", "cut", "instr_class", "level", "instr_row")


def autocast(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def seed_of(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1, np.uint64)[0])


def stage_a_monitor(sets: dict, cols: int = 4) -> dict:
    """Per level: (bytes, mask), the mask fixed by (0, level)."""
    out = {}
    for k, ws in sorted(sets.items()):
        raw = torch.from_numpy(np.ascontiguousarray(ws.arrays["bytes"], dtype=np.uint8))
        gen = torch.Generator().manual_seed(seed_of(0, k, 0x4D4F4E))
        out[k] = (raw, span_mask(len(ws), raw.shape[1] // 2, cols, gen))
    return out


@torch.no_grad()
def evaluate_stage_a(model, monitor: dict, device: torch.device, batch_size: int) -> tuple[dict, str]:
    sums = {}   # level -> [loss sum, right sum, masked patches]
    for k, (raw_all, mask_all) in monitor.items():
        s = sums[k] = [0.0, 0.0, 0]
        for lo in range(0, len(raw_all), batch_size):
            mask = mask_all[lo:lo + batch_size].to(device)
            inputs = stage_a_inputs(raw_all[lo:lo + batch_size].to(device))
            with autocast(device):
                out = model(inputs["bits"], mask, heads=STAGE_A_HEADS)
            res = stage_a_loss(out["masked_patch"], inputs["patch_value"], mask)
            m = int(mask.sum())
            s[0], s[1], s[2] = s[0] + float(res["loss"]) * m, s[1] + float(res["acc"]) * m, s[2] + m
    n = max(sum(s[2] for s in sums.values()), 1)
    rec = {"loss": sum(s[0] for s in sums.values()) / n, "acc": sum(s[1] for s in sums.values()) / n,
           "by_level": {f"L{k}": {"loss": s[0] / max(s[2], 1), "acc": s[1] / max(s[2], 1)} for k, s in sums.items()}}
    levels = "  ".join(f"{k} {v['loss']:.3f}/{100 * v['acc']:.1f}" for k, v in rec["by_level"].items())
    return rec, f"loss {rec['loss']:.4f} acc {100 * rec['acc']:.1f}%  per level loss/acc% {levels}"


def _score(labels, ptype, grouping, plen, emb, emb_batch, emb_start) -> list[dict]:
    """Metric counts of one batch per threshold (numpy only, so a worker process can run it)."""
    cluster = clusters_from_embeddings(emb, emb_batch, emb_start, labels["instr_row"].shape)
    out = []
    for th in THRESHOLDS:
        acc = MetricAccumulator()
        acc.add(labels, ptype, decode_fields(grouping, labels["instr_row"], th), plen, cluster)
        out.append(acc.levels)
    return out


def _f(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


@torch.no_grad()
def evaluate_stage_b(model, sets: dict, device: torch.device, batch_size: int,
                     workers: int = 8) -> tuple[dict, str]:
    """Losses (batch means weighted by windows) and metrics, overall ("all") and per level.
    Scoring (CPU) runs in ``workers`` processes while the GPU encodes the next batches; counts
    merge in batch order, so the result equals workers=0."""
    accs = [MetricAccumulator() for _ in THRESHOLDS]
    sums: dict[str, dict[str, float]] = {}
    pool = (concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
            if workers > 0 else None)
    pending: list = []

    def merge(levels_per_threshold: list[dict]) -> None:
        for acc, levels in zip(accs, levels_per_threshold):
            acc.merge(levels)

    try:
        _encode_and_score(model, sets, device, batch_size, sums, pool, pending, merge)
        while pending:
            merge(pending.pop(0).result())
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return _report(accs, sums)


def _encode_and_score(model, sets, device, batch_size, sums, pool, pending, merge) -> None:
    for k, ws in sorted(sets.items()):
        for lo in range(0, len(ws), batch_size):
            cpu = ws.batch(np.arange(lo, min(lo + batch_size, len(ws))))
            batch = {key: v.to(device) for key, v in cpu.items()}
            with autocast(device):
                out = model(batch["bits"], heads=STAGE_B_HEADS, instr_row=supcon_instr_row(batch))
            terms = stage_b_losses(out, batch)
            for key in (f"L{k}", "all"):
                s = sums.setdefault(key, dict.fromkeys((*TERMS, "n"), 0.0))
                for t in TERMS:
                    s[t] += float(terms[t]) * len(cpu["bits"])
                s["n"] += len(cpu["bits"])
            job = ({key: cpu[key].numpy() for key in _SCORE_KEYS}, out["field_type"].argmax(-1).cpu().numpy(),
                   out["grouping"].float().cpu().numpy(), out["length"].float().cpu().numpy(),
                   out["instr_embed"].float().cpu().numpy(), out["instr_batch"].cpu().numpy(),
                   out["instr_start"].cpu().numpy())
            if pool is None:
                merge(_score(*job))
                continue
            pending.append(pool.submit(_score, *job))
            while len(pending) > 2 * pool._max_workers:   # bound the queued batches' memory
                merge(pending.pop(0).result())


def _report(accs: list, sums: dict) -> tuple[dict, str]:
    results = [acc.result() for acc in accs]
    losses = {key: {t: s[t] / s["n"] for t in TERMS} for key, s in sorted(sums.items(), key=lambda i: i[0] != "all")}
    summary = {"all": results[0]["all"], **{k: v for k, v in results[0].items() if k != "all"}}
    rec = {"losses": losses, "summary": summary,
           "exact_format_1.5": {"all": results[1]["all"]["exact_format"],
                                **{k: v["exact_format"] for k, v in results[1].items() if k != "all"}}}
    lo, su = losses["all"], summary["all"]
    levels = "  ".join(f"{k} {_f(v['exact_format'])}" for k, v in summary.items() if k != "all")
    line = (f"loss {lo['total']:.4f} (type {lo['type']:.4f} group {lo['group']:.4f} start "
            f"{lo['start']:.4f} len {lo['len']:.4f} supcon {lo['supcon']:.4f}); oracle boundaries: "
            f"type macro-F1 {_f(su['type_macro_f1'])}, field F1 {_f(su['field_f1'])}, exact-format "
            f"{_f(su['exact_format'])} (threshold 1.5: {_f(results[1]['all']['exact_format'])}), "
            f"length acc {_f(su['length_acc'])}, ARI {_f(su['ari'])}; exact-format per level {levels}")
    return rec, line
