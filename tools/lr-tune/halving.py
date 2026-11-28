"""Successive halving over Muon peak rates (AdamW scaled with it, see probe.sh), one probe at a time.

Usage: halving.py A|B R1_STEPS R2_STEPS MUON_LR [MUON_LR ...]

Round 1 runs every rate for R1_STEPS (10% warmup, cosine to 10%) and keeps the best KEEP; round 2
runs those for R2_STEPS and picks the best. A round-2 gap under TIE is a tie that goes to the
lower rate (short probes favour higher rates than the long run wants). What "best" means:
  Stage A: lowest masked-patch loss on 'seen' (fixed masks), both rounds.
  Stage B: round 1 lowest loss on 'heldout_both' (continuous, less noisy in short runs),
           round 2 highest exact-format rate on 'heldout_both'.
Probes write <OUT>/<name>.out (OUT: env, default <repo>/runs/lr-tune-stage-a|b); finished probes are
reused. Writes <OUT>/summary.json ("recommended_muon_lr" is what runs/launch_stage_a.sh reads).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TIE = 0.01            # round-2 gap below which the lower rate wins
KEEP = 2              # rates kept after round 1
WARMUP_FRACTION = 10  # warmup = steps // WARMUP_FRACTION
LEVELS = ("L0", "L1", "L2", "L3", "L4")

# Per stage: AdamW/Muon peak ratio (as probe.sh), and (split, metric, higher_is_better) per round.
STAGES = {
    "A": {"adamw_ratio": 0.025, "round1": ("seen", "loss", False), "round2": ("seen", "loss", False)},
    "B": {"adamw_ratio": 0.06, "round1": ("heldout_both", "loss", False),
          "round2": ("heldout_both", "exact", True)},
}
EVAL_A = re.compile(r"^eval \[(\w+)\] step (\d+): loss ([0-9.]+) acc ([0-9.]+)%")
EVAL_B = re.compile(r"^eval \[(\w+)\] step (\d+): loss ([0-9.]+) .*?exact-format ([0-9.]+) .*?per level (.*?)\s+\(")


def parse_evals(text: str, stage: str, steps: int) -> dict[str, dict]:
    """The evaluations at step ``steps`` in a trainer's output, by split."""
    evals = {}
    for line in text.splitlines():
        if stage == "A":
            m = EVAL_A.match(line)
            if m and int(m[2]) == steps:
                evals[m[1]] = {"loss": float(m[3]), "acc": float(m[4])}
        else:
            m = EVAL_B.match(line)
            if m and int(m[2]) == steps:
                levels = dict(zip(LEVELS, map(float, re.findall(r"[0-9.]+", m[5])[1::2])))
                evals[m[1]] = {"loss": float(m[3]), "exact": float(m[4]), "levels": levels}
    return evals


def probe(stage: str, out_dir: Path, name: str, muon: float, steps: int, split: str) -> dict:
    out = out_dir / f"{name}.out"
    if not (out.is_file() and "done:" in out.read_text(errors="replace")):
        print(f"run {name}: muon {muon:g}, {steps} steps", flush=True)
        with open(out, "w") as fh:
            rc = subprocess.call([str(HERE / "probe.sh"), stage, name, f"{muon:g}", str(steps),
                                  "--warmup", str(max(steps // WARMUP_FRACTION, 1))],
                                 stdout=fh, stderr=subprocess.STDOUT)
    else:
        rc = 0
    evals = parse_evals(out.read_text(errors="replace"), stage, steps)
    ok = rc == 0 and split in evals
    res = {"name": name, "muon_lr": muon, "steps": steps, "rc": rc, "ok": ok, **({"eval": evals} if evals else {})}
    print(f"  {name}: rc {rc}" + (f", {split} {evals[split]}" if ok else " (no final eval)"), flush=True)
    return res


def ranked(probes: list[dict], rule: tuple[str, str, bool]) -> list[dict]:
    split, metric, higher = rule
    good = [p for p in probes if p["ok"]]
    return sorted(good, key=lambda p: -p["eval"][split][metric] if higher else p["eval"][split][metric])


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[0] not in STAGES:
        print(__doc__, file=sys.stderr)
        return 2
    stage, r1, r2, rates = argv[0], int(argv[1]), int(argv[2]), sorted(float(x) for x in argv[3:])
    cfg = STAGES[stage]
    out_dir = Path(os.environ.get("OUT", REPO / "runs" / f"lr-tune-stage-{stage.lower()}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"stage": stage, "round1": [], "round2": []}
    for lr in rates:
        summary["round1"].append(probe(stage, out_dir, f"r1-{lr:g}", lr, r1, cfg["round1"][0]))
    first = ranked(summary["round1"], cfg["round1"])
    summary["round1_kept"] = sorted(p["muon_lr"] for p in first[:KEEP])
    for lr in summary["round1_kept"]:
        summary["round2"].append(probe(stage, out_dir, f"r2-{lr:g}", lr, r2, cfg["round2"][0]))
    final = ranked(summary["round2"], cfg["round2"])
    if final:
        best = final[0]
        split, metric, _ = cfg["round2"]
        if len(final) > 1 and abs(final[0]["eval"][split][metric] - final[1]["eval"][split][metric]) < TIE:
            best = min(final[:2], key=lambda p: p["muon_lr"])
            summary["tie"] = True
        summary["recommended_muon_lr"] = best["muon_lr"]
        summary["recommended_adamw_lr"] = best["muon_lr"] * cfg["adamw_ratio"]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for title, rule, probes in (("round 1", cfg["round1"], first), ("round 2", cfg["round2"], final)):
        print(f"{title} (ranked by {rule[0]} {rule[1]}):")
        for p in probes:
            print(f"  muon {p['muon_lr']:<8g} {p['eval'][rule[0]]}")
    print(f"recommended muon peak {summary.get('recommended_muon_lr')}"
          + (" (tie: lower rate)" if summary.get("tie") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
