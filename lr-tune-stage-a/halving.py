"""Stage A successive halving over Muon peak rates (AdamW = 0.025 x Muon), one probe at a time.
Usage: halving.py R1_STEPS R2_STEPS MUON_LR [...]. Each probe: 10% warmup, cosine to 10%, one
monitor evaluation (masked-patch loss on 'seen', fixed masks) at its last step. Round 1 keeps the
two lowest losses; round 2 picks the lowest, and a gap under 0.01 is a tie that goes to the lower
rate (the real run holds its peak flat for 90K steps). Writes summary.json. Finished probes are reused."""
import json, re, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
EVAL = re.compile(r"^eval \[seen\] step (\d+): loss ([0-9.]+) acc ([0-9.]+)%")
TIE = 0.01

def probe(name, muon, steps):
    out = HERE / f"{name}.out"
    if not (out.is_file() and "done:" in out.read_text(errors="replace")):
        print(f"running {name}: muon {muon:g}, {steps} steps", flush=True)
        with open(out, "w") as fh:
            rc = subprocess.call([str(HERE / "run_probe.sh"), name, f"{muon:g}", str(steps), "--warmup", str(steps // 10)],
                                 stdout=fh, stderr=subprocess.STDOUT)
    else:
        rc = 0
    ev = [m for m in map(EVAL.match, out.read_text(errors="replace").splitlines()) if m and int(m[1]) == steps]
    res = {"name": name, "muon_lr": muon, "steps": steps, "rc": rc}
    if rc == 0 and ev:
        res.update(loss=float(ev[-1][2]), acc=float(ev[-1][3]))
    print(f"  {name}: rc {rc}" + (f", monitor loss {res['loss']:.4f}, acc {res['acc']:.1f}%" if "loss" in res else " (no eval)"), flush=True)
    return res

r1, r2, rates = int(sys.argv[1]), int(sys.argv[2]), sorted(float(x) for x in sys.argv[3:])
s = {"round1": [probe(f"r1-{lr:g}", lr, r1) for lr in rates]}
ok = sorted((p for p in s["round1"] if "loss" in p), key=lambda p: p["loss"])
s["round1_kept"] = sorted(p["muon_lr"] for p in ok[:2])
s["round2"] = [probe(f"r2-{lr:g}", lr, r2) for lr in s["round1_kept"]]
fin = sorted((p for p in s["round2"] if "loss" in p), key=lambda p: p["loss"])
if fin:
    best = fin[0]
    if len(fin) > 1 and fin[1]["loss"] - fin[0]["loss"] < TIE:
        best, s["tie"] = min(fin[:2], key=lambda p: p["muon_lr"]), True
    s["recommended_muon_lr"], s["recommended_adamw_lr"] = best["muon_lr"], best["muon_lr"] * 0.025
(HERE / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
print(json.dumps(s, indent=1))
