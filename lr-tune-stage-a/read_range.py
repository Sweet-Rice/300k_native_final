"""Read a learning-rate range test log: smoothed training loss against the Muon rate.

Usage: read_range.py range.out
Prints the curve (every ~10th point), the rate at the smoothed-loss minimum, and the first rate where
the smoothed loss climbs back above its starting level ("edge"). The usual pick for a peak is well
below the edge; the sweep then brackets it.
"""
import math
import re
import sys

LINE = re.compile(r"^step +(\d+)/\d+ .*?(?:total|loss) ([0-9.]+|nan|inf) .*?lr_muon ([0-9.e+-]+)")

rows = []
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = LINE.match(line)
    if m:
        rows.append((int(m[1]), float(m[2]), float(m[3])))
if not rows:
    sys.exit("no step lines")

beta, ema, smooth = 0.8, None, []
for i, (_, loss, _) in enumerate(rows):  # bias-corrected EMA over log points (each = --log-every steps)
    ema = loss if ema is None else beta * ema + (1 - beta) * loss
    smooth.append(ema if math.isfinite(ema) else float("inf"))

start = sum(s for s in smooth[:5]) / min(5, len(smooth))
best = min(range(len(smooth)), key=smooth.__getitem__)
edge = next((i for i in range(best, len(smooth)) if smooth[i] > start), None)

print(f"{'step':>6} {'lr_muon':>10} {'loss':>8} {'smoothed':>9}")
for i in range(0, len(rows), max(len(rows) // 30, 1)):
    s, l, lr = rows[i]
    print(f"{s:>6} {lr:>10.3e} {l:>8.4f} {smooth[i]:>9.4f}")
print(f"\nstart loss (smoothed, first 5 points) {start:.4f}")
print(f"minimum smoothed loss {smooth[best]:.4f} at lr_muon {rows[best][2]:.3e} (step {rows[best][0]})")
if edge is None:
    print("loss never climbed back above the start: the edge is above the highest rate tested")
else:
    print(f"edge: smoothed loss back above the start at lr_muon {rows[edge][2]:.3e} (step {rows[edge][0]})")
