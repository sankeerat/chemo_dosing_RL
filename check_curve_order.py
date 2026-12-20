"""Recompute the two ordering claims in Section 9.2 from the learning curves.

Run from the repo root, same place you run analyse_contribution.py:

    python check_curve_order.py

Reads the same learning.csv files that Figure 3 is drawn from.
"""
import glob, os, sys
import numpy as np
import pandas as pd

WEIGHTS = [(0.5, "w050"), (1.0, "w100"), (2.0, "w200"), (4.0, "w400")]
WHERE = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "raw")
FROM_STEP = 150_000

curves = {}
for w, tag in WEIGHTS:
    folders = sorted(glob.glob(os.path.join(WHERE, f"contrib_s2_{tag}_seed*_*")))
    runs = [pd.read_csv(os.path.join(f, "learning.csv")) for f in folders
            if os.path.exists(os.path.join(f, "learning.csv"))]
    if not runs:
        sys.exit(f"no learning.csv found for {tag} under {WHERE}")
    curves[w] = runs
    print(f"w={w:<4g} {len(runs)} seeds")

steps = curves[0.5][0]["timesteps"].to_numpy()
keep = steps >= FROM_STEP
print(f"\ncheckpoints at or after {FROM_STEP:,}: {keep.sum()} "
      f"(of {len(steps)} total, first kept = {steps[keep][0]:,})")

# mean across seeds at each checkpoint, exactly as Figure 3 plots it
surv = {w: 100 * np.vstack([r["survived"].to_numpy() for r in curves[w]]).mean(0)[keep]
        for w, _ in WEIGHTS}
drug = {w: np.vstack([r["total_drug"].to_numpy() for r in curves[w]]).mean(0)[keep]
        for w, _ in WEIGHTS}

ws = [w for w, _ in WEIGHTS]
n = keep.sum()

def in_order(vals, i):
    """True if the four weights descend as w rises at checkpoint i."""
    return all(vals[ws[k]][i] > vals[ws[k + 1]][i] for k in range(3))

both = sum(1 for i in range(n) if in_order(surv, i) and in_order(drug, i))
s_ok = sum(1 for i in range(n) if in_order(surv, i))
d_ok = sum(1 for i in range(n) if in_order(drug, i))

print(f"\nALL FOUR in weight order:")
print(f"  on survival only : {s_ok}/{n}")
print(f"  on drug only     : {d_ok}/{n}")
print(f"  on BOTH          : {both}/{n}   <-- paper says 16 of 18")

print(f"\nADJACENT PAIRS correctly ordered (higher w gives the lower value):")
worst = 100.0
for k in range(3):
    a, b = ws[k], ws[k + 1]
    s_pct = 100 * sum(1 for i in range(n) if surv[a][i] > surv[b][i]) / n
    d_pct = 100 * sum(1 for i in range(n) if drug[a][i] > drug[b][i]) / n
    worst = min(worst, s_pct, d_pct)
    print(f"  w={a:<4g} vs w={b:<4g}  survival {s_pct:5.1f}%   drug {d_pct:5.1f}%")
print(f"\n  worst adjacent pair on either measure: {worst:.1f}%   <-- paper says at least 94%")

print(f"\nFINAL CHECKPOINT ({steps[-1]:,} steps), for reference:")
for w in ws:
    print(f"  w={w:<4g} survival {surv[w][-1]:5.1f}%   drug {drug[w][-1]:5.2f}")
