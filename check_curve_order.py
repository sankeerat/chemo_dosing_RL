"""Recompute Section 9.2's ordering claims from the learning curves.

Run from the repo root, same place you run analyse_contribution.py:

    python check_curve_order.py

Reads the same learning.csv files that Figure 3 is drawn from, and prints each figure
beside the claim it checks, so the two can be compared without reading the paper.

Section 9.2 states:
  "From 150,000 steps onward the four weights fall in weight order on drug at 16 of the
   18 remaining checkpoints and on survival at 14, and every adjacent pair is correctly
   ordered at at least 16 of the 18. The exceptions sit in the two closest pairs:
   w = 0.5 against w = 1 and w = 2 against w = 4 each invert on survival at two
   checkpoints, the last of them among the first pair's, where w = 1 reaches 82%
   against w = 0.5's 78%."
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

s_ok = sum(1 for i in range(n) if in_order(surv, i))
d_ok = sum(1 for i in range(n) if in_order(drug, i))
both = sum(1 for i in range(n) if in_order(surv, i) and in_order(drug, i))

print("\nALL FOUR in weight order:")
print(f"  on drug only     : {d_ok}/{n}   <-- 9.2: \"on drug at 16 of the 18\"")
print(f"  on survival only : {s_ok}/{n}   <-- 9.2: \"and on survival at 14\"")
print(f"  on BOTH          : {both}/{n}   (not quoted in 9.2; the two counts above are)")

print("\nADJACENT PAIRS correctly ordered (higher w gives the lower value):")
worst_n = n
for k in range(3):
    a, b = ws[k], ws[k + 1]
    s_n = sum(1 for i in range(n) if surv[a][i] > surv[b][i])
    d_n = sum(1 for i in range(n) if drug[a][i] > drug[b][i])
    worst_n = min(worst_n, s_n, d_n)
    print(f"  w={a:<4g} vs w={b:<4g}  survival {s_n}/{n} ({100*s_n/n:5.1f}%)"
          f"   drug {d_n}/{n} ({100*d_n/n:5.1f}%)")
print(f"\n  worst adjacent pair on either measure: {worst_n}/{n} ({100*worst_n/n:.2f}%)"
      f"   <-- 9.2: \"at at least 16 of the 18\"")

print("\nINVERSIONS on survival, by pair (9.2: the two closest pairs invert twice each):")
for k in range(3):
    a, b = ws[k], ws[k + 1]
    idx = [i for i in range(n) if surv[a][i] <= surv[b][i]]
    at = ", ".join(f"{steps[keep][i]:,}" for i in idx) if idx else "none"
    print(f"  w={a:<4g} vs w={b:<4g}  {len(idx)} inversion(s) at {at}")

print(f"\nFINAL CHECKPOINT ({steps[-1]:,} steps)"
      f"   <-- 9.2: \"w = 1 reaches 82% against w = 0.5's 78%\"")
for w in ws:
    print(f"  w={w:<4g} survival {surv[w][-1]:5.1f}%   drug {drug[w][-1]:5.2f}")
