"""How often are the four weights in order across training?

Run from the project folder:  python check_contrib_curves.py
Reads learning.csv from every contrib_s2_* run folder in results/raw/ (top level only,
so sub-folders like policy_models/ and provenance_check/ are ignored, as in the analysis).
"""
import glob, json, os, sys
import pandas as pd

WEIGHTS = [(0.5, "w050"), (1.0, "w100"), (2.0, "w200"), (4.0, "w400")]
BURN_IN = 150_000          # ignore the early phase, where the big weights have not started
where = os.path.join("results", "raw")

mean_curve = {}
for w, tag in WEIGHTS:
    frames = []
    for f in sorted(glob.glob(os.path.join(where, f"contrib_s2_{tag}_seed*_*"))):
        if os.path.isdir(f):
            frames.append(pd.read_csv(os.path.join(f, "learning.csv")))
    if not frames:
        sys.exit(f"No run folders for contrib_s2_{tag} in {where}")
    d = pd.concat(frames)
    mean_curve[w] = d.groupby("timesteps")[["survived", "total_drug"]].mean()
    print(f"w = {w:<4g} {len(frames)} seeds, {len(mean_curve[w])} checkpoints")

steps = sorted(set.intersection(*[set(c.index) for c in mean_curve.values()]))
steps = [t for t in steps if t >= BURN_IN]
print(f"\ncheckpoints at or after {BURN_IN:,}: {len(steps)}")

for col, label, desc in [("survived", "survival", "falls as w rises"),
                         ("total_drug", "drug", "falls as w rises")]:
    ordered = 0
    for t in steps:
        v = [mean_curve[w].loc[t, col] for w, _ in WEIGHTS]
        if all(v[i] >= v[i + 1] for i in range(3)):
            ordered += 1
    pct = 100 * ordered / len(steps)
    print(f"{label:9s} in weight order ({desc}): {ordered}/{len(steps)} checkpoints = {pct:.0f}%")

# also: how often is each adjacent pair correctly ordered
print()
for col, label in [("survived", "survival"), ("total_drug", "drug")]:
    for (a, _), (b, _) in zip(WEIGHTS, WEIGHTS[1:]):
        n = sum(mean_curve[a].loc[t, col] >= mean_curve[b].loc[t, col] for t in steps)
        print(f"{label:9s} w={a:<4g} >= w={b:<4g}: {n}/{len(steps)} = {100*n/len(steps):.0f}%")
