import glob
import os
import sys

import numpy as np
import pandas as pd

# The repo's check_curves.py already covers 9.1's per-seed medians, checkpoint range and
# dips. This covers the two claims it does not, and mirrors summarise.py's own logic for
# the Figure 1 reference lines: fixed doses from the FIRST run's baselines.csv (they are
# deterministic on setting 1), random averaged across runs. NOTE: references_s2 is a
# SETTING 2 evaluation used by 9.4 - it is not what Figure 1 plots.

folders = sorted(glob.glob(os.path.join("results", "raw", "baseline_s1_after_seed_fix", "*", "")))
if not folders:
    sys.exit("no baseline run folders under results/raw/baseline_s1_after_seed_fix/")

learn = [pd.read_csv(os.path.join(f, "learning.csv")) for f in folders]
mean = pd.concat([d.set_index("timesteps")["return"] for d in learn], axis=1).mean(axis=1)

# 9.1: "The mean crosses zero between 100,000 and 125,000 steps and has made nearly all
#       of its progress by 150,000, drifting up only slightly across the remaining 850,000"
print(f"MEAN RETURN ACROSS {len(folders)} SEEDS")
for s in (75_000, 100_000, 125_000, 150_000, 1_000_000):
    if s in mean.index:
        print(f"  {s:>9,} : {mean[s]:9.2f}")
pos = [s for s in mean.index if mean[s] > 0]
print(f"\n  first step where the MEAN is positive : {pos[0]:,}" if pos else "\n  mean never positive")
print(f"    (9.1: 'crosses zero between 100,000 and 125,000 steps')")
if 150_000 in mean.index:
    g, span = mean.iloc[-1] - mean[150_000], mean.max() - mean.min()
    print(f"  gain over the last 850,000 : {g:+.2f}  =  {100*abs(g)/span:.1f}% of the mean's full range")
    print(f"    (9.1: 'nearly all of its progress by 150,000, drifting up only slightly')")

# 9.1 / Figure 1: "the best fixed dose, 0.5"; the two references "lie within about two
#     units of each other on both measures"
base = pd.read_csv(os.path.join(folders[0], "baselines.csv")).set_index("policy")
fixed = base.drop(index="random")
bf = fixed["return"].idxmax()
bfr, bfd = fixed.loc[bf, ["return", "total_drug"]]
rr = np.mean([pd.read_csv(os.path.join(f, "baselines.csv")).set_index("policy").loc["random", "return"] for f in folders])
rd = np.mean([pd.read_csv(os.path.join(f, "baselines.csv")).set_index("policy").loc["random", "total_drug"] for f in folders])
print(f"\nFIGURE 1 REFERENCES  (setting 1, from baselines.csv in the baseline run folders)")
print(f"  best fixed dose by return : {bf}")
print(f"    return {bfr:8.2f}   drug {bfd:7.2f}")
print(f"    (Figure 1 caption says the best fixed dose is 0.5)")
print(f"  random, mean over {len(folders)} runs   : return {rr:8.2f}   drug {rd:7.2f}")
print(f"  gap                       : return {abs(bfr-rr):8.2f}   drug {abs(bfd-rd):7.2f}")
print(f"    (9.1: 'within about two units of each other on both measures')")
print(f"\n  all fixed doses on setting 1:")
for p, row in fixed.iterrows():
    print(f"    {p:<18} return {row['return']:9.2f}   drug {row['total_drug']:7.2f}   survived {row['survived']:.3f}")
