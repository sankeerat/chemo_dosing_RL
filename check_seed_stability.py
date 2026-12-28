"""Check Section 11's claim that w = 0.5, seed 3 is still moving when training stops.

Run from the project folder:  python check_seed_stability.py

11 says: "the per-seed record shows w = 0.5, seed 3 oscillating between a low-drug and a
high-drug policy to the end of training, and the snapshot at one million steps caught it
in the high-drug state at 47.54 units, the largest at that weight and well above its mean
of 29.69."

Prints the last ten checkpoints of total drug for every w = 0.5 seed, so an oscillating
seed can be told from a settled one, and gives each seed's swing over that window.
"""
import glob
import os

import numpy as np
import pandas as pd

folders = sorted(glob.glob(os.path.join("results", "raw", "contrib_s2_w050_seed*_*")))
if not folders:
    raise SystemExit("No contrib_s2_w050 run folders found.")
runs = {int(os.path.basename(f).split("_seed")[1].split("_")[0]):
        pd.read_csv(os.path.join(f, "learning.csv")) for f in folders}

def gap_ratio(v):
    s = np.sort(v)
    rng = s[-1] - s[0]
    return float(np.max(np.diff(s)) / rng) if rng > 0 else 0.0

def two_split(v):
    s = np.sort(v)
    tot = v.var()
    if tot == 0:
        return 0.0
    best = min(((s[:k].var() * k + s[k:].var() * (len(s) - k)) / len(s))
               for k in range(1, len(s)))
    return float(1 - best / tot)

steps = runs[min(runs)]["timesteps"].to_numpy()[-10:]
for col, label in (("return", "EPISODE RETURN"), ("total_drug", "TOTAL DRUG")):
    print(f"\n{label}, last ten checkpoints, w = 0.5\n")
    print("seed  " + "".join(f"{int(s/1000):>7d}k" for s in steps)
          + f"{'gap':>8}{'2-split':>9}")
    for seed in sorted(runs):
        v = runs[seed][col].to_numpy()[-10:]
        print(f"{seed:<6}" + "".join(f"{x:>8.1f}" for x in v)
              + f"{gap_ratio(v):>8.2f}{two_split(v):>9.2f}")

print("\n\nThe seed with the highest gap ratio and 2-split on RETURN is the one that was "
      "\nalternating between two policies rather than converging to one.")
