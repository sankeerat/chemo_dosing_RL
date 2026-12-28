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

import pandas as pd

folders = sorted(glob.glob(os.path.join("results", "raw", "contrib_s2_w050_seed*_*")))
if not folders:
    raise SystemExit("No contrib_s2_w050 run folders found.")

rows = {}
for f in folders:
    seed = int(os.path.basename(f).split("_seed")[1].split("_")[0])
    d = pd.read_csv(os.path.join(f, "learning.csv"))
    rows[seed] = d

steps = rows[min(rows)]["timesteps"].to_numpy()[-10:]
print("total drug per course, last ten checkpoints, w = 0.5\n")
print("seed  " + "".join(f"{int(s/1000):>7d}k" for s in steps) + "     swing")
for seed in sorted(rows):
    v = rows[seed]["total_drug"].to_numpy()[-10:]
    print(f"{seed:<6}" + "".join(f"{x:>8.1f}" for x in v) + f"{v.max()-v.min():>10.1f}")
print()
print("A large swing over the final ten checkpoints means the seed had not settled.")
print("11 singles out seed 3; its final value should be the largest of the ten seeds.")
