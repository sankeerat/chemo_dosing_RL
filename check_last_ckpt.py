"""Check Section 8.3's last-checkpoint claim against learning.csv.

Run from the project folder:  python check_last_ckpt.py

8.3 says: "In one seed the last checkpoint gave a return of 383.4 while the evaluation
immediately after training gave 344.9" and that the last ten checkpoints cover
"775,000 to 1,000,000 steps".

Prints, per baseline seed: the final checkpoint in learning.csv, the mean of the last
ten, and the step range those ten span.
"""
import glob
import os

import pandas as pd

folders = sorted(glob.glob(os.path.join(
    "results", "raw", "baseline_s1_after_seed_fix", "baseline_s1_seed*_*")))
if not folders:
    raise SystemExit("No baseline_s1_after_seed_fix run folders found.")

print(f"{'seed':<6}{'last ckpt':>12}{'mean last 10':>14}{'ckpt range of last 10':>26}")
for f in folders:
    seed = os.path.basename(f).split("_seed")[1].split("_")[0]
    d = pd.read_csv(os.path.join(f, "learning.csv"))
    last10 = d.tail(10)
    print(f"{seed:<6}{d['return'].iloc[-1]:>12.1f}{last10['return'].mean():>14.3f}"
          f"{int(last10['timesteps'].iloc[0]):>14,} to {int(last10['timesteps'].iloc[-1]):>9,}")
print()
print("8.3 claims: one seed's last checkpoint = 383.4; last ten span 775,000 to 1,000,000")
