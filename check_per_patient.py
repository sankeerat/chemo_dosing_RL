"""Check the per-patient claims in Sections 9.5 and 10.2 against policy_summary.csv.

Run from the project folder:  python check_per_patient.py

Reads results/summary/policy_summary.csv (written by rollout_policies.py, one row per
patient per weight) and recomputes, per weight:

  9.5  "the least any patient receives is three and a half days of drug"
  9.5  "the median patient receives ... at between 0.81 and 0.92 of the maximum dose"
  9.5  "the median patient receives a single block of treatment at 0.91 of the maximum
        dose"  (w = 4)
  10.2 "the median patient receives about sixteen days of drug in all and takes the last
        of it on day 18"  (w = 1)
  10.2 "62% of its patients ... receive at most two blocks over a median of 130 days at
        0.21 of the maximum dose"  (w = 2)
  10.2 "A further 15% are treated quite differently, in more than twenty separate bursts"
"""
import os

import numpy as np
import pandas as pd

path = os.path.join("results", "summary", "policy_summary.csv")
if not os.path.exists(path):
    raise SystemExit(f"{path} not found - run rollout_policies.py 200 first.")
d = pd.read_csv(path)
print(f"{len(d)} rows, weights {sorted(d.weight.unique())}, "
      f"{d.groupby('weight').size().unique()} patients per weight\n")

print("MINIMUM drug over every patient at every weight (9.5: 'three and a half days'):")
print(f"  min total_drug = {d.total_drug.min():.4f}   "
      f"min treatment_days = {d.treatment_days.min():.4f}")
print(f"  by weight: " + "  ".join(
    f"w={w:g} {g.total_drug.min():.3f}" for w, g in d.groupby('weight')))
print()

print(f"{'w':<5}{'median dose while treating':>28}{'median blocks':>15}"
      f"{'median treat_days':>19}{'median last_dose_day':>22}")
for w, g in d.groupby("weight"):
    print(f"{w:<5g}{g.mean_dose_while_treating.median():>28.4f}"
          f"{g.dosing_blocks.median():>15.1f}{g.treatment_days.median():>19.2f}"
          f"{g.last_dose_day.median():>22.2f}")
print("  9.5 claims the median dose while treating lies between 0.81 and 0.92 "
      "(at w = 0.5, 1 and 4)")
print("  9.5 claims w = 4's median patient gets a single block at 0.91")
print("  10.2 claims w = 1's median patient takes the last dose on day 18")
print()

w2 = d[d.weight == 2.0]
few = w2[w2.dosing_blocks <= 2]
many = w2[w2.dosing_blocks > 20]
print("w = 2 split (10.2):")
print(f"  at most two blocks : {100*len(few)/len(w2):.1f}% of patients "
      f"(10.2 says 62%)")
if len(few):
    print(f"      their median last_dose_day {few.last_dose_day.median():.1f} "
          f"(10.2 says 130), median dose while treating "
          f"{few.mean_dose_while_treating.median():.3f} (10.2 says 0.21)")
print(f"  more than 20 blocks: {100*len(many)/len(w2):.1f}% of patients "
      f"(10.2 says 15%)")
print()

w1 = d[d.weight == 1.0]
print("w = 1 (10.2 says 'a tenth of patients still have drug running at day 120'):")
print(f"  last_dose_day >= 120: {100*(w1.last_dose_day >= 120).mean():.1f}% of patients")
