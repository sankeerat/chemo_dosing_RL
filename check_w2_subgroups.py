"""Check Section 9.5's w = 2 subgroup claims against the per-patient and per-seed data.

Run from the project folder:  python check_w2_subgroups.py

9.5 says, of the w = 2 seed examined:
  "That description fits 62% of its patients, who receive at most two blocks over a
   median of 130 days at 0.16 of maximum. A further 15% are treated quite differently,
   in more than twenty separate bursts at 0.81 of maximum ... total drug at w = 2
   ranges from 17.26 to 31.01 across those ten [seeds]"

Prints both candidate readings of "a median of 130 days" - days ON DRUG
(treatment_days) and the span to the last dose (last_dose_day) - because they are
different quantities and only one can be what the sentence means.
"""
import os

import pandas as pd

per_patient = os.path.join("results", "summary", "policy_summary.csv")
per_seed = os.path.join("results", "summary", "contrib_s2_per_seed.csv")
for p in (per_patient, per_seed):
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found.")

d = pd.read_csv(per_patient)
w2 = d[d.weight == 2.0]
print(f"w = 2: {len(w2)} patients, seed {sorted(w2.seed.unique())}\n")

for label, sub in (("at most two blocks", w2[w2.dosing_blocks <= 2]),
                   ("more than twenty blocks", w2[w2.dosing_blocks > 20])):
    pct = 100 * len(sub) / len(w2)
    print(f"{label}: {pct:.1f}% of patients ({len(sub)}/{len(w2)})")
    if len(sub):
        print(f"    median treatment_days (days ON DRUG) {sub.treatment_days.median():8.2f}")
        print(f"    median last_dose_day  (span to last) {sub.last_dose_day.median():8.2f}")
        print(f"    median dose while treating           {sub.mean_dose_while_treating.median():8.4f}")
    print()
print('9.5 claims: 62% at most two blocks, "a median of 130 days at 0.16 of maximum";')
print('            15% in more than twenty bursts "at 0.81 of maximum"')
print()

s = pd.read_csv(per_seed)
g = s[s.weight == 2.0]
print(f"total drug at w = 2 across its {len(g)} seeds:")
print(f"    min {g.total_drug.min():.4f}   max {g.total_drug.max():.4f}")
print(f"    per seed: " + "  ".join(f"s{int(r.seed)}={r.total_drug:.2f}"
                                    for r in g.sort_values('seed').itertuples()))
print('9.5 claims: "ranges from 17.26 to 31.01 across those ten"')
