import glob
import os
import sys

import pandas as pd

# 9.2: "The two larger weights begin by not treating at all, at around 30% survival at
#       50,000 steps, and take longer to start dosing than w = 0.5 and w = 1, which
#       treat from the first checkpoint."
W = {"contrib_s2_w050": 0.5, "contrib_s2_w100": 1.0, "contrib_s2_w200": 2.0, "contrib_s2_w400": 4.0}
print("EARLY CHECKPOINTS, mean across seeds")
print(f"  {'w':<6}{'step':>10}{'survival %':>13}{'drug':>9}")
for cfg, w in W.items():
    fs = sorted(glob.glob(os.path.join("results", "raw", f"{cfg}_seed*", "learning.csv")))
    if not fs:
        print(f"  w={w}: no learning.csv found"); continue
    d = pd.concat([pd.read_csv(f).set_index("timesteps") for f in fs]).groupby(level=0).mean()
    for s in (25_000, 50_000, 75_000, 100_000):
        if s in d.index:
            sv = d.loc[s, "survival_rate"] * 100 if "survival_rate" in d else d.loc[s, "survived"] * 100
            print(f"  {w:<6}{s:>10,}{sv:>13.1f}{d.loc[s,'total_drug']:>9.2f}")
    print()

# Figure 2: "All four learned policies lie above and to the left of the fixed-dose curve."
ref = glob.glob(os.path.join("results", "raw", "references_s2*", "references.csv"))
summ = os.path.join("results", "summary", "contrib_s2_by_weight.csv")
if not ref or not os.path.exists(summ):
    sys.exit("need references_s2/references.csv and results/summary/contrib_s2_by_weight.csv"
             " (run eval_references.py and analyse_contribution.py)")
r = pd.read_csv(ref[0])
fixed = r[r["policy"].str.startswith("fixed dose")].copy()
by = pd.read_csv(summ)
print("FIGURE 2: is each learned policy above and left of the fixed-dose curve?")
print("  (above = higher survival than the fixed dose using the same drug;")
print("   left  = less drug than the fixed dose achieving the same survival)")
for _, row in by.iterrows():
    w, drug, surv = row["weight"], row["total_drug_mean"], row["survival_rate_mean"] * 100
    same_drug = fixed.iloc[(fixed["total_drug"] - drug).abs().argsort()[:1]]
    same_surv = fixed.iloc[(fixed["survived"] * 100 - surv).abs().argsort()[:1]]
    above = surv > same_drug["survived"].iloc[0] * 100
    left = drug < same_surv["total_drug"].iloc[0]
    print(f"  w={w:<4g} drug {drug:6.2f} surv {surv:5.2f}% | "
          f"nearest fixed by drug {same_drug['policy'].iloc[0]:<16} surv {same_drug['survived'].iloc[0]*100:5.2f}% -> {'ABOVE' if above else 'not above'}"
          f" | nearest by surv {same_surv['policy'].iloc[0]:<16} drug {same_surv['total_drug'].iloc[0]:6.2f} -> {'LEFT' if left else 'not left'}")
