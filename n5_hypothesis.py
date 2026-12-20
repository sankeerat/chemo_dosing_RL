"""Recompute the hypothesis test at n = 5, from the per-seed results already on disk.

The n = 5 stage was superseded when seeds 5-9 were added, so analyse_contribution.py now
reports n = 10. This reruns the identical test on seeds 0-4 only, so the figures the paper
quotes for the five-seed stage can be checked rather than taken on trust.

Run from the project folder:  python n5_hypothesis.py
"""
import numpy as np, pandas as pd
from scipy import stats

BASE_W, TEST_W = 1.0, 2.0

def welch_diff(a, b):                      # identical to analyse_contribution.py
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = b.mean() - a.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return diff, diff, diff
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(0.975, df) * se
    return diff, diff - h, diff + h

d = pd.read_csv("results/summary/contrib_s2_per_seed.csv")
for n in (5, 10):
    sub = d[d.seed < n]
    a = sub[sub.weight == BASE_W]
    b = sub[sub.weight == TEST_W]
    base = a["total_drug"].mean()
    dd, lo, hi = welch_diff(a["total_drug"], b["total_drug"])
    cut, cut_ci = -100 * dd / base, (-100 * hi / base, -100 * lo / base)
    ds, los, his = welch_diff(a["survival_rate"], b["survival_rate"])
    print(f"n = {n} seeds per weight  (w=1: {len(a)} runs, w=2: {len(b)} runs)")
    print(f"  drug     w=1 {base:.2f}, w=2 {b['total_drug'].mean():.2f}")
    print(f"           reduction {cut:.1f}%  (95% CI {cut_ci[0]:.1f}% to {cut_ci[1]:.1f}%)   width {cut_ci[1]-cut_ci[0]:.1f}")
    print(f"  survival change {100*ds:+.1f} pp  (95% CI {100*los:+.1f} to {100*his:+.1f})")
    print()
