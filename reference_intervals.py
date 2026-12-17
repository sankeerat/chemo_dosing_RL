"""Add uncertainty to the reference-policy results, and compare them with DQN.

Criterion 4 asks for uncertainty on every comparison. The reference policies were
reported as bare means; this recomputes them with 95% confidence intervals from the
per-patient results already saved, and compares each fixed dose with the DQN baseline
condition (w = 1). No reruns needed.

Usage (from the project folder, with the venv active):
    python reference_intervals.py
    python reference_intervals.py results/raw/references_s2_20261217-160822

Writes results/summary/references_s2_with_ci.csv and prints the comparison.

Note on what the intervals mean:
  - Fixed-dose policies have no training randomness, so their interval is across the
    200 evaluation patients (Wilson interval for survival, t-interval for the rest).
  - DQN intervals are across the 10 training seeds, each already averaged over the
    same 200 patients.
  These are different sources of variation; the printout says so, and so should the paper.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

DQN_WEIGHT = 1.0  # the contribution's control condition


def wilson(k, n, conf=0.95):
    """Wilson score interval for a proportion: better than the normal approximation."""
    if n == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z / denom * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return max(0.0, centre - half), min(1.0, centre + half)


def t_ci(x, conf=0.95):
    """Half-width of a t confidence interval for a mean."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(1 - (1 - conf) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def main():
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        found = sorted(glob.glob(os.path.join("results", "raw", "references_s2_*")))
        if not found:
            sys.exit("No results/raw/references_s2_* folder found. Run eval_references.py first.")
        folder = found[-1]
    path = os.path.join(folder, "per_patient.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found.")
    df = pd.read_csv(path)
    print(f"Reference policies from {folder}\n")

    rows = []
    for policy, g in df.groupby("policy", sort=False):
        n = len(g)
        k = int(g["survived"].sum())
        lo, hi = wilson(k, n)
        rows.append({
            "policy": policy, "n_patients": n,
            "survival_rate": k / n, "survival_ci_lo": lo, "survival_ci_hi": hi,
            "total_drug_mean": g["total_drug"].mean(), "total_drug_ci95": t_ci(g["total_drug"]),
            "final_tumour_mean": g["final_tumour"].mean(), "final_tumour_ci95": t_ci(g["final_tumour"]),
            "min_normal_rel_mean": g["min_normal_rel"].mean(), "min_normal_rel_ci95": t_ci(g["min_normal_rel"]),
            "return_mean": g["return"].mean(), "return_ci95": t_ci(g["return"]),
        })
    ref = pd.DataFrame(rows)

    # Pool the random-policy seeds into one row as well
    rnd = df[df.policy.str.startswith("random")]
    if len(rnd):
        n, k = len(rnd), int(rnd["survived"].sum())
        lo, hi = wilson(k, n)
        ref = pd.concat([ref, pd.DataFrame([{
            "policy": f"random (all {rnd.policy.nunique()} seeds pooled)", "n_patients": n,
            "survival_rate": k / n, "survival_ci_lo": lo, "survival_ci_hi": hi,
            "total_drug_mean": rnd["total_drug"].mean(), "total_drug_ci95": t_ci(rnd["total_drug"]),
            "final_tumour_mean": rnd["final_tumour"].mean(), "final_tumour_ci95": t_ci(rnd["final_tumour"]),
            "min_normal_rel_mean": rnd["min_normal_rel"].mean(), "min_normal_rel_ci95": t_ci(rnd["min_normal_rel"]),
            "return_mean": rnd["return"].mean(), "return_ci95": t_ci(rnd["return"]),
        }])], ignore_index=True)

    os.makedirs(os.path.join("results", "summary"), exist_ok=True)
    out = os.path.join("results", "summary", "references_s2_with_ci.csv")
    ref.to_csv(out, index=False)

    show = ref.copy()
    show["survival %"] = show.apply(
        lambda r: f"{100*r.survival_rate:.1f} [{100*r.survival_ci_lo:.1f}, {100*r.survival_ci_hi:.1f}]", axis=1)
    show["drug"] = show.apply(lambda r: f"{r.total_drug_mean:.2f} ± {r.total_drug_ci95:.2f}", axis=1)
    show["return"] = show.apply(lambda r: f"{r.return_mean:.1f} ± {r.return_ci95:.1f}", axis=1)
    print(show[["policy", "n_patients", "survival %", "drug", "return"]].to_string(index=False))
    print("\nSurvival: Wilson 95% interval. Drug and return: t 95% interval. Both across patients.")

    # Compare with the DQN control condition, if the contribution summary exists
    summ = os.path.join("results", "summary", "contrib_s2_by_weight.csv")
    if not os.path.exists(summ):
        print(f"\n({summ} not found: skipping the DQN comparison.)")
        return
    w = pd.read_csv(summ)
    row = w[np.isclose(w.weight, DQN_WEIGHT)]
    if row.empty:
        print(f"\n(No w = {DQN_WEIGHT:g} row in {summ}: skipping the DQN comparison.)")
        return
    row = row.iloc[0]
    d_surv, d_surv_ci = 100 * row.survival_rate_mean, 100 * row.survival_rate_ci95
    d_drug, d_drug_ci = row.total_drug_mean, row.total_drug_ci95
    print(f"\nDQN, w = {DQN_WEIGHT:g} (10 seeds, interval across seeds):")
    print(f"  survival {d_surv:.1f}% ± {d_surv_ci:.1f} | drug {d_drug:.2f} ± {d_drug_ci:.2f}")

    fixed = ref[ref.policy.str.startswith("fixed dose")].copy()
    # Fixed doses whose survival interval contains the DQN survival estimate
    match = fixed[(100 * fixed.survival_ci_lo <= d_surv) & (100 * fixed.survival_ci_hi >= d_surv)]
    print("\nFixed doses whose survival interval contains the DQN estimate"
          " (i.e. survival not distinguishable from DQN):")
    if match.empty:
        print("  none")
    for _, r in match.iterrows():
        cut = 100 * (r.total_drug_mean - d_drug) / r.total_drug_mean
        print(f"  {r.policy}: survival {100*r.survival_rate:.1f}% "
              f"[{100*r.survival_ci_lo:.1f}, {100*r.survival_ci_hi:.1f}], "
              f"drug {r.total_drug_mean:.2f} ± {r.total_drug_ci95:.2f} "
              f"-> DQN uses {cut:.1f}% less drug")
    print("\nNote: DQN intervals are across training seeds; fixed-dose intervals are across"
          "\npatients (these policies have no training randomness). State this in the paper.")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
