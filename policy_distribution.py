"""How is treatment distributed across patients? Means can hide two different mechanisms.

Usage (from the project folder, with the venv active):
    python policy_distribution.py

Reads results/summary/policy_summary.csv (written by rollout_policies.py, one row per
patient per weight) and asks: when a larger toxicity weight uses less drug, is that
because every patient gets a smaller dose, or because some patients are not treated
at all? Those are different clinical claims and the per-weight means cannot tell them
apart, so this looks at the spread.

Writes:
    results/summary/policy_distribution.csv   quantiles and group sizes per weight
    figures/policy_distribution.png/.pdf      treatment-days distribution per weight
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WEIGHT_COLOURS = {0.5: "#84b9f3", 1.0: "#338ced", 2.0: "#1b64be", 4.0: "#0e3d7e"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
UNTREATED_DAYS = 1.0     # a patient given under one day of drug in total
LONG_WINDOW_DAYS = 60.0  # the metronomic signature seen at w = 2


def main():
    path = os.path.join("results", "summary", "policy_summary.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Run rollout_policies.py 200 first.")
    d = pd.read_csv(path)
    if "weight" not in d.columns:
        sys.exit(f"{path} does not look like a policy summary (no 'weight' column).")

    rows = []
    print(f"Per weight, over {d.groupby('weight').size().iloc[0]} patients "
          f"({d['seed'].nunique()} seed(s) saved)\n")
    print(f"{'w':>5} {'untreated':>10} {'long window':>12} | "
          f"{'treating days  p10    p50    p90':>36} | {'drug  p10    p50    p90':>28}")
    for w, g in d.groupby("weight"):
        untreated = g.treatment_days < UNTREATED_DAYS
        longwin = g.treatment_days > LONG_WINDOW_DAYS
        td = np.percentile(g.treatment_days, [10, 50, 90])
        dr = np.percentile(g.total_drug, [10, 50, 90])
        print(f"{w:>5} {100*untreated.mean():>9.1f}% {100*longwin.mean():>11.1f}% | "
              f"{td[0]:>14.1f} {td[1]:>6.1f} {td[2]:>6.1f} | {dr[0]:>10.2f} {dr[1]:>6.2f} {dr[2]:>6.2f}")
        rows.append({
            "weight": w, "n_patients": len(g),
            "pct_untreated": 100 * untreated.mean(),
            "pct_long_window": 100 * longwin.mean(),
            "survival_treated": 100 * g.loc[~untreated, "survived"].mean() if (~untreated).any() else np.nan,
            "survival_untreated": 100 * g.loc[untreated, "survived"].mean() if untreated.any() else np.nan,
            "treat_days_p10": td[0], "treat_days_p50": td[1], "treat_days_p90": td[2],
            "drug_p10": dr[0], "drug_p50": dr[1], "drug_p90": dr[2],
            "drug_mean": g.total_drug.mean(),
            "drug_mean_treated_only": g.loc[~untreated, "total_drug"].mean() if (~untreated).any() else np.nan,
        })

    out = pd.DataFrame(rows)
    print("\nSurvival split by whether the patient was treated at all:")
    for _, r in out.iterrows():
        print(f"  w = {r.weight:<4} treated {r.survival_treated:5.1f}%  "
              f"untreated {r.survival_untreated if not np.isnan(r.survival_untreated) else float('nan'):5.1f}%  "
              f"({r.pct_untreated:.1f}% of patients untreated)")

    print("\nMean drug among TREATED patients only (removes the untreated group):")
    for _, r in out.iterrows():
        print(f"  w = {r.weight:<4} all {r.drug_mean:6.2f}  treated-only {r.drug_mean_treated_only:6.2f}")

    os.makedirs(os.path.join("results", "summary"), exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    out.to_csv(os.path.join("results", "summary", "policy_distribution.csv"), index=False)
    plot(d, os.path.join("figures", "policy_distribution"))
    print("\nSaved results/summary/policy_distribution.csv")
    print("Saved figures/policy_distribution.png and .pdf")


def plot(d, path):
    weights = sorted(d.weight.unique())
    fig, axes = plt.subplots(len(weights), 1, figsize=(3.5, 1.25 * len(weights)), sharex=True)
    axes = np.atleast_1d(axes)
    top = np.percentile(d.treatment_days, 99.5)
    bins = np.linspace(0, max(top, 1), 40)
    for ax, w in zip(axes, weights):
        g = d[d.weight == w]
        ax.hist(g.treatment_days, bins=bins, color=WEIGHT_COLOURS.get(w, INK2), edgecolor="white",
                linewidth=0.4)
        ax.set_ylabel(f"w = {w:g}", fontsize=8, color=INK)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7, colors=INK2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[-1].set_xlabel("days of treatment given to a patient", fontsize=8, color=INK)
    axes[0].set_title("How treatment is spread across patients", fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
