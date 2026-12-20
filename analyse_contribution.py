"""Analyse the contribution experiment (toxicity weight w) and test the pre-set hypothesis.

Usage (from the project folder, with the venv active):
    python analyse_contribution.py

Reads every run folder results/raw/contrib_s2_w<tag>_seed<N>_<timestamp>/ for the four
weights, and the most recent results/raw/references_s2_<timestamp>/references.csv.
Folders inside sub-folders are ignored.

Analysis plan (fixed in notes.md on 17 Dec, before the results):
- one seed = one data point (each seed's metrics averaged over the 200 evaluation patients), n = 5 per weight
- mean and 95% confidence interval across seeds (t-distribution) for each metric and weight
- hypothesis (w = 2 vs w = 1): supported if mean total drug falls by >= 20% AND mean survival
  falls by <= 5 percentage points; both differences reported with 95% CIs (Welch)

Writes:
    results/summary/contrib_s2_per_seed.csv     one row per weight and seed
    results/summary/contrib_s2_by_weight.csv    mean, std, 95% CI per weight
    results/summary/contrib_s2_hypothesis.txt   the hypothesis check, in words and numbers
    figures/contrib_s2_tradeoff.png/.pdf        survival vs drug: DQN per weight vs fixed doses
    figures/contrib_s2_learning_curves.png/.pdf survival and drug during training, per weight
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

WEIGHTS = [(0.5, "w050"), (1.0, "w100"), (2.0, "w200"), (4.0, "w400")]
BASE_W, TEST_W = 1.0, 2.0          # hypothesis compares these two
DRUG_CUT_PCT, SURVIVAL_DROP_PP = 20.0, 5.0
METRICS = ["survival_rate", "total_drug", "final_tumour", "min_normal_rel", "return_original_reward"]

# Weights are ordered, so they share one hue from light to dark (sequential blue ramp).
WEIGHT_COLOURS = {0.5: "#84b9f3", 1.0: "#338ced", 2.0: "#1b64be", 4.0: "#0e3d7e"}
GREY, INK, INK2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"


def run_folders(tag, where):
    folders = sorted(glob.glob(os.path.join(where, f"contrib_s2_{tag}_seed*_*")))
    return [f for f in folders if os.path.isdir(f)]


def load(where):
    rows, curves, configs = [], {}, []
    for w, tag in WEIGHTS:
        folders = run_folders(tag, where)
        if not folders:
            sys.exit(f"No run folders for contrib_s2_{tag} in {where}")
        seeds_seen = set()
        for f in folders:
            cfg = json.load(open(os.path.join(f, "config.json")))
            info = json.load(open(os.path.join(f, "run_info.json")))
            if cfg["seed"] in seeds_seen:
                sys.exit(f"Two folders for contrib_s2_{tag} seed {cfg['seed']}; move the extra one out of {where}.")
            seeds_seen.add(cfg["seed"])
            if cfg.get("reward_weight", 1.0) != w:
                sys.exit(f"{f}: reward_weight {cfg.get('reward_weight')} does not match {w}")
            fin = pd.read_csv(os.path.join(f, "final.csv"))
            rows.append({
                "weight": w, "seed": cfg["seed"], "run_id": info.get("run_id"),
                "git_commit": info.get("git_commit", "not recorded"), "n_patients": len(fin),
                "survival_rate": fin["survived"].mean(),
                "total_drug": fin["total_drug"].mean(),
                "final_tumour": fin["final_tumour"].mean(),
                "min_normal_rel": fin["min_normal_rel"].mean(),
                "return_original_reward": fin["return"].mean(),
                "train_minutes": info["train_seconds"] / 60,
            })
            curves.setdefault(w, []).append(pd.read_csv(os.path.join(f, "learning.csv")))
            configs.append({k: v for k, v in cfg.items()
                            if k not in ("seed", "seeds", "run_id", "reward_weight",
                                         "description", "config_file")})
    if any(c != configs[0] for c in configs):
        sys.exit("Runs differ in settings other than the reward weight; check their config.json files.")
    return pd.DataFrame(rows).sort_values(["weight", "seed"]), curves


def load_references(where):
    found = sorted(glob.glob(os.path.join(where, "references_s2_*", "references.csv")))
    if not found:
        sys.exit(f"No references_s2_* folder in {where}; run eval_references.py first.")
    return pd.read_csv(found[-1]), os.path.dirname(found[-1])


def ci95(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return np.nan
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)


def by_weight(per_seed):
    out = []
    for w, g in per_seed.groupby("weight"):
        row = {"weight": w, "n_seeds": len(g)}
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=1)
            row[f"{m}_ci95"] = ci95(g[m])
        out.append(row)
    return pd.DataFrame(out)


def welch_diff(a, b):
    """Mean of b - a with a 95% Welch confidence interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = b.mean() - a.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return diff, diff, diff
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(0.975, df) * se
    return diff, diff - h, diff + h


def hypothesis(per_seed):
    a = per_seed[per_seed.weight == BASE_W]
    b = per_seed[per_seed.weight == TEST_W]
    base_drug = a["total_drug"].mean()
    d_drug, lo_d, hi_d = welch_diff(a["total_drug"], b["total_drug"])
    d_surv, lo_s, hi_s = welch_diff(a["survival_rate"], b["survival_rate"])
    if base_drug > 0:
        drug_cut = -100 * d_drug / base_drug        # % reduction (positive = less drug)
        drug_cut_ci = (-100 * hi_d / base_drug, -100 * lo_d / base_drug)
    else:                                           # baseline used no drug: % change undefined
        drug_cut, drug_cut_ci = float("nan"), (float("nan"), float("nan"))
    surv_change_pp = 100 * d_surv                   # positive = more survivors
    surv_ci = (100 * lo_s, 100 * hi_s)
    drug_ok = drug_cut >= DRUG_CUT_PCT
    surv_ok = surv_change_pp >= -SURVIVAL_DROP_PP
    lines = [
        f"Hypothesis: w = {TEST_W:g} vs w = {BASE_W:g} reduces mean total drug by >= {DRUG_CUT_PCT:g}% "
        f"with survival falling by <= {SURVIVAL_DROP_PP:g} percentage points (n = {len(a)} and {len(b)} seeds).",
        "",
        f"Total drug per course: w={BASE_W:g} {base_drug:.2f}, w={TEST_W:g} {b['total_drug'].mean():.2f}",
        f"  reduction {drug_cut:.1f}% (95% CI {drug_cut_ci[0]:.1f}% to {drug_cut_ci[1]:.1f}%; "
        f"CI treats the w={BASE_W:g} mean as fixed) -> criterion {'MET' if drug_ok else 'NOT MET'}",
        f"Survival rate: w={BASE_W:g} {100 * a['survival_rate'].mean():.1f}%, w={TEST_W:g} {100 * b['survival_rate'].mean():.1f}%",
        f"  change {surv_change_pp:+.1f} percentage points (95% CI {surv_ci[0]:+.1f} to {surv_ci[1]:+.1f}) "
        f"-> criterion {'MET' if surv_ok else 'NOT MET'}",
        "",
        f"Verdict (point estimates, as pre-set): hypothesis {'SUPPORTED' if drug_ok and surv_ok else 'NOT SUPPORTED'}.",
        f"Read the confidence intervals alongside the verdict: with {len(a)} seeds per weight they can be wide.",
    ]
    return "\n".join(lines)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_tradeoff(summary, refs, path, n_seeds, n_patients):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    style(ax)
    fixed = refs[refs.policy.str.startswith("fixed dose")].copy()
    fixed["dose"] = fixed.policy.str.split().str[-1].astype(float)
    ax.plot(fixed.total_drug, 100 * fixed.survived, color=GREY, linewidth=1.2, marker="o",
            markersize=3, label="Fixed dose (0 to 1)", zorder=2)
    for _, r in fixed[fixed.dose.isin([0.0, 0.5, 1.0])].iterrows():
        ax.annotate(f"{r.dose:g}", (r.total_drug, 100 * r.survived), textcoords="offset points",
                    xytext=(4, -9), fontsize=6.5, color=INK2)
    rnd = refs[refs.policy.str.startswith("random")].iloc[0]
    ax.plot(rnd.total_drug, 100 * rnd.survived, marker="x", color=GREY, markersize=6,
            linestyle="none", label="Random dose", zorder=2)
    for _, r in summary.iterrows():
        c = WEIGHT_COLOURS[r.weight]
        ax.errorbar(r.total_drug_mean, 100 * r.survival_rate_mean,
                    xerr=r.total_drug_ci95, yerr=100 * r.survival_rate_ci95,
                    fmt="o", color=c, markersize=6, elinewidth=1.2, capsize=2,
                    markeredgecolor="white", markeredgewidth=1, zorder=3,
                    label=f"DQN, w = {r.weight:g}")
    ax.set_xlabel(f"Total drug per course (mean over {n_patients} patients)")
    ax.set_ylabel("Patients surviving 150 days (%)")
    ax.set_xlim(left=0)
    ax.legend(loc="lower right", frameon=False, fontsize=6.5, labelcolor=INK,
              title=f"DQN points: mean ± 95% CI, {n_seeds} seeds", title_fontsize=6.5)
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)


def plot_curves(curves, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.3), sharex=True, gridspec_kw={"hspace": 0.16})
    for ax in (a1, a2):
        style(ax)
    for w, _ in WEIGHTS:
        runs = curves[w]
        steps = runs[0]["timesteps"].to_numpy() / 1e6
        S = 100 * np.vstack([r["survived"].to_numpy() for r in runs])
        D = np.vstack([r["total_drug"].to_numpy() for r in runs])
        c = WEIGHT_COLOURS[w]
        for ax, M in ((a1, S), (a2, D)):
            m = M.mean(0)
            sd = M.std(0, ddof=1) if len(runs) > 1 else np.zeros_like(m)
            ax.fill_between(steps, m - sd, m + sd, color=c, alpha=0.15, linewidth=0)
            ax.plot(steps, m, color=c, linewidth=1.5, label=f"w = {w:g}")
    for ax, tag in ((a1, "(a)"), (a2, "(b)")):
        ax.text(-0.30, 1.02, tag, transform=ax.transAxes, fontsize=8,
                fontweight="bold", color=INK, ha="left", va="top")
    a1.set_ylabel("Survival (%), 10 patients")
    a2.set_ylabel("Total drug per course")
    a1.tick_params(labelbottom=True)   # x numbers on both panels; drop this line
    a2.set_xlabel("Training steps (millions)")
    a1.legend(loc="lower right", frameon=False, fontsize=6.5, labelcolor=INK,
              title="mean ± std over seeds", title_fontsize=6.5)
    a2.set_ylim(bottom=0)
    fig.align_ylabels((a1, a2))
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    where = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "raw")
    per_seed, curves = load(where)
    refs, refs_folder = load_references(where)
    summary = by_weight(per_seed)
    text = hypothesis(per_seed)

    os.makedirs(os.path.join("results", "summary"), exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    per_seed.to_csv(os.path.join("results", "summary", "contrib_s2_per_seed.csv"), index=False)
    summary.to_csv(os.path.join("results", "summary", "contrib_s2_by_weight.csv"), index=False)
    with open(os.path.join("results", "summary", "contrib_s2_hypothesis.txt"), "w") as f:
        f.write(text + f"\n\nReference policies from: {refs_folder}\n")
    plot_tradeoff(summary, refs, os.path.join("figures", "contrib_s2_tradeoff"),
                  int(summary.n_seeds.min()), int(per_seed.n_patients.min()))
    plot_curves(curves, os.path.join("figures", "contrib_s2_learning_curves"))

    pd.set_option("display.width", 200)
    print(f"Runs per weight: {per_seed.groupby('weight').size().to_dict()} | "
          f"patients per run: {sorted(per_seed.n_patients.unique())} | "
          f"git commits: {sorted(per_seed.git_commit.unique())}\n")
    show = summary[["weight", "n_seeds"] + [f"{m}_{s}" for m in METRICS[:4] for s in ("mean", "ci95")]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3g}" if abs(v) < 1e-3 and v else f"{v:.3f}"))
    print("\n" + text)
    print(f"\nReference policies: {refs_folder}")
    print("Saved results/summary/contrib_s2_per_seed.csv, contrib_s2_by_weight.csv, contrib_s2_hypothesis.txt")
    print("Saved figures/contrib_s2_tradeoff.png/.pdf and figures/contrib_s2_learning_curves.png/.pdf")


if __name__ == "__main__":
    main()
