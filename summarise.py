"""Summarise all runs of one config: table of per-seed results + mean ± std, and a learning-curve figure.

Usage (from the project folder, with the venv active):
    python summarise.py baseline_s1                                         # looks in results/raw/
    python summarise.py baseline_s1 results/raw/baseline_s1_after_seed_fix  # looks in that folder

Reads every run folder <folder>/<config>_seed<N>_<timestamp>/ (only directly inside the
given folder; sub-folders such as baseline_s1_before_seed_fix/ are ignored) and writes:
    results/summary/<config>_per_seed.csv    one row per seed
    results/summary/<config>_summary.csv     mean, std, min, max over seeds
    figures/<config>_learning_curve.png/.pdf return and drug use during training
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

LAST_N = 10  # number of final checkpoints averaged for the stability measure

# Published reference (DTR-Bench, Luo et al. 2024, Table VII(a), AhnChemoEnv, original setting)
DTRBENCH_DQN = (214.18, 141.64)

# Colours (reference data-viz palette): series 1 for DQN, series 2 for the published result,
# greys for the simple-policy references. Text stays in neutral ink.
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"


def load_runs(config, where):
    folders = sorted(glob.glob(os.path.join(where, f"{config}_seed*_*")))
    folders = [f for f in folders if os.path.isdir(f)]
    if not folders:
        sys.exit(f"No run folders found for '{config}' in {where}")
    runs, configs = [], []
    for f in folders:
        cfg = json.load(open(os.path.join(f, "config.json")))
        info = json.load(open(os.path.join(f, "run_info.json")))
        runs.append({
            "folder": f, "seed": cfg["seed"], "cfg": cfg, "info": info,
            "final": pd.read_csv(os.path.join(f, "final.csv")),
            "learning": pd.read_csv(os.path.join(f, "learning.csv")),
            "baselines": pd.read_csv(os.path.join(f, "baselines.csv")),
        })
        configs.append({k: v for k, v in cfg.items() if k not in ("seed", "run_id")})
    seeds = [r["seed"] for r in runs]
    if len(set(seeds)) != len(seeds):
        sys.exit(f"More than one folder for the same seed: {sorted(seeds)}. Move extra folders out of results/raw/.")
    if any(c != configs[0] for c in configs):
        sys.exit("Runs were made with different settings; check their config.json files.")
    return sorted(runs, key=lambda r: r["seed"])


def per_seed_table(runs):
    rows = []
    for r in runs:
        fin, lrn = r["final"], r["learning"]
        rows.append({
            "seed": r["seed"],
            "run_id": r["info"].get("run_id"),
            "git_commit": r["info"].get("git_commit", "not recorded"),
            "final_return": fin["return"].mean(),
            "survival_rate": fin["survived"].mean(),
            "total_drug": fin["total_drug"].mean(),
            "final_tumour": fin["final_tumour"].mean(),
            "min_normal_rel": fin["min_normal_rel"].mean(),
            f"last{LAST_N}_checkpoint_return": lrn["return"].tail(LAST_N).mean(),
            "train_minutes": r["info"]["train_seconds"] / 60,
            "steps_per_second": r["info"]["train_steps_per_second"],
        })
    return pd.DataFrame(rows)


def summary_table(per_seed):
    numeric = per_seed.drop(columns=["seed", "run_id", "git_commit"])
    return pd.DataFrame({"mean": numeric.mean(), "std": numeric.std(ddof=1),
                         "min": numeric.min(), "max": numeric.max(), "n_seeds": len(per_seed)})


def plot(config, runs, out_base):
    steps = runs[0]["learning"]["timesteps"].to_numpy()
    R = np.vstack([r["learning"]["return"].to_numpy() for r in runs])
    D = np.vstack([r["learning"]["total_drug"].to_numpy() for r in runs])
    base = runs[0]["baselines"].set_index("policy")
    fixed = base.drop(index="random")
    best_fixed = fixed["return"].idxmax()
    best_fixed_return, best_fixed_drug = fixed.loc[best_fixed, ["return", "total_drug"]]
    random_return = np.mean([r["baselines"].set_index("policy").loc["random", "return"] for r in runs])
    random_drug = np.mean([r["baselines"].set_index("policy").loc["random", "total_drug"] for r in runs])
    x = steps / 1e6

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "font.family": "sans-serif"})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.14})
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)

    # Top: return
    m, s = R.mean(0), R.std(0, ddof=1)
    ax1.fill_between(x, m - s, m + s, color=BLUE, alpha=0.2, linewidth=0)
    ax1.plot(x, m, color=BLUE, linewidth=1.5, label=f"DQN, mean ± std ({len(runs)} seeds)")
    ax1.axhline(DTRBENCH_DQN[0], color=ORANGE, linewidth=1.2, linestyle="--",
                label=f"DTR-Bench DQN ({DTRBENCH_DQN[0]:.1f} ± {DTRBENCH_DQN[1]:.1f})")
    # Both references are plotted. They differ by ~2 units on a ~1000-unit axis, i.e.
    # 0.36 pt against a 1.2 pt line, so they cannot be resolved at this scale whatever
    # the styling. Giving them the SAME dash pattern makes them overlap into one
    # slightly thicker line; a dashed plus a dotted line interleaved into a boxy smear.
    for y in (best_fixed_return, random_return):
        ax1.axhline(y, color=GREY, linewidth=1.2, linestyle=(0, (6, 3)))
    ax1.text(x[0], max(best_fixed_return, random_return) + 22,
             f"best fixed dose ({best_fixed_return:.0f}) and random ({random_return:.0f})",
             fontsize=6.5, color=INK2, va="bottom")
    ax1.set_ylabel("Episode return")
    ax1.legend(loc="lower right", frameon=False, fontsize=6.5, labelcolor=INK)

    # Bottom: drug per treatment course
    m, s = D.mean(0), D.std(0, ddof=1)
    ax2.fill_between(x, np.maximum(m - s, 0), m + s, color=BLUE, alpha=0.2, linewidth=0)
    ax2.plot(x, m, color=BLUE, linewidth=1.5)
    for y in (best_fixed_drug, random_drug):
        ax2.axhline(y, color=GREY, linewidth=1.2, linestyle=(0, (6, 3)))
    ax2.text(x[0], max(best_fixed_drug, random_drug) - 3,
             f"best fixed dose ({best_fixed_drug:.0f}) and random ({random_drug:.0f})",
             fontsize=6.5, color=INK2, va="top")
    ax2.set_ylabel("Total drug per course")
    ax1.tick_params(labelbottom=True)   # x numbers on both panels; drop this line
    ax2.set_xlabel("Training steps (millions)")
    # headroom above the reference lines: without it they sit at ~97% of the panel
    # height and, with the top spine hidden, read as clipped
    ax2.set_ylim(0, max(best_fixed_drug, random_drug) * 1.18)

    for ax, tag in ((ax1, "(a)"), (ax2, "(b)")):
        ax.text(-0.30, 1.02, tag, transform=ax.transAxes, fontsize=8,
                fontweight="bold", color=INK, ha="left", va="top")

    fig.align_ylabels((ax1, ax2))
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit("Usage: python summarise.py <config name, e.g. baseline_s1> [folder with the run folders]")
    config = sys.argv[1]
    where = sys.argv[2] if len(sys.argv) == 3 else os.path.join("results", "raw")
    runs = load_runs(config, where)
    per_seed = per_seed_table(runs)
    summary = summary_table(per_seed)

    os.makedirs(os.path.join("results", "summary"), exist_ok=True)
    per_seed.to_csv(os.path.join("results", "summary", f"{config}_per_seed.csv"), index=False)
    summary.to_csv(os.path.join("results", "summary", f"{config}_summary.csv"))
    plot(config, runs, os.path.join("figures", f"{config}_learning_curve"))

    pd.set_option("display.width", 200)
    print(f"Config {config}: {len(runs)} seeds {per_seed['seed'].tolist()} from {where}\n")
    fmt = lambda v: f"{v:.3g}" if abs(v) < 1e-3 and v != 0 else f"{v:.3f}"
    print(per_seed.to_string(index=False, float_format=fmt), "\n")
    print(summary.to_string(float_format=fmt), "\n")
    print(f"Saved results/summary/{config}_per_seed.csv, results/summary/{config}_summary.csv")
    print(f"Saved figures/{config}_learning_curve.png and .pdf")


if __name__ == "__main__":
    main()
