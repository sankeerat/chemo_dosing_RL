"""What do the trained policies actually DO? Dosing schedules per toxicity weight.

Usage (from the project folder, with the venv active):
    python rollout_policies.py                 # 50 evaluation patients per weight
    python rollout_policies.py 100             # 100 patients per weight

Needs run folders that contain model.zip, i.e. runs made with:
    python run.py configs/contrib_s2_w100.json --seed 0 --save-model

Searches results/raw/ AND its sub-folders, so the retrained seed-0 runs can be moved
into results/raw/policy_models/ to keep them out of analyse_contribution.py's way
(that script ignores sub-folders, and would otherwise see two runs for seed 0).

The per-weight results elsewhere say THAT a larger toxicity weight uses less drug and
loses survival. This script shows HOW: it replays each trained policy on the same
evaluation patients and records the dose it chooses at every step, so the treatment
schedule itself can be compared across weights.

Evaluation uses the ORIGINAL environment (no DoseWeight wrapper): the weight changed
how the agent was trained, not how it is judged. Same convention as run.py.

Writes:
    results/summary/policy_profiles.csv   per weight and timestep: mean dose, mean tumour, n alive
    results/summary/policy_summary.csv    per weight: schedule statistics (one row per seed)
    figures/policy_behaviour.png/.pdf     mean dose and mean tumour over time, per weight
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
from stable_baselines3 import DQN

from run import DT_DAYS, make_env

# Same sequential blue ramp as analyse_contribution.py, so the paper's figures agree.
WEIGHT_COLOURS = {0.5: "#84b9f3", 1.0: "#338ced", 2.0: "#1b64be", 4.0: "#0e3d7e"}
WEIGHT_STYLES = {0.5: (0, (1, 1.2)), 1.0: "-", 2.0: (0, (4, 1.5)), 4.0: (0, (1.2, 1.2, 4, 1.2))}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def find_models(where):
    """Every run folder that has a saved model, sub-folders included."""
    found = []
    for folder in sorted(glob.glob(os.path.join(where, "**", "model.zip"), recursive=True)):
        run = os.path.dirname(folder)
        try:
            cfg = json.load(open(os.path.join(run, "config.json")))
        except FileNotFoundError:
            print(f"  skipping {os.path.basename(run)}: no config.json")
            continue
        found.append({
            "folder": run,
            "weight": float(cfg.get("reward_weight", 1.0)),
            "seed": int(cfg["seed"]),
            "cfg": cfg,
        })
    return found


def rollout(model, env, seed, n_act):
    """One treatment course under the trained policy. Returns the per-step trace."""
    obs, info = env.reset(seed=seed)
    n0 = info["state"]["Normal Cell Population"]
    doses, tumour, normal = [], [], []
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(model.predict(obs, deterministic=True)[0])
        obs, _, terminated, truncated, info = env.step(action)
        doses.append(action / (n_act - 1))
        tumour.append(float(info["state"]["Tumor Cell Population"]))
        normal.append(info["state"]["Normal Cell Population"] / n0)
    return {
        "dose": np.array(doses),
        "tumour": np.array(tumour),
        "normal": np.array(normal),
        "survived": int(not terminated),
    }


def schedule_stats(trace):
    """Describe one treatment schedule: when, how much, how often."""
    d = trace["dose"]
    on = d > 0
    n_on = int(on.sum())
    starts = int(np.sum(on[1:] & ~on[:-1]) + (1 if on[:1].any() else 0))  # 0 -> dosing transitions
    return {
        "survived": trace["survived"],
        "episode_days": len(d) * DT_DAYS,
        "total_drug": float(d.sum() * DT_DAYS),
        "treatment_days": n_on * DT_DAYS,
        "first_dose_day": float(np.argmax(on) * DT_DAYS) if n_on else np.nan,
        "last_dose_day": float((len(d) - 1 - np.argmax(on[::-1])) * DT_DAYS) if n_on else np.nan,
        "mean_dose_while_treating": float(d[on].mean()) if n_on else 0.0,
        "max_dose": float(d.max()),
        "dosing_blocks": starts,
        "final_tumour": float(trace["tumour"][-1]),
    }


def pad(arrays, length):
    """Stack ragged per-patient traces into one array, NaN after each episode ends."""
    out = np.full((len(arrays), length), np.nan)
    for i, a in enumerate(arrays):
        out[i, :len(a)] = a
    return out


def main():
    n_patients = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    where = os.path.join("results", "raw")

    runs = find_models(where)
    if not runs:
        sys.exit(f"No run folders with model.zip found in {where}.\n"
                 "Retrain with --save-model, e.g.:\n"
                 "    python run.py configs/contrib_s2_w100.json --seed 0 --save-model")

    weights = sorted({r["weight"] for r in runs})
    print(f"Found {len(runs)} saved model(s) for weights {weights}; "
          f"{n_patients} patients each\n")

    profiles, summary = [], []
    for r in runs:
        cfg, w, seed = r["cfg"], r["weight"], r["seed"]
        n_act = cfg["n_act"]
        seeds = list(range(cfg["eval_seed_start"], cfg["eval_seed_start"] + n_patients))

        env = make_env(cfg)                       # original reward and dynamics
        model = DQN.load(os.path.join(r["folder"], "model"), device="cpu")

        traces = [rollout(model, env, s, n_act) for s in seeds]
        for s, t in zip(seeds, traces):
            summary.append({"weight": w, "seed": seed, "eval_seed": s, **schedule_stats(t)})

        longest = max(len(t["dose"]) for t in traces)
        dose = pad([t["dose"] for t in traces], longest)
        tum = pad([t["tumour"] for t in traces], longest)
        alive = (~np.isnan(dose)).sum(axis=0)
        for step in range(longest):
            profiles.append({
                "weight": w, "seed": seed, "step": step, "day": step * DT_DAYS,
                "mean_dose": float(np.nanmean(dose[:, step])),
                "mean_tumour": float(np.nanmean(tum[:, step])),
                "n_alive": int(alive[step]),
            })

        st = pd.DataFrame([s for s in summary if s["weight"] == w and s["seed"] == seed])
        print(f"w = {w:<4} seed {seed}: survival {100 * st['survived'].mean():5.1f}% | "
              f"drug {st['total_drug'].mean():6.2f} | "
              f"treating {st['treatment_days'].mean():6.1f} d | "
              f"last dose day {st['last_dose_day'].mean():6.1f} | "
              f"blocks {st['dosing_blocks'].mean():4.1f}")

    prof = pd.DataFrame(profiles)
    summ = pd.DataFrame(summary)
    os.makedirs(os.path.join("results", "summary"), exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    prof.to_csv(os.path.join("results", "summary", "policy_profiles.csv"), index=False)
    summ.to_csv(os.path.join("results", "summary", "policy_summary.csv"), index=False)

    print("\nPer weight (mean over patients, and over seeds if more than one saved):")
    by_w = summ.groupby("weight").agg(
        survival=("survived", lambda x: 100 * x.mean()),
        drug=("total_drug", "mean"),
        treating_days=("treatment_days", "mean"),
        first_dose=("first_dose_day", "mean"),
        last_dose=("last_dose_day", "mean"),
        dose_while_treating=("mean_dose_while_treating", "mean"),
        blocks=("dosing_blocks", "mean"),
        final_tumour=("final_tumour", "mean"),
    ).round(2)
    print(by_w.to_string())

    plot(prof, os.path.join("figures", "policy_behaviour"), n_patients)
    print("\nSaved results/summary/policy_profiles.csv, results/summary/policy_summary.csv")
    print("Saved figures/policy_behaviour.png and .pdf")


def plot(prof, path, n_patients):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 5.0), sharex=True)
    for w in sorted(prof["weight"].unique()):
        d = prof[prof["weight"] == w].groupby("day", as_index=False).mean(numeric_only=True)
        kw = dict(color=WEIGHT_COLOURS.get(w, INK2), linestyle=WEIGHT_STYLES.get(w, "-"),
                  linewidth=2, label=f"w = {w:g}")
        ax1.plot(d["day"], d["mean_dose"], **kw)
        ax2.plot(d["day"], d["mean_tumour"], **kw)

    ax1.set_ylabel("mean dose (fraction of max)", fontsize=8, color=INK)
    ax2.set_ylabel("mean tumour (relative)", fontsize=8, color=INK)
    ax1.tick_params(labelbottom=True)   # x numbers on both panels; drop this line
    ax2.set_xlabel("day", fontsize=8, color=INK)
    ax1.legend(frameon=False, fontsize=7, labelcolor=INK)
    for ax, tag, title in ((ax1, "(a)", "treatment schedule"), (ax2, "(b)", "tumour response")):
        ax.text(-0.30, 1.02, tag, transform=ax.transAxes, fontsize=8,
                fontweight="bold", color=INK, ha="left", va="top")
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7, colors=INK2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    fig.text(0.0, -0.02, f"Mean over {n_patients} evaluation patients still alive at each step.",
             fontsize=6, color=INK2)
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
