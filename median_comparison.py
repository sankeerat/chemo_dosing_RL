"""Compare DQN against fixed dosing on total drug, controlling for survival time.

Usage (from the project folder, with the venv active):
    python median_comparison.py

Why this exists, and what it found.

The original idea was that comparing MEDIAN drug would describe a typical patient
better than comparing means. Run on the real data, that turned out to be invalid,
and the reason is the useful part.

Total drug is CONFOUNDED WITH SURVIVAL TIME: a patient who dies early stops
receiving drug, so a policy that loses patients looks drug-sparing for the wrong
reason. For a fixed dose d the drug a full-course survivor receives is exactly
d * 150 (the episode is 150 days), which is what the fixed-dose medians come out
as, with zero-width bootstrap intervals. So more than half of those patients
survive the whole episode and their median is "a completer", while DQN's median is
a typical patient. The two medians measure different things and must not be
compared. The distributions also skew in OPPOSITE directions: fixed dosing is
left-skewed (deaths truncate drug), DQN is right-skewed (a minority get long
courses).

What this script therefore reports:
  1. mean and median per policy, with the skew, as evidence for the above;
  2. the mean-basis comparison, which is the headline claim, valid because it is
     made against fixed doses with statistically indistinguishable survival, which
     is what controls the confound;
  3. a secondary comparison among FULL-COURSE SURVIVORS only, which holds exposure
     fixed directly. Caveat to state if this is used: survival is an outcome of
     treatment, so conditioning on it is conditioning on a post-treatment variable.
     Report it as descriptive support, not as the primary comparison.

Reads (no retraining):
    results/raw/contrib_s2_w<tag>_seed<N>_<stamp>/final.csv   one row per patient
    results/raw/references_s2_<stamp>/per_patient.csv         one row per policy and patient
Sub-folders of results/raw/ are ignored, matching analyse_contribution.py.

Analysis convention, kept the same as analyse_contribution.py: one seed is one data
point. For DQN the median over patients is taken within each seed, then summarised
across seeds with a t interval. Fixed-dose policies have no training randomness, so
their median is taken over patients with a percentile-bootstrap interval.

Writes:
    results/summary/median_comparison.csv
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

WEIGHTS = [(0.5, "w050"), (1.0, "w100"), (2.0, "w200"), (4.0, "w400")]
DRUG = "total_drug"
BOOT = 10000
TINY = 1.0           # under one unit over a whole course is effectively no drug: ratios meaningless
RNG = np.random.default_rng(0)


def fmt(m, lo, hi):
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def need(df, cols, where):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        sys.exit(f"{where} is missing column(s) {missing}.\nColumns found: {list(df.columns)}")


def dqn_by_seed(where):
    """Median and mean drug per seed, per weight."""
    rows = []
    for w, tag in WEIGHTS:
        for folder in sorted(glob.glob(os.path.join(where, f"contrib_s2_{tag}_seed*_*"))):
            fin = os.path.join(folder, "final.csv")
            cfg = os.path.join(folder, "config.json")
            if not (os.path.exists(fin) and os.path.exists(cfg)):
                continue
            df = pd.read_csv(fin)
            need(df, [DRUG, "survived"], fin)
            seed = json.load(open(cfg))["seed"]
            surv = df[df["survived"] == 1]
            rows.append({"weight": w, "seed": seed, "n_patients": len(df),
                         "median_drug": float(df[DRUG].median()),
                         "mean_drug": float(df[DRUG].mean()),
                         "mean_drug_survivors": float(surv[DRUG].mean()) if len(surv) else float("nan"),
                         "n_survivors": len(surv),
                         "survival": 100 * float(df["survived"].mean())})
    if not rows:
        sys.exit(f"No contrib run folders with final.csv found in {where}.")
    d = pd.DataFrame(rows)
    dup = d[d.duplicated(["weight", "seed"], keep=False)]
    if len(dup):
        sys.exit("Duplicate (weight, seed) runs found at the top level of results/raw:\n"
                 + dup.to_string() + "\nMove the repeats into a sub-folder.")
    return d


def references(where):
    found = sorted(glob.glob(os.path.join(where, "references_s2_*", "per_patient.csv")))
    if not found:
        sys.exit(f"No references_s2_*/per_patient.csv found in {where}. Run eval_references.py first.")
    path = found[-1]
    df = pd.read_csv(path)
    need(df, ["policy", DRUG, "survived"], path)
    print(f"Reference policies from {path}\n")
    return df


def boot_median_ci(x):
    x = np.asarray(x, float)
    meds = np.median(RNG.choice(x, size=(BOOT, len(x)), replace=True), axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def t_ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def main():
    where = os.path.join("results", "raw")
    dqn = dqn_by_seed(where)
    refs = references(where)

    print("DQN, drug per patient: mean vs median (one seed = one data point)")
    print(f"{'w':>5} {'seeds':>6} {'mean of seed means':>26} {'mean of seed medians':>26} {'skew':>6}")
    summary = []
    for w, _ in WEIGHTS:
        g = dqn[dqn.weight == w]
        if g.empty:
            continue
        mm, mlo, mhi = t_ci(g.mean_drug)
        dm, dlo, dhi = t_ci(g.median_drug)
        print(f"{w:>5} {len(g):>6} {fmt(mm, mlo, mhi):>26} {fmt(dm, dlo, dhi):>26} "
              f"{mm/dm if dm else float('nan'):>6.2f}")
        sm, slo, shi = t_ci(g.mean_drug_survivors.dropna())
        summary.append({"policy": f"DQN w = {w:g}", "n": len(g), "basis": "seeds",
                        "mean_drug": mm, "mean_lo": mlo, "mean_hi": mhi,
                        "median_drug": dm, "median_lo": dlo, "median_hi": dhi,
                        "mean_drug_survivors": sm, "surv_lo": slo, "surv_hi": shi,
                        "survival": g.survival.mean()})

    print("\nFixed-dose and random policies, drug per patient (one patient = one data point)")
    print(f"{'policy':>24} {'n':>5} {'mean':>26} {'median':>26} {'skew':>6}")
    for pol, g in refs.groupby("policy", sort=False):
        mm, mlo, mhi = t_ci(g[DRUG])
        dm, dlo, dhi = boot_median_ci(g[DRUG])
        skew = mm / dm if dm > TINY else float("nan")
        print(f"{pol:>24} {len(g):>5} {fmt(mm, mlo, mhi):>26} {fmt(dm, dlo, dhi):>26} {skew:>6.2f}")
        sv = g[g["survived"] == 1]
        sm, slo, shi = t_ci(sv[DRUG]) if len(sv) > 1 else (float("nan"),) * 3
        summary.append({"policy": pol, "n": len(g), "basis": "patients",
                        "mean_drug": mm, "mean_lo": mlo, "mean_hi": mhi,
                        "median_drug": dm, "median_lo": dlo, "median_hi": dhi,
                        "mean_drug_survivors": sm, "surv_lo": slo, "surv_hi": shi,
                        "n_survivors": len(sv), "survival": 100 * g["survived"].mean()})

    base = next((r for r in summary if r["policy"] == "DQN w = 1"), None)
    if base:
        print(f"\nDQN at w = 1 against each fixed dose: drug reduction, mean vs median basis")
        print(f"{'fixed dose':>24} {'by mean':>10} {'by median':>11}   (survival: fixed vs DQN "
              f"{base['survival']:.1f}%)")
        for r in summary:
            if not r["policy"].startswith("fixed dose"):
                continue
            if r["mean_drug"] <= TINY or r["median_drug"] <= TINY:
                print(f"{r['policy']:>24} {'n/a':>10} {'n/a':>11}   "
                      f"(gives no drug; survival {r['survival']:.1f}%)")
                continue
            by_mean = 100 * (1 - base["mean_drug"] / r["mean_drug"])
            by_med = 100 * (1 - base["median_drug"] / r["median_drug"])
            print(f"{r['policy']:>24} {by_mean:>9.1f}% {by_med:>10.1f}%   "
                  f"(fixed survival {r['survival']:.1f}%)")
        print("\nUse the MEAN basis for the headline claim. The median basis is NOT valid here: "
              "for a fixed dose\nthe median is a full-course survivor (exactly dose x 150), "
              "while DQN's median is a typical patient.")

        print("\nSecondary comparison, FULL-COURSE SURVIVORS only (exposure held fixed)")
        print(f"{'fixed dose':>24} {'fixed drug':>12} {'DQN drug':>10} {'reduction':>10}   n (fixed/DQN)")
        for r in summary:
            if not r["policy"].startswith("fixed dose") or r["mean_drug"] <= TINY:
                continue
            fs, ds = r.get("mean_drug_survivors"), base.get("mean_drug_survivors")
            if not (fs and ds) or np.isnan(fs) or np.isnan(ds):
                continue
            print(f"{r['policy']:>24} {fs:>12.2f} {ds:>10.2f} {100*(1-ds/fs):>9.1f}%   "
                  f"{r.get('n_survivors', 0)}/{base['n']} seeds")
        print("\nCaveat if this is used: survival is an outcome of treatment, so restricting to "
              "survivors\nconditions on a post-treatment variable. Report it as descriptive support, "
              "not as the primary result.")

    os.makedirs(os.path.join("results", "summary"), exist_ok=True)
    out = os.path.join("results", "summary", "median_comparison.csv")
    pd.DataFrame(summary).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
