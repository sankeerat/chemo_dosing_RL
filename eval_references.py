"""Evaluate simple reference policies on the same patients as the DQN final evaluation.

Usage (from the project folder, with the venv active):
    python eval_references.py configs/references_s2.json

Policies: every fixed dose (0, 0.1, ..., 1.0) and a uniformly random dose (repeated with
several random seeds). Each is run on the same evaluation patients as the DQN runs
(evaluation seeds eval_seed_start ... eval_seed_start + episodes - 1), with the original
reward, so all numbers are directly comparable with the contribution results.

Writes results/raw/<config name>_<timestamp>/:
    config.json       the exact config used
    run_info.json     run ID, git commit, software versions, hardware, wall-clock time
    references.csv    one row per policy: mean over patients (random: mean and std over its seeds)
    per_patient.csv   one row per policy and patient (raw results)
    log.txt           everything printed
"""
import json
import os
import platform
import sys
import time
import uuid
from datetime import datetime

import numpy as np
import stable_baselines3
import torch
import gymnasium as gym

from run import Tee, evaluate, git_commit, make_env, summarise, write_csv


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python eval_references.py configs/<name>.json")
    path = sys.argv[1]
    cfg = json.load(open(path))
    name = os.path.splitext(os.path.basename(path))[0]
    run_id = uuid.uuid4().hex[:8]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join("results", "raw", f"{name}_{stamp}")
    os.makedirs(out)
    sys.stdout = Tee(os.path.join(out, "log.txt"))
    print(f"Run {run_id} | config {name} | setting {cfg['setting']} | "
          f"{cfg['episodes']} patients | {out}")
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**cfg, "config_file": name, "run_id": run_id}, f, indent=2)

    n_act = cfg["n_act"]
    seeds = list(range(cfg["eval_seed_start"], cfg["eval_seed_start"] + cfg["episodes"]))
    env = make_env(cfg)  # original reward, no weighting
    start = time.time()
    summary_rows, patient_rows = [], []

    for a in range(n_act):
        dose = a / (n_act - 1)
        rows = evaluate(env, lambda o, a=a: a, seeds, n_act)
        s = summarise(rows)
        summary_rows.append({"policy": f"fixed dose {dose:.1f}", **s,
                             "survived_std_over_random_seeds": "", "drug_std_over_random_seeds": ""})
        patient_rows += [{"policy": f"fixed dose {dose:.1f}", **r} for r in rows]
        print(f"fixed dose {dose:.1f}: survived {s['survived']:.3f} | drug {s['total_drug']:6.2f} | "
              f"return {s['return']:8.1f} | {time.time() - start:5.0f}s", flush=True)

    rand = []
    for rs in cfg["random_policy_seeds"]:
        rng = np.random.default_rng(rs)
        rows = evaluate(env, lambda o: rng.integers(n_act), seeds, n_act)
        rand.append(summarise(rows))
        patient_rows += [{"policy": f"random (seed {rs})", **r} for r in rows]
        print(f"random seed {rs}: survived {rand[-1]['survived']:.3f} | drug {rand[-1]['total_drug']:6.2f} | "
              f"return {rand[-1]['return']:8.1f} | {time.time() - start:5.0f}s", flush=True)
    summary_rows.append({
        "policy": f"random (mean of {len(rand)} seeds)",
        **{k: float(np.mean([r[k] for r in rand])) for k in rand[0]},
        "survived_std_over_random_seeds": float(np.std([r["survived"] for r in rand], ddof=1)),
        "drug_std_over_random_seeds": float(np.std([r["total_drug"] for r in rand], ddof=1)),
    })

    write_csv(os.path.join(out, "references.csv"), summary_rows)
    write_csv(os.path.join(out, "per_patient.csv"), patient_rows)
    elapsed = time.time() - start
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump({"run_id": run_id, "config_file": name, "git_commit": git_commit(), "started": stamp,
                   "python": platform.python_version(), "platform": platform.platform(),
                   "processor": platform.processor(), "cpu_count": os.cpu_count(),
                   "torch": torch.__version__, "sb3": stable_baselines3.__version__,
                   "gymnasium": gym.__version__, "numpy": np.__version__,
                   "seconds": round(elapsed, 1)}, f, indent=2)
    best = max(summary_rows[:-1], key=lambda r: r["return"])
    print(f"\nBest fixed dose by return: {best['policy']} (survived {best['survived']:.3f}, "
          f"drug {best['total_drug']:.2f}, return {best['return']:.1f})")
    print(f"Done in {elapsed / 60:.1f} min. Saved to {out}")
    sys.stdout.file.close()
    sys.stdout = sys.stdout.stdout


if __name__ == "__main__":
    main()
