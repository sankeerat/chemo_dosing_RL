"""Are the reward's three terms on comparable scales? (Section 7.2)

Usage, from the project folder with the venv active:
    python check_reward_scales.py [n_patients]      # default 30

Needs the run folders that contain model.zip, same as rollout_policies.py.
"""
import os
import sys

import numpy as np
import pandas as pd
from stable_baselines3 import DQN

from rollout_policies import find_models
from run import make_env

N_PATIENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 30


def ratios(model, env, seed, n_act):
    """Every (N/N_0, T/T_0, u) the reward sees in one episode."""
    obs, info = env.reset(seed=seed)
    n0 = float(info["state"]["Normal Cell Population"])
    t0 = float(info["state"]["Tumor Cell Population"])
    n_rel, t_rel, dose = [1.0], [1.0], []          # reset state: both ratios are 1 by definition
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(model.predict(obs, deterministic=True)[0])
        obs, _, terminated, truncated, info = env.step(action)
        dose.append(action / (n_act - 1))
        n_rel.append(float(info["state"]["Normal Cell Population"]) / n0)
        t_rel.append(float(info["state"]["Tumor Cell Population"]) / t0)
    # the final state is never fed to the reward: the agent does not act from it
    return np.array(n_rel[:-1]), np.array(t_rel[:-1]), np.array(dose)


def main():
    runs = find_models(os.path.join("results", "raw"))
    if not runs:
        sys.exit("no run folders with model.zip under results/raw/")
    print(f"{len(runs)} policies, {N_PATIENTS} evaluation patients each\n")

    rows, N, T, U = [], [], [], []
    for r in runs:
        env = make_env(r["cfg"])                   # original reward: same convention as run.py
        model = DQN.load(os.path.join(r["folder"], "model.zip"), device="cpu")
        for p in range(N_PATIENTS):
            n_rel, t_rel, dose = ratios(model, env, 10_000 + p, r["cfg"]["n_act"])
            N.append(n_rel); T.append(t_rel); U.append(dose)
            rows.append({"weight": r["weight"], "seed": r["seed"],
                         "max_t_rel": t_rel.max(), "max_n_rel": n_rel.max(),
                         "min_n_rel": n_rel.min()})
    N, T, U = np.concatenate(N), np.concatenate(T), np.concatenate(U)

    print(f"pooled over {len(rows)} episodes, {len(N):,} reward evaluations\n")
    print(f"{'term':<26}{'min':>9}{'1%':>9}{'50%':>9}{'99%':>9}{'max':>9}")
    for name, v in (("N_t / N_0", N), ("T_t / T_0", T), ("u_t", U)):
        q = np.percentile(v, [1, 50, 99])
        print(f"{name:<26}{v.min():>9.3f}{q[0]:>9.3f}{q[1]:>9.3f}{q[2]:>9.3f}{v.max():>9.3f}")

    df = pd.DataFrame(rows)
    print("\nworst tumour excursion per episode (max T_t/T_0), by weight:")
    g = df.groupby("weight")["max_t_rel"]
    print(g.agg(["median", "mean", "max"]).round(3).to_string())

    print("\nshare of reward evaluations with each term above 2, and above 5:")
    for name, v in (("N_t / N_0", N), ("T_t / T_0", T)):
        print(f"  {name:<12} >2: {100*(v>2).mean():6.2f}%    >5: {100*(v>5).mean():6.2f}%")

    print("\nratio of the two cell terms (how lopsided the trade actually is):")
    print(f"  median T/T_0 over median N/N_0 = {np.median(T)/np.median(N):.2f}")
    print(f"  99th pct T/T_0 over median N/N_0 = {np.percentile(T,99)/np.median(N):.2f}")

    # Section 7.2: "Both cell terms are ratios to their own initial values and are of
    # order one over the course of an episode, and u_t lies in [0, 1] by construction."
    # N/N_0 is pinned by the 0.7 death threshold and a ceiling near 1.11; T/T_0 has a
    # ceiling near 1/b1/T_0 = 5, so only the data can settle it.
    print("\nVERDICT INPUTS - the claim is 'of order one over the course of an episode'.")
    print(f"  u_t within [0, 1]:                  {'YES' if U.min()>=0 and U.max()<=1 else 'NO'}")
    print(f"  N/N_0 stays within [0.5, 2]:        {'YES' if N.min()>=0.5 and N.max()<=2 else 'NO'}")
    print(f"  T/T_0 median within [0.5, 2]:       {'YES' if 0.5<=np.median(T)<=2 else 'NO'}")
    print(f"  T/T_0 99th percentile:               {np.percentile(T,99):.2f}")
    print(f"  T/T_0 worst single step:             {T.max():.2f}")


if __name__ == "__main__":
    main()
