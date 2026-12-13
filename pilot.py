"""Pilot run: train DQN on AhnChemoEnv (setting 1) and compare with fixed-dose policies.

Purpose: measure training speed on this machine, find a training budget at which
DQN beats fixed dosing, and get a first look at the DTR-Bench reproduction.

Usage (from the project folder, with the venv active):
    python pilot.py                      # defaults: 500k steps, seed 0
    python pilot.py --steps 300000 --seed 1

Writes everything to results/raw/pilot_<setting>_seed<seed>_<timestamp>/:
    config.json      every setting used for this run
    run_info.json    software versions, hardware, wall-clock time
    learning.csv     evaluation of the greedy policy every --eval-every steps
    baselines.csv    fixed-dose and random policies on the same evaluation patients
    final.csv        final DQN evaluation, one row per evaluation episode
"""
import argparse
import csv
import json
import os
import platform
import time
from datetime import datetime

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

import DTRGym  # registers the environments

N_ACT = 11          # dose levels 0, 0.1, ..., 1.0
DT_DAYS = 0.25      # one environment step = 6 hours


def make_env(setting):
    return gym.make(f"AhnChemoEnv-discrete-setting{setting}", n_act=N_ACT)


def run_episode(env, policy, seed):
    """Run one treatment course. `policy(obs) -> action index`. Returns clinical metrics."""
    obs, info = env.reset(seed=seed)
    n0 = info["state"]["Normal Cell Population"]
    total_return, total_drug, min_n_rel, steps = 0.0, 0.0, 1.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(policy(obs))
        obs, reward, terminated, truncated, info = env.step(action)
        total_return += float(reward)
        total_drug += (action / (N_ACT - 1)) * DT_DAYS
        min_n_rel = min(min_n_rel, info["state"]["Normal Cell Population"] / n0)
        steps += 1
    return {
        "return": total_return,
        "survived": int(not terminated),
        "days": steps * DT_DAYS,
        "total_drug": total_drug,
        "final_tumour": float(info["state"]["Tumor Cell Population"]),
        "min_normal_rel": min_n_rel,
    }


def evaluate(env, policy, seeds):
    return [run_episode(env, policy, s) for s in seeds]


def summarise(rows):
    keys = ["return", "survived", "total_drug", "final_tumour", "min_normal_rel"]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


class EvalCallback(BaseCallback):
    """Evaluate the greedy policy every `every` steps and record the results."""

    def __init__(self, env, seeds, every, log):
        super().__init__()
        self.env, self.seeds, self.every, self.log = env, seeds, every, log

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            greedy = lambda o: self.model.predict(o, deterministic=True)[0]
            s = summarise(evaluate(self.env, greedy, self.seeds))
            s["timesteps"] = self.num_timesteps
            s["wall_s"] = time.time() - self.log["start"]
            self.log["rows"].append(s)
            print(f"{self.num_timesteps:>8d} steps | return {s['return']:8.1f} | "
                  f"survived {s['survived']:.2f} | drug {s['total_drug']:6.2f} | "
                  f"{s['wall_s']:6.0f}s")
        return True


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--setting", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=5)
    args = p.parse_args()

    torch.set_num_threads(1)  # small network: one thread is faster and more repeatable
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join("results", "raw", f"pilot_s{args.setting}_seed{args.seed}_{stamp}")
    os.makedirs(out)

    eval_seeds = list(range(10_000, 10_000 + args.eval_episodes))  # same patients every time
    config = {**vars(args), "n_act": N_ACT, "eval_seeds": eval_seeds,
              "algo": "DQN", "policy": "MlpPolicy",
              "dqn_kwargs": {"gamma": args.gamma}, "note": "all other DQN settings: SB3 defaults"}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    eval_env = make_env(args.setting)

    # Fixed-dose and random baselines on the same evaluation patients
    rng = np.random.default_rng(args.seed)
    baselines = []
    for a in range(N_ACT):
        s = summarise(evaluate(eval_env, lambda o, a=a: a, eval_seeds))
        baselines.append({"policy": f"fixed dose {a / (N_ACT - 1):.1f}", **s})
    s = summarise(evaluate(eval_env, lambda o: rng.integers(N_ACT), eval_seeds))
    baselines.append({"policy": "random", **s})
    write_csv(os.path.join(out, "baselines.csv"), baselines)
    best = max(baselines, key=lambda r: r["return"])
    print(f"Best simple policy: {best['policy']} (return {best['return']:.1f})")

    # Train DQN
    log = {"start": time.time(), "rows": []}
    model = DQN("MlpPolicy", make_env(args.setting), gamma=args.gamma,
                seed=args.seed, device="cpu", verbose=0)
    model.learn(total_timesteps=args.steps,
                callback=EvalCallback(eval_env, eval_seeds, args.eval_every, log))
    train_time = time.time() - log["start"]
    write_csv(os.path.join(out, "learning.csv"), log["rows"])

    # Final evaluation
    greedy = lambda o: model.predict(o, deterministic=True)[0]
    final = evaluate(eval_env, greedy, eval_seeds)
    write_csv(os.path.join(out, "final.csv"), final)
    s = summarise(final)

    run_info = {
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "torch": torch.__version__, "sb3": stable_baselines3.__version__,
        "gymnasium": gym.__version__, "numpy": np.__version__,
        "train_seconds": round(train_time, 1),
        "train_steps_per_second": round(args.steps / train_time, 1),
    }
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    print(f"\nFinal DQN: return {s['return']:.1f} | survived {s['survived']:.2f} | "
          f"drug {s['total_drug']:.2f} | best simple policy return {best['return']:.1f}")
    print(f"Training: {train_time / 60:.1f} min, {run_info['train_steps_per_second']} steps/s")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
