"""Train and evaluate DQN on AhnChemoEnv from a configuration file.

Usage (from the project folder, with the venv active):
    python run.py configs/baseline_s1.json            # runs every seed in the config, one after another
    python run.py configs/baseline_s1.json --seed 2   # runs only seed 2 (must be listed in the config),
                                                      # so several seeds can run in parallel terminals
    python run.py configs/baseline_s1.json --seed 0 --save-model
                                                      # as above, and also save the trained network to
                                                      # model.zip, for policy analysis
    python run.py configs/baseline_s1.json --seed 3 --tag provenance_check
                                                      # write the run folder into
                                                      # results/raw/provenance_check/ instead, so a seed
                                                      # that has already been run is not counted twice

Every setting comes from the config file. Each seed in the config gets its own
run folder: results/raw/<config name>_seed<seed>_<timestamp>/ containing

With --save-model the run folder goes in results/raw/policy_models/ instead, and with
--tag NAME it goes in results/raw/NAME/ (--tag wins if both are given). Those runs
repeat a seed that has already been run, so keeping them in a sub-folder means
summarise.py and analyse_contribution.py (which ignore sub-folders) still see exactly
one run per seed, while rollout_policies.py (which searches sub-folders) finds any
saved models. The run folder contains
    config.json      the exact config used (copied), plus the seed
    run_info.json    run ID, software versions, hardware, wall-clock time
    learning.csv     greedy-policy evaluation every eval_every steps
    baselines.csv    fixed-dose and random policies on the same evaluation patients
    final.csv        final evaluation, one row per evaluation patient
    log.txt          everything printed during the run
    model.zip        the trained network (only with --save-model)
"""
import csv
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from datetime import datetime

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

import DTRGym  # registers the environments

DT_DAYS = 0.25  # one environment step = 6 hours


class Tee:
    """Print to the screen and to log.txt at the same time."""

    def __init__(self, path):
        self.file = open(path, "w")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


class SeededReset(gym.Wrapper):
    """Make training repeatable.

    DTRGym's reset() calls np.random.seed(seed). When SB3 resets an episode without a
    seed, that becomes np.random.seed(None), which reseeds numpy's global generator from
    the operating system. SB3's exploration and replay sampling use that same generator,
    so runs with the same seed gave different results. This wrapper gives every reset a
    seed drawn from a generator seeded with the run's seed, so the whole run is repeatable.
    It does not change the environment's dynamics or rewards.
    """

    def __init__(self, env, seed):
        super().__init__(env)
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = int(self.rng.integers(2**31 - 1))
        return self.env.reset(seed=seed, options=options)


class DoseWeight(gym.Wrapper):
    """Contribution: scale the drug penalty in the reward by w.

    DTRGym's reward is r = N/N0 - T/T0 - u (u = dose in [0, 1]), or -100 on the step
    the patient dies. This wrapper turns it into r = N/N0 - T/T0 - w*u by adding
    -(w - 1)*u on every non-terminal step. The death penalty, dynamics and observations
    are unchanged. w = 1 gives back the original reward exactly.
    """

    def __init__(self, env, w, n_act):
        super().__init__(env)
        self.w, self.n_act = w, n_act

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not terminated:
            u = int(action) / (self.n_act - 1)
            reward = float(reward) - (self.w - 1.0) * u
        return obs, reward, terminated, truncated, info


def git_commit():
    """The project's current git commit (+ '-modified' if there are uncommitted changes)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "*.py", "configs"],
                               capture_output=True, text=True).stdout.strip()
        return commit + ("-modified" if dirty else "")
    except Exception:
        return "unknown"


def make_env(cfg, seed=None, weighted=False):
    """Seeded + weighted for training; plain (original reward) for evaluation."""
    env = gym.make(f"AhnChemoEnv-discrete-setting{cfg['setting']}", n_act=cfg["n_act"])
    if weighted and cfg.get("reward_weight", 1.0) != 1.0:
        env = DoseWeight(env, cfg["reward_weight"], cfg["n_act"])
    return env if seed is None else SeededReset(env, seed)


def run_episode(env, policy, seed, n_act):
    """One treatment course. `policy(obs) -> action index`. Returns clinical metrics."""
    obs, info = env.reset(seed=seed)
    n0 = info["state"]["Normal Cell Population"]
    total_return, total_drug, min_n_rel, steps = 0.0, 0.0, 1.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(policy(obs))
        obs, reward, terminated, truncated, info = env.step(action)
        total_return += float(reward)
        total_drug += (action / (n_act - 1)) * DT_DAYS
        min_n_rel = min(min_n_rel, info["state"]["Normal Cell Population"] / n0)
        steps += 1
    return {
        "eval_seed": seed,
        "return": total_return,
        "survived": int(not terminated),
        "days": steps * DT_DAYS,
        "total_drug": total_drug,
        "final_tumour": float(info["state"]["Tumor Cell Population"]),
        "min_normal_rel": min_n_rel,
    }


def evaluate(env, policy, seeds, n_act):
    return [run_episode(env, policy, s, n_act) for s in seeds]


def summarise(rows):
    keys = ["return", "survived", "total_drug", "final_tumour", "min_normal_rel"]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


class EvalCallback(BaseCallback):
    """Evaluate the greedy policy every `every` steps."""

    def __init__(self, env, seeds, every, n_act, rows, start):
        super().__init__()
        self.env, self.seeds, self.every, self.n_act = env, seeds, every, n_act
        self.rows, self.start = rows, start

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            greedy = lambda o: self.model.predict(o, deterministic=True)[0]
            s = summarise(evaluate(self.env, greedy, self.seeds, self.n_act))
            s["timesteps"] = self.num_timesteps
            s["wall_s"] = round(time.time() - self.start, 1)
            self.rows.append(s)
            print(f"{self.num_timesteps:>8d} steps | return {s['return']:8.1f} | "
                  f"survived {s['survived']:.2f} | drug {s['total_drug']:6.2f} | "
                  f"{s['wall_s']:6.0f}s", flush=True)
        return True


def run_one(cfg, cfg_name, seed, save_model=False, tag=None):
    run_id = uuid.uuid4().hex[:8]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    # A run that repeats a seed already in the study is kept in its own sub-folder, so it
    # cannot be double-counted by the summary scripts (they glob only the top level).
    sub = tag or ("policy_models" if save_model else None)
    root = os.path.join("results", "raw", sub) if sub else os.path.join("results", "raw")
    out = os.path.join(root, f"{cfg_name}_seed{seed}_{stamp}")
    os.makedirs(out)
    sys.stdout = Tee(os.path.join(out, "log.txt"))
    print(f"Run {run_id} | config {cfg_name} | seed {seed} | "
          f"reward weight {cfg.get('reward_weight', 1.0)} | {out}")
    if sub:
        print(f"Kept in results/raw/{sub}/, so this seed is not counted twice by "
              "summarise.py or analyse_contribution.py.")

    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**cfg, "seed": seed, "config_file": cfg_name, "run_id": run_id}, f, indent=2)

    n_act = cfg["n_act"]
    start_seed = cfg["eval_seed_start"]
    eval_seeds = list(range(start_seed, start_seed + cfg["eval_episodes"]))
    base_seeds = list(range(start_seed, start_seed + cfg.get("baseline_episodes", cfg["eval_episodes"])))
    final_seeds = list(range(start_seed, start_seed + cfg.get("final_eval_episodes", cfg["eval_episodes"])))
    eval_env = make_env(cfg)

    # Fixed-dose and random baselines on the same evaluation patients
    rng = np.random.default_rng(seed)
    baselines = []
    for a in range(n_act):
        s = summarise(evaluate(eval_env, lambda o, a=a: a, base_seeds, n_act))
        baselines.append({"policy": f"fixed dose {a / (n_act - 1):.1f}", **s})
    s = summarise(evaluate(eval_env, lambda o: rng.integers(n_act), base_seeds, n_act))
    baselines.append({"policy": "random", **s})
    write_csv(os.path.join(out, "baselines.csv"), baselines)
    best = max(baselines, key=lambda r: r["return"])
    print(f"Best simple policy: {best['policy']} (return {best['return']:.1f})")

    # Train
    start = time.time()
    rows = []
    model = DQN("MlpPolicy", make_env(cfg, seed, weighted=True), seed=seed, device="cpu", verbose=0, **cfg["dqn"])
    model.learn(total_timesteps=cfg["steps"],
                callback=EvalCallback(eval_env, eval_seeds, cfg["eval_every"], n_act, rows, start))
    train_time = time.time() - start
    write_csv(os.path.join(out, "learning.csv"), rows)

    # Optional: keep the trained network so the policy can be analysed later.
    # Saving only serialises the network and does not draw random numbers, so a run
    # with --save-model is identical to the same run without it.
    if save_model:
        model.save(os.path.join(out, "model"))
        print(f"Saved model to {os.path.join(out, 'model.zip')}")

    # Final evaluation
    greedy = lambda o: model.predict(o, deterministic=True)[0]
    final = evaluate(eval_env, greedy, final_seeds, n_act)
    write_csv(os.path.join(out, "final.csv"), final)
    s = summarise(final)

    run_info = {
        "run_id": run_id, "config_file": cfg_name, "seed": seed, "git_commit": git_commit(),
        "started": stamp, "python": platform.python_version(),
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "torch": torch.__version__,
        "sb3": stable_baselines3.__version__, "gymnasium": gym.__version__,
        "numpy": np.__version__, "train_seconds": round(train_time, 1),
        "train_steps_per_second": round(cfg["steps"] / train_time, 1),
    }
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    print(f"\nFinal DQN: return {s['return']:.1f} | survived {s['survived']:.2f} | "
          f"drug {s['total_drug']:.2f} | best simple policy return {best['return']:.1f}")
    print(f"Training: {train_time / 60:.1f} min, {run_info['train_steps_per_second']} steps/s")
    print(f"Saved to {out}\n")
    sys.stdout.file.close()
    sys.stdout = sys.stdout.stdout


USAGE = "Usage: python run.py configs/<name>.json [--seed N] [--save-model] [--tag NAME]"


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith("--"):
        sys.exit(USAGE)
    path, rest = args[0], args[1:]

    save_model, only_seed, tag, i = False, None, None, 0
    while i < len(rest):
        if rest[i] == "--save-model":
            save_model, i = True, i + 1
        elif rest[i] == "--tag" and i + 1 < len(rest):
            tag = rest[i + 1]
            if os.sep in tag or (os.altsep and os.altsep in tag) or tag in (".", ".."):
                sys.exit(f"--tag must be a plain folder name, got {tag!r}")
            i += 2
        elif rest[i] == "--seed" and i + 1 < len(rest):
            try:
                only_seed = int(rest[i + 1])
            except ValueError:
                sys.exit(f"--seed needs a whole number, got {rest[i + 1]!r}\n{USAGE}")
            i += 2
        else:
            sys.exit(f"Unknown argument {rest[i]!r}\n{USAGE}")

    with open(path) as f:
        cfg = json.load(f)
    seeds = cfg["seeds"]
    if only_seed is not None:
        if only_seed not in seeds:
            sys.exit(f"Seed {only_seed} is not listed in {path} (seeds: {seeds})")
        seeds = [only_seed]
    torch.set_num_threads(1)  # small network: one thread is faster and more repeatable
    cfg_name = os.path.splitext(os.path.basename(path))[0]
    for seed in seeds:
        run_one(cfg, cfg_name, seed, save_model=save_model, tag=tag)


if __name__ == "__main__":
    main()
