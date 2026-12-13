"""Smallest example: check DTRGym's chemotherapy environment installs and runs.

Run from the folder that contains the DTRGym clone:
    python smoke_test.py
"""
import platform
import time

import gymnasium as gym
import numpy as np
import stable_baselines3
import DTRGym  # registers the environments; this import is required

print(f"Python {platform.python_version()} | gymnasium {gym.__version__} | "
      f"numpy {np.__version__} | SB3 {stable_baselines3.__version__}")

# 1. The README example
env = gym.make("AhnChemoEnv-discrete", n_act=11)
print("Action space:", env.action_space)            # expect Discrete(11)
print("Observation space:", env.observation_space)  # expect Box(3,): tumour, immune, drug

# 2. One full episode per fixed-dose policy, setting 1 (no noise)
env = gym.make("AhnChemoEnv-discrete-setting1", n_act=11)
for name, action in [("no drug", 0), ("mid dose", 3), ("max dose", 10)]:
    obs, info = env.reset(seed=0)
    total, steps, start = 0.0, 0, time.time()
    while True:
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        steps += 1
        if terminated or truncated:
            break
    tumour = info["state"]["Tumor Cell Population"]
    print(f"{name:9s} return={total:8.1f}  steps={steps:3d}  died={terminated}  "
          f"final tumour={tumour:.3f}  ({steps / (time.time() - start):.0f} steps/s)")

print("Smoke test passed.")
