import glob, os, pandas as pd
f = glob.glob(os.path.join("results","raw","baseline_s1_after_seed_fix","*seed0*","learning.csv"))
d = pd.read_csv(f[0])
last = d.iloc[-1]
print("seed 0, final checkpoint: step %d, return %.4f" % (last["timesteps"], last["return"]))
print("last ten checkpoints, mean: %.4f" % d.tail(10)["return"].mean())
