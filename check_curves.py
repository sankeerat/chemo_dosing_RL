import glob, os, pandas as pd
rows = []
for f in sorted(glob.glob(os.path.join("results","raw","baseline_s1_after_seed_fix","*","learning.csv"))):
    seed = os.path.basename(os.path.dirname(f)).split("_seed")[1].split("_")[0]
    d = pd.read_csv(f)
    pos = d[d["return"] > 0]["timesteps"].min()
    conv = d[d["timesteps"] >= 150000]
    med = conv["return"].median()
    dips = conv[conv["return"] < med - 25]
    rows.append({
        "seed": seed,
        "first_positive": int(pos),
        "min_after_150k": round(conv["return"].min(), 1),
        "max_after_150k": round(conv["return"].max(), 1),
        "median_after_150k": round(med, 1),
        "n_dips_below_med_minus_25": len(dips),
        "dip_steps": ";".join(str(int(t)) for t in dips["timesteps"]),
    })
print(pd.DataFrame(rows).to_string(index=False))
