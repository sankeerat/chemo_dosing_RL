"""Table 6: do the reproducibility re-runs match the originals?

Run from the project folder:  python check_repro.py

Compares, for every re-run found:
  results/raw/policy_models/*      the four seed-0 retrains (--save-model)
  results/raw/provenance_check/*   the eight re-runs of seeds 3 and 4
against the matching original run in results/raw/ (top level).

Prints one row per comparison and flags any that do not match exactly.
"""
import glob, json, os
import pandas as pd

def load(folder):
    cfg = json.load(open(os.path.join(folder, "config.json")))
    info = json.load(open(os.path.join(folder, "run_info.json")))
    fin = pd.read_csv(os.path.join(folder, "final.csv"))
    return {
        "weight": float(cfg.get("reward_weight", 1.0)),
        "seed": int(cfg["seed"]),
        "commit": info.get("git_commit", "not recorded"),
        "n": len(fin),
        "survival": fin["survived"].mean(),
        "drug": fin["total_drug"].mean(),
        "return": fin["return"].mean(),
    }

where = os.path.join("results", "raw")
originals = {}
for f in sorted(glob.glob(os.path.join(where, "contrib_s2_*"))):
    if os.path.isdir(f) and os.path.exists(os.path.join(f, "final.csv")):
        r = load(f)
        originals[(r["weight"], r["seed"])] = r

rows = []
for sub in ("policy_models", "provenance_check"):
    for f in sorted(glob.glob(os.path.join(where, sub, "*"))):
        if not os.path.isdir(f) or not os.path.exists(os.path.join(f, "final.csv")):
            continue
        r = load(f)
        o = originals.get((r["weight"], r["seed"]))
        if o is None:
            print(f"  no original found for w={r['weight']:g} seed={r['seed']} ({sub})")
            continue
        rows.append({
            "check": sub, "w": r["weight"], "seed": r["seed"],
            "orig_commit": o["commit"], "rerun_commit": r["commit"],
            "survival_o": o["survival"], "survival_r": r["survival"],
            "drug_o": o["drug"], "drug_r": r["drug"],
            "return_o": o["return"], "return_r": r["return"],
            "exact": (o["survival"] == r["survival"] and o["drug"] == r["drug"] and o["return"] == r["return"]),
        })

d = pd.DataFrame(rows).sort_values(["check", "w", "seed"])
pd.set_option("display.width", 200)
print(d.to_string(index=False))
print()
print(f"comparisons: {len(d)}   exact matches: {int(d['exact'].sum())}")
print("originals found at top level:", len(originals))
print("distinct commits among originals:", sorted({v['commit'] for v in originals.values()}))
