import glob
import os
import re
import sys

import pandas as pd

from analyse_contribution import welch_diff      # same function the paper's numbers came from

BASE_W, TEST_W = 1.0, 2.0

src = os.path.join("results", "summary", "contrib_s2_per_seed.csv")
if not os.path.exists(src):
    sys.exit(f"{src} not found - run analyse_contribution.py first")
ps = pd.read_csv(src)

# ---- 8.4: "at n = 5 the confidence interval on the drug difference ran from -13.8% to +37.5%"
#      9.3: "from 11.9% to 12.4%", "cutting the width of the interval by 40%"
print("DRUG DIFFERENCE, w = 1 vs w = 2, by number of seeds")
print(f"  {'n':<4}{'cut %':>9}{'lo %':>9}{'hi %':>9}{'width':>9}")
out = {}
for n in (5, 10):
    a = ps[(ps.weight == BASE_W) & (ps.seed < n)]
    b = ps[(ps.weight == TEST_W) & (ps.seed < n)]
    if len(a) < 2 or len(b) < 2:
        print(f"  {n:<4} only {len(a)} and {len(b)} seeds present")
        continue
    base = a["total_drug"].mean()
    d, lo, hi = welch_diff(a["total_drug"], b["total_drug"])
    cut, clo, chi = -100 * d / base, -100 * hi / base, -100 * lo / base
    out[n] = (cut, clo, chi)
    print(f"  {n:<4}{cut:>9.2f}{clo:>9.2f}{chi:>9.2f}{chi-clo:>9.2f}   (n_a={len(a)}, n_b={len(b)})")
print("  8.4 says n=5 ran from -13.8% to +37.5%; 9.3 says the estimate moved 11.9% -> 12.4%")
if 5 in out and 10 in out:
    w5, w10 = out[5][2] - out[5][1], out[10][2] - out[10][1]
    print(f"  width narrowed by {100*(w5-w10)/w5:.1f}%   (9.3 says 40%)")

# ---- 8.4: "the pilot runs ... all of which were completed before any experimental condition was run"
print("\nRUN TIMESTAMPS FROM FOLDER NAMES  (8.4: pilots finished before any experimental run)")
stamps = {}
for d in glob.glob(os.path.join("results", "raw", "*", "")):
    name = os.path.basename(d.rstrip(os.sep))
    m = re.search(r"(\d{8}-\d{6})$", name)
    if not m:
        continue
    kind = "pilot" if "pilot" in name else "reference" if "reference" in name else "experimental"
    stamps.setdefault(kind, []).append((m.group(1), name))
for kind in ("pilot", "experimental", "reference"):
    v = sorted(stamps.get(kind, []))
    if not v:
        print(f"  {kind:<13} none found")
        continue
    print(f"  {kind:<13} n={len(v):<3} earliest {v[0][0]}  latest {v[-1][0]}")
    print(f"  {'':<13} first: {v[0][1]}")
if stamps.get("pilot") and stamps.get("experimental"):
    last_pilot = max(stamps["pilot"])[0]
    first_exp = min(stamps["experimental"])[0]
    print(f"\n  last pilot {last_pilot} vs first experimental {first_exp}"
          f"  ->  {'ORDERED AS CLAIMED' if last_pilot < first_exp else 'NOT ORDERED AS CLAIMED'}")
