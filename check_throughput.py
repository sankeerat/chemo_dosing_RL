"""Check Section 7.7's throughput and timing figures against run_info.json.

Run from the project folder, with the venv active:
    python check_throughput.py

Reads every results/raw/**/run_info.json and prints:
  - the overall min and max of train_steps_per_second   (7.7: "roughly 340 and 1,380")
  - the same, grouped by config                         (7.7: "the same configuration ...
    about 348 on battery and about 1,130 plugged in")
  - the implied minutes for a one-million-step run      (7.7: "about 48 minutes unplugged
    and about 15 minutes on mains power")
"""
import collections
import glob
import json
import os

rows = []
for f in sorted(glob.glob(os.path.join("results", "raw", "**", "run_info.json"), recursive=True)):
    info = json.load(open(f))
    sps = info.get("train_steps_per_second")
    if sps is None:
        continue
    rows.append((os.path.basename(info.get("config_file", "?")), float(sps),
                 float(info.get("train_seconds", 0)) / 60.0))

if not rows:
    raise SystemExit("No run_info.json files found under results/raw/")

sps_all = [r[1] for r in rows]
print(f"{len(rows)} runs found\n")
print(f"train_steps_per_second   min {min(sps_all):8.1f}   max {max(sps_all):8.1f}")
print(f"  paper says 'roughly 340 and 1,380'")
print()
print(f"minutes for 1M steps at those rates:"
      f"  slowest {1_000_000/min(sps_all)/60:5.1f}   fastest {1_000_000/max(sps_all)/60:5.1f}")
print(f"  paper says 'about 48 minutes unplugged and about 15 minutes on mains power'")
print()
print("by config (the paper's 'same configuration' claim):")
by = collections.defaultdict(list)
for cfg, sps, _ in rows:
    by[cfg].append(sps)
for cfg in sorted(by):
    v = by[cfg]
    print(f"  {cfg:<28} n={len(v):<3} min {min(v):8.1f}   max {max(v):8.1f}")
