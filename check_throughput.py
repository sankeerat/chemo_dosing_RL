"""Check Section 7.7 against run_info.json. Run from the project folder."""
import collections
import glob
import json
import os

rows, hw = [], collections.defaultdict(collections.Counter)
for f in sorted(glob.glob(os.path.join("results", "raw", "**", "run_info.json"), recursive=True)):
    info = json.load(open(f))
    for k in ("processor", "platform", "cpu_count", "python", "torch", "sb3", "gymnasium"):
        if info.get(k) is not None:
            hw[k][str(info[k])] += 1
    sps = info.get("train_steps_per_second")
    if sps is None:
        continue
    cfgf = os.path.basename(str(info.get("config_file", "?")))
    steps = None
    cj = os.path.join(os.path.dirname(f), "config.json")
    if os.path.exists(cj):
        steps = json.load(open(cj)).get("steps")
    rows.append((cfgf, float(sps), float(info.get("train_seconds", 0)) / 60.0, steps))

if not rows:
    raise SystemExit("No run_info.json files found under results/raw/")

# ---- 7.7: "an Intel Core i9-13900H laptop with 20 logical cores"
print("HARDWARE AND VERSIONS  (7.7 names the processor and 20 logical cores)")
for k in ("processor", "platform", "cpu_count", "python", "torch", "sb3", "gymnasium"):
    for val, n in hw[k].most_common():
        print(f"  {k:<11} {val[:66]:<66} ({n} runs)")
    if len(hw[k]) > 1:
        print(f"  ^^ {k} IS NOT CONSTANT across runs - 7.7 implies one machine")
print("  NOTE: RAM is not recorded in run_info, so '16 GB' cannot be checked here.\n")

# ---- 7.7: "roughly 340 and 1,380 steps per second"; "about 48 ... about 15 minutes"
sps_all = [r[1] for r in rows]
print(f"THROUGHPUT  ({len(rows)} runs)")
print(f"  train_steps_per_second   min {min(sps_all):8.1f}   max {max(sps_all):8.1f}")
print(f"    paper says 'roughly 340 and 1,380'")
print(f"  minutes for 1M at those extremes   slowest {1_000_000/min(sps_all)/60:5.1f}   fastest {1_000_000/max(sps_all)/60:5.1f}")
print(f"  minutes for 1M at the paper's rates  348/s {1_000_000/348/60:5.1f}   1130/s {1_000_000/1130/60:5.1f}")
print(f"    paper says 'about 48 minutes unplugged and about 15 minutes on mains power'")
print(f"    compare the SECOND line: 7.7 derives 48/15 from 348 and 1130, not from the extremes\n")

print("BY CONFIG  (7.7: 'the same configuration ... about 348 on battery, about 1,130 plugged in')")
by = collections.defaultdict(list)
for cfg, sps, _, _ in rows:
    by[cfg].append(sps)
for cfg in sorted(by):
    v = by[cfg]
    print(f"  {cfg:<30} n={len(v):<3} min {min(v):8.1f}   max {max(v):8.1f}")

# ---- 7.7: "45 training runs of one million steps each ... a further twelve ... and four pilot runs"
print("\nRUN CENSUS  (7.7 claims 45 main + 12 repeats + 4 pilots = 61)")
steps_ct = collections.Counter(r[3] for r in rows)
for s, n in sorted(steps_ct.items(), key=lambda x: (x[0] is None, x[0])):
    print(f"  steps={str(s):<10} {n} runs")
pilots = [r for r in rows if "pilot" in r[0].lower()]
print(f"  folders with 'pilot' in config_file: {len(pilots)}")
print(f"  TOTAL run_info files with throughput: {len(rows)}")
print("  (7.7 reports 61; any excess should be the superseded pre-seed-fix baseline)")
