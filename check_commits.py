import glob
import json
import os
from collections import defaultdict

# 9.6: "The forty contribution runs span two commits, seeds 0 to 4 at the first and
#       seeds 5 to 9 at the second, the latter added when the grid was extended from
#       five seeds to ten. Eight of the forty, seeds 3 and 4 at all four weights, were
#       recorded as having been executed with uncommitted changes present."

by_commit, by_seed = defaultdict(list), defaultdict(set)
for f in sorted(glob.glob(os.path.join("results", "raw", "contrib_s2_*"))):
    if not os.path.isdir(f):
        continue
    ci = os.path.join(f, "config.json")
    ri = os.path.join(f, "run_info.json")
    if not (os.path.exists(ci) and os.path.exists(ri)):
        continue
    cfg, info = json.load(open(ci)), json.load(open(ri))
    w, seed = float(cfg.get("reward_weight", 1.0)), int(cfg["seed"])
    commit = info.get("git_commit", "not recorded")
    by_commit[commit].append((w, seed))
    by_seed[seed].add(commit)

total = sum(len(v) for v in by_commit.values())
print(f"{total} contribution runs at top level\n")
for commit in sorted(by_commit):
    v = sorted(by_commit[commit])
    seeds = sorted({s for _, s in v})
    weights = sorted({w for w, _ in v})
    print(f"  {commit:<22} {len(v):>3} runs   seeds {seeds}   weights {weights}")

mod = [c for c in by_commit if c.endswith("-modified")]
print(f"\n  runs marked with uncommitted changes: {sum(len(by_commit[c]) for c in mod)} of {total}")
for c in mod:
    seeds = sorted({s for _, s in by_commit[c]})
    weights = sorted({w for w, _ in by_commit[c]})
    print(f"    {c}: seeds {seeds} at weights {weights}")
    print(f"      9.6 says eight of the forty, seeds 3 and 4 at all four weights")

print("\n  seed -> commit(s):")
for s in sorted(by_seed):
    print(f"    seed {s}: {sorted(by_seed[s])}")
print("    9.6 says seeds 0-4 at the first commit, seeds 5-9 at the second")
