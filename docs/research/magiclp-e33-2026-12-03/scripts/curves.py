"""E33 training curves: per 50 updates, from each arm's train/metrics.jsonl.

python3 curves.py RUN_DIR   (RUN_DIR holds {teach,control}/seed-{31,47}/train/metrics.jsonl)
"""
import collections
import json
import sys

root = sys.argv[1]
for arm in ("teach", "control"):
    for seed in ("31", "47"):
        rows = [json.loads(line) for line in open(f"{root}/{arm}/seed-{seed}/train/metrics.jsonl")]
        alarms = collections.Counter(a for r in rows for a in r["alarms"])
        print(arm, seed, len(rows), "updates; alarms", dict(alarms))
        for lo in range(0, len(rows), 50):
            seg = rows[lo:lo + 50]

            def mean(key):
                vals = [r[key] for r in seg if key in r and r[key] == r[key]]
                return sum(vals) / len(vals) if vals else float("nan")

            teach = [r.get("teach", {}) for r in seg]
            switched = sum(t.get("switched", 0) for t in teach) / max(sum(t.get("searched", 0) for t in teach), 1)
            print(f"  {lo:3d}-{lo + len(seg) - 1:3d} entropy {mean('entropy'):.3f} kl {mean('kl'):.4f}"
                  f" search_kl {mean('search_kl_before'):.3f}->{mean('search_kl_after'):.3f}"
                  f" switched {switched:.3f} entropy_inflation {sum('entropy_inflation' in r['alarms'] for r in seg)}")
