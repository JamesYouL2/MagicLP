import json, sys, glob, os, math, collections
d = sys.argv[1]
groups = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(d, '*.jsonl'))):
    name = os.path.basename(f)[:-6].rsplit('_', 1)[0]
    for line in open(f, encoding='utf-8', errors='replace'):
        line = line.strip()
        if line:
            groups[name].append(json.loads(line))
def pairs(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r['seed']].append(r['a_score'])
    return {s: sum(v) / len(v) for s, v in by.items() if len(v) == 2}
res = {}
for name, rows in sorted(groups.items()):
    p = pairs(rows)
    xs = list(p.values()); n = len(xs)
    m = sum(xs) / n
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / max(n - 1, 1) / n)
    out = collections.Counter(r['outcome'] for r in rows)
    turns = sum(r['turns'] for r in rows) / len(rows)
    ms = sum(r['ms'] for r in rows) / len(rows)
    res[name] = p
    print(f"{name:12s} pairs {n:3d}  A score {m:.3f} ± {se:.3f}  outcomes {dict(out)}  turns {turns:.1f}  s/game {ms/1000:.1f}")
if 'mlp_med' in res and 'rnd_med' in res:
    common = sorted(set(res['mlp_med']) & set(res['rnd_med']))
    diff = [res['mlp_med'][s] - res['rnd_med'][s] for s in common]
    n = len(diff); m = sum(diff) / n
    se = math.sqrt(sum((x - m) ** 2 for x in diff) / max(n - 1, 1) / n)
    print(f"mlp_med - rnd_med on the same {n} deals: {m:+.3f} ± {se:.3f}")
