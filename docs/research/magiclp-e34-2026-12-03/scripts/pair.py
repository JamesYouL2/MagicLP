import json, math, sys
def stat(xs):
    n = len(xs); m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)
def load(n): return json.load(open(n + ".json"))
for name in sys.argv[1:]:
    if ":" in name:
        a, b = name.split(":"); A, B = load(a), load(b)
        m, se = stat([x - y for x, y in zip(A["pair_scores"], B["pair_scores"])])
        print(f"{a} - {b}: {m:+.3f} ± {se:.3f}")
    else:
        d = load(name); m, se = stat(d["pair_scores"]); t = d["totals"]
        half = len(d["pair_scores"]) // 2
        h = [stat(d["pair_scores"][:half])[0], stat(d["pair_scores"][half:])[0]]
        print(f"{name}: {m:.3f} ± {se:.3f} over {d['pairs']} pairs (halves {h[0]:.3f}/{h[1]:.3f}); errors {t['errors']}")
