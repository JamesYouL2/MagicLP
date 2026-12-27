"""E57's tables: each group's gain, and each part pooled over groups. SE is over pairs; `spread` is the SE over groups."""
import json, os, statistics as st, collections
D = os.path.expanduser("~/magiclp-e57-2026-12-27"); j = json.load(open(D + "/jobs.json")); G = collections.defaultdict(lambda: collections.defaultdict(list)); bad = n = miss = 0
for m in j["matches"]:
    p = f"{D}/out/{m['part']}.{m['a']}.vs.{m['b']}@{m['set']}.json"
    if not os.path.exists(p): miss += 1; continue
    d = json.load(open(p)); n += d["totals"]["games"]; bad += d["totals"]["invalid"] + d["totals"]["errors"] + d["totals"]["internal"]
    x = d["pair_scores"]; G[m["part"]][m["group"]].append((st.mean(x), st.variance(x) / len(x), m["set"]))
print(f"{n} games, {bad} faults, {miss} matches missing")
for part in ("B", "C3", "C2", "A", "D"):
    if part not in G: continue
    print("\n" + part); means = []
    for g, v in sorted(G[part].items()):
        a = st.mean(s for s, _, _ in v); se = sum(x for _, x, _ in v) ** .5 / len(v); means.append(a)
        print(f"  {g:18s} {a:.4f} +- {se:.4f}  ({len(v)} matches)" + ("  " + " ".join(f"{s}:{st.mean(q for q, _, t in v if t == s):.3f}" for s in "FRA HOB ECL TMT MSH TLA".split()) if part == "D" and not g.startswith("magiclp") else ""))
    if part in ("A", "C2"): print(f"  ALL {len(means)} groups: {st.mean(means):.4f}, spread {st.stdev(means) / len(means) ** .5 if len(means) > 1 else 0:.4f}; above .5: {sum(a > .5 for a in means)}")
