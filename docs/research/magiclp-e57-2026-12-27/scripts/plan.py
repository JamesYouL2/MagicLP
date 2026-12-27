"""E57: averaging saved nets from before E56. Writes jobs.json: soups to build (from box files) and matches to play.
Everything is fixed here before any match. Fresh seed 1,641,000,000; sim-engine-v491; next free seed 1,651,000,000.

A  end:    each arm's two seeds averaged at the last mark, against each seed.
B  count:  every run of a sweep (E20: 12, E19: 6, one common start) in disjoint groups of n, against MagicLP-2. Each size
           uses the same runs and 6,000 pairs in all, so sizes differ only in how many runs are averaged.
C2 equal:  two seeds averaged at half the training, against each seed at full training. Equal machine time.
C3 equal:  the same with 3 runs at a third and 6 runs at a sixth (E19, E20).
D  sixset: E53's four runs, E50's three, and successive final nets of the six-set line (six sets).
"""
import json, random
SEED = 1641000000; S6 = "FRA HOB ECL TMT MSH TLA".split()
P2 = {  # arm prefix -> (run, start mark, last mark); seeds are s31 and s47
 "e11": (["long-"], 0, 8), "e12": (["exploit-", "teacher-"], 0, 4), "e13": (["control-", "fullbatch-", "gap-", "lrdown-"], None, 10),
 "e14": (["control-", "both-", "lrdown2-"], None, 10), "e16": (["control-", "v21-"], 0, 4), "e17": (["control-", "deep-", "wide-"], 0, 6),
 "e18": (["control-", "aux-"], 0, 6), "e19": (["control-", "lam90-", "lam95-"], 0, 6),
 "e20": (["control-", "lam60-", "lam70-", "lam80-", "lr2-", "lr4-"], 0, 6), "e21": ([""], 0, 12), "e22": ([""], 12, 28), "e23": ([""], 28, 44),
 "e24": ([""], 0, 16), "e25": (["exploit-"], 0, 8), "e26": (["control-", "league-"], 0, 8), "e27": (["control-", "depth3-", "wide-"], 0, 8),
 "e31": (["control-", "search-"], 0, 6), "e33": (["control-", "teach-"], 0, 1), "e36": ([""], 0, 16)}
DUP = {("e19", "control-"), ("e19", "lam90-")}  # the same files as e18 control and e20 control: counted once in A and C2
nets = {}; M = []
def net(name, files): nets[name] = files; return name
def one(r, a, s, k): return net(f"{r}.{a}s{s}.k{k}", [f"{r}/nets/{a}s{s}-k{k:02d}.bin"])
def f(r, a, s, k): return f"{r}/nets/{a}s{s}-k{k:02d}.bin"
def match(part, group, a, b, st, pairs): M.append(dict(part=part, group=group, a=a, b=b, set=st, pairs=pairs))
# B
ref = net("magiclp-2", ["magiclp/magiclp-2.bin"])
for r, sizes in (("e20", (1, 2, 3, 4, 6, 12)), ("e19", (1, 2, 3, 6))):
    runs = [(a, s) for a in P2[r][0] for s in (31, 47)]; random.Random(57).shuffle(runs)
    for n in sizes:
        g = [runs[i:i + n] for i in range(0, len(runs), n)]
        for i, m in enumerate(g):
            match("B", f"{r}.n{n}", net(f"{r}.n{n}.{i}", [f(r, a, s, 6) for a, s in m]), ref, "FRA", 6000 // len(g))
    for n, k in ((3, 2), (6, 1)):
        for i in range(0, len(runs), n):
            soup = net(f"{r}.short{n}.{i // n}", [f(r, a, s, k) for a, s in runs[i:i + n]])
            for a, s in runs[i:i + n]: match("C3", f"{r}.{n}runs", soup, one(r, a, s, 6), "FRA", 500)
for r, (arms, start, last) in P2.items():
    for a in arms:
        if (r, a) not in DUP and start is not None and (last - start) % 2 == 0:
            h = start + (last - start) // 2; soup = net(f"{r}.{a}half", [f(r, a, s, h) for s in (31, 47)])
            for s in (31, 47): match("C2", f"{r}.{a}", soup, one(r, a, s, last), "FRA", 500)
for r, (arms, start, last) in P2.items():
    for a in arms:
        if (r, a) in DUP: continue
        soup = net(f"{r}.{a}end", [f(r, a, s, last) for s in (31, 47)])
        for s in (31, 47): match("A", f"{r}.{a}", soup, one(r, a, s, last), "FRA", 500)
# D
L = {"e50deep20": "e50/nets/deep20-r6", "e50deep67": "e50/nets/deep67-r6", "e50nodeep": "e50/nets/nodeep-r6", "e51": "e51/nets/u6800", "e52": "e52/nets/u13600",
     **{"e53" + x: f"e53/nets/{x}-r8" for x in ("deep10", "deep20", "deep30", "nodeep")}, "e55": "e55/nets/wide-r4"}
def six(name, members): return net(name, [L[m] + "/{SET}.bin" for m in members])
E53 = ["e53deep10", "e53deep20", "e53deep30", "e53nodeep"]; E50 = ["e50deep20", "e50deep67", "e50nodeep"]
D = [("e53.4runs", six("e53soup4", E53), E53), ("e53.2runs", six("e53soupA", E53[:2]), E53[:2]), ("e53.2runs", six("e53soupB", E53[2:]), E53[2:]),
     ("e50.3runs", six("e50soup3", E50), E50), ("line.2", six("line2", ["e53nodeep", "e55"]), ["e55"]), ("line.3", six("line3", ["e52", "e53nodeep", "e55"]), ["e55"]),
     ("line.4", six("line4", ["e51", "e52", "e53nodeep", "e55"]), ["e55"])]
for g, a, bs in D:
    for b in bs:
        six(b, [b])
        for s in S6: match("D", g, a, b, s, 500)
for n in (2, 3, 5): match("D", f"magiclp.{n}", net(f"mlp-last{n}", [f"magiclp/magiclp-{i}.bin" for i in range(8 - n, 8)]), net("magiclp-7", ["magiclp/magiclp-7.bin"]), "FRA", 1000)
o = {"B": 0, "C2": 1, "C3": 2, "A": 3, "D": 4}; M.sort(key=lambda m: (o[m["part"]] if m["group"][:3] != "e19" or m["part"] != "B" else 5))
json.dump(dict(seed=SEED, nets=nets, matches=M), open("jobs.json", "w"), indent=0)
import collections; c = collections.Counter(); 
for m in M: c[m["part"]] += m["pairs"]
print(len(nets), "nets", len(M), "matches", dict(c), sum(c.values()), "pairs")
