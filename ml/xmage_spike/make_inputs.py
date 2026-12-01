"""Inputs for the XMage pilot, from the FRA pack, the held-out decks and XMage's set files.

    python3 ml/xmage_spike/make_inputs.py <sim_FRA.json.gz> <heldout-64.json> <Mage.Sets/src/mage/sets> <out_dir>

Writes into out_dir:
- fra_vocab.json: card name -> MagicLP vocab row, built as ml/phase_spike/make_inputs.py builds it.
- fra_static.json: card name -> printed facts the bridge does not report (mana value,
  creature, land, the pack's keyword bits), for cards and tokens.
- decks/<label>.dck: each held-out deck XMage can build, as `N [SET:number] Name` lines.
- decks.json: the decks written, and the ones skipped with the cards XMage lacks.
"""
import gzip
import json
import os
import re
import sys

pack = json.load(gzip.open(sys.argv[1]))
decks = json.load(open(sys.argv[2]))
sets_dir, out = sys.argv[3], sys.argv[4]
os.makedirs(os.path.join(out, "decks"), exist_ok=True)

# Vocab rows: 0 none, then pack.cards by sorted grp id, then tokens by declared index.
ids = sorted({c["grp_id"] for c in pack["cards"]})
row = {g: i + 1 for i, g in enumerate(ids)}
cards, tokens = {}, {}
for c in pack["cards"]:
    cards.setdefault(c["name"], row[c["grp_id"]])
    if " // " in c["name"]:
        cards.setdefault(c["name"].split(" // ")[0], row[c["grp_id"]])
for i, t in enumerate(pack["tokens"]):
    name = t["def"]["name"]
    tokens.setdefault(name[:-6] if name.endswith(" token") else name, 1 + len(ids) + i)
json.dump({"size": 1 + len(ids) + len(pack["tokens"]), "cards": cards, "tokens": tokens},
          open(os.path.join(out, "fra_vocab.json"), "w"))


def facts(d: dict) -> dict:
    cost = d.get("cost") or {}
    mv = cost.get("generic", 0) + sum(cost.get("colored", [])) + sum(cost.get("hybrid", []))
    return {"mv": mv, "creature": "creature" in d.get("types", []), "land": "land" in d.get("types", []),
            "keywords": d.get("keywords", 0), "power": d.get("power"), "toughness": d.get("toughness")}


static = {"cards": {}, "tokens": {}}
for c in pack["cards"]:
    static["cards"].setdefault(c["name"], facts(c))
    for face in c["name"].split(" // "):
        static["cards"].setdefault(face, facts(c))
for t in pack["tokens"]:
    name = t["def"]["name"]
    static["tokens"].setdefault(name[:-6] if name.endswith(" token") else name, facts(t["def"]))
for b in pack["basic_lands"]:
    static["cards"].setdefault(b["def"]["name"], facts(b["def"]))
json.dump(static, open(os.path.join(out, "fra_static.json"), "w"))

# Deck lists by name.
name_of = {c["grp_id"]: c["name"] for c in pack["cards"]}
for b in pack["basic_lands"]:
    for g in b["grp_ids"]:
        name_of[g] = b["def"]["name"]
for c in pack["cards"]:
    for alias in c.get("arena_printing_aliases") or []:
        name_of[alias] = c["name"]

# XMage printings: FRA first, then any other set for reprints.
entry = re.compile(r'new SetCardInfo\("((?:[^"\\]|\\.)*)",\s*"?([^",]+)"?,')
code_re = re.compile(r'super\("[^"]*",\s*"([^"]+)"')
printing = {}
files = sorted(os.listdir(sets_dir), key=lambda f: f != "RealityFracture.java")
for f in files:
    src = open(os.path.join(sets_dir, f), encoding="utf-8", errors="replace").read()
    m = code_re.search(src)
    if not m:
        continue
    for name, num in entry.findall(src):
        printing.setdefault(name.replace('\\"', '"'), (m.group(1), num.strip()))


def lookup(name: str):
    return printing.get(name) or printing.get(name.split(" // ")[0])


written, skipped = [], []
for d in decks:
    main = [name_of[g] for g in d["main"]]
    missing = sorted({n for n in main if lookup(n) is None})
    if missing:
        skipped.append({"label": d["label"], "missing": missing})
        continue
    counts = {}
    for n in main:
        counts[n] = counts.get(n, 0) + 1
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", d["label"])
    lines = [f"{k} [{lookup(n)[0]}:{lookup(n)[1]}] {n.split(' // ')[0]}" for n, k in sorted(counts.items())]
    with open(os.path.join(out, "decks", label + ".dck"), "w") as f:
        f.write("NAME:" + label + "\n" + "\n".join(lines) + "\n")
    written.append({"label": label, "colors": d.get("colors"), "cards": len(main)})
json.dump({"written": written, "skipped": skipped}, open(os.path.join(out, "decks.json"), "w"), indent=1)
print(f"{len(written)} decks written, {len(skipped)} skipped: {skipped}")
