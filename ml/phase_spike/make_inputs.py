"""Inputs for the phase-rs spike, from the FRA pack and the held-out decks.

    python3 ml/phase_spike/make_inputs.py <sim_FRA.json.gz> <heldout-64.json> <out_dir>

Writes fra_vocab.json (card name -> MagicLP vocab row, as Vocab::of builds it:
0 none, then pack.cards by sorted grp id, then tokens by declared index; basic
lands have no row) and heldout64_names.json (the decks as card names).
"""
import gzip
import json
import os
import sys

pack = json.load(gzip.open(sys.argv[1]))
decks = json.load(open(sys.argv[2]))
out = sys.argv[3]

ids = sorted({c["grp_id"] for c in pack["cards"]})
row = {g: i + 1 for i, g in enumerate(ids)}
cards = {}
for c in pack["cards"]:
    cards.setdefault(c["name"], row[c["grp_id"]])
    if " // " in c["name"]:
        cards.setdefault(c["name"].split(" // ")[0], row[c["grp_id"]])
tokens = {}
for i, t in enumerate(pack["tokens"]):
    name = t["def"]["name"]
    tokens.setdefault(name[:-6] if name.endswith(" token") else name, 1 + len(ids) + i)
vocab = {"size": 1 + len(ids) + len(pack["tokens"]), "cards": cards, "tokens": tokens}
json.dump(vocab, open(os.path.join(out, "fra_vocab.json"), "w"))

name_of = {c["grp_id"]: c["name"] for c in pack["cards"]}
for b in pack["basic_lands"]:
    for g in b["grp_ids"]:
        name_of[g] = b["def"]["name"]
for c in pack["cards"]:
    for alias in c.get("arena_printing_aliases") or []:
        name_of[alias] = c["name"]
named = [{"label": d["label"], "colors": d.get("colors"), "main": [name_of[g] for g in d["main"]]} for d in decks]
json.dump(named, open(os.path.join(out, "heldout64_names.json"), "w"))
print(f"vocab {vocab['size']} rows, {len(cards)} names; {len(named)} decks")
