"""Features v2: every mechanic a card uses, mapped through mechanics.json to a closed set of concepts.

card_features.py (v1) groups a card's operations into 18 families by substring and reads 32 keyword bits. Cards of
a set the net never played share little with it at that grain (E37, E38, E44). v2 adds, per card, which of
mechanics.json's concepts its definition uses, in five roles:

    eff    what its abilities do (DSL `op` names and their parameters; keywords an op grants)
    trig   what its triggers wait for (`trigger`)
    qual   the conditions, amounts and restrictions it checks (`when`, `amount`, `restriction`)
    cost   what it costs to use (`pay`, `kicker_keyword`)
    mech   what it is printed with: keyword bits, card fields (kicker, flashback, ...), and the keywords and
           ability words of its oracle text

A DSL name is split on `_` and read longest phrase first (`counter_spell` is a counterspell, `counter` alone a
counter); every word, keyword bit, card field and printed mechanic must be in the registry. `check` lists what
a pack uses that is not: a new set cannot train on v2 until its new mechanics are mapped. eff columns count
uses (capped at 4, scaled to 1); the rest are 0/1. Rows are card_features.py's (0 none, cards by grp id, tokens).

    python mechanics.py check --pack etl/sim/sim_TRK.json.gz [--pack ...]
    python mechanics.py show --pack etl/sim/sim_TRK.json.gz --card "Amok Time"
    python mechanics.py table --pack etl/sim/sim_TRK.json.gz --out mech.npz
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np

REGISTRY = Path(__file__).resolve().parent / "mechanics.json"
ROLES = ("eff", "trig", "qual", "cost", "mech")
ROLE_OF = {"op": "eff", "kind": "eff", "adjustment": "eff", "change": "eff", "select": "eff", "scope": "eff",
           "rest": "eff", "profile": "eff", "permission": "eff", "entry_stored_choice": "eff",
           "characteristic_pt": "eff", "mode_history": "eff", "cause": "eff",
           "trigger": "trig", "when": "qual", "amount": "qual", "restriction": "qual",
           "pay": "cost", "kicker_keyword": "cost"}
CAP = 4
DASH = "—"
NUMERALS = re.compile(r"[IV]+(, [IV]+)*")


class Registry:
    def __init__(self, path: Path = REGISTRY):
        data = json.loads(Path(path).read_text())
        self.concepts = list(data["concepts"])
        self.words: dict[str, list[str]] = defaultdict(list)
        for concept, entry in data["concepts"].items():
            for w in entry["words"]:
                self.words[w].append(concept)
        self.inert = set(data["inert"])
        self.phrases = {tuple(k.split("_")): v for k, v in data["phrases"].items()}
        self.longest = max(len(k) for k in self.phrases)
        self.keywords = {e["bit"]: (name, e["concepts"]) for name, e in data["keywords"].items()}
        self.structural = set(data["card_fields"]["structural"])
        self.fields = data["card_fields"]["fields"]
        self.mechanics = data["mechanics"]
        self.flavor = set(data["flavor"])
        for concepts in [*self.phrases.values(), *(c for _, c in self.keywords.values()), *self.fields.values(),
                         *self.mechanics.values()]:
            unknown = set(concepts) - set(self.concepts)
            if unknown:
                raise ValueError(f"mechanics.json names concepts it does not define: {sorted(unknown)}")

    def name(self, value: str, missing: set, key: str) -> list[str]:
        """The concepts of one DSL name: phrases first, longest first, then single words."""
        words, out, i = value.split("_"), [], 0
        while i < len(words):
            for n in range(min(self.longest, len(words) - i), 1, -1):
                hit = self.phrases.get(tuple(words[i:i + n]))
                if hit is not None:
                    out += hit
                    i += n
                    break
            else:
                w = words[i]
                if w in self.words:
                    out += self.words[w]
                elif (w,) in self.phrases:
                    out += self.phrases[(w,)]
                elif w not in self.inert:
                    missing.add(f"word {w!r} (in {key}:{value})")
                i += 1
        return out

    def bits(self, value: int, missing: set, where: str) -> list[str]:
        out, b = [], 0
        while value >> b:
            if (value >> b) & 1:
                if b in self.keywords:
                    out += self.keywords[b][1]
                else:
                    missing.add(f"keyword bit {b} (in {where})")
            b += 1
        return out


def printed(oracle: str) -> list[str]:
    """The keywords and ability words printed on a card, normalised: parameters, costs and reminder text dropped."""
    out = []
    for face in oracle.split("//"):
        for line in face.split("\n"):
            line = re.sub(r"\([^)]*\)", "", line).split("|")[-1].strip()  # station: "8+ | Flying"
            if not line:
                continue
            low = line.lower()
            if low.startswith(("choose ", "when ", "whenever ", "at ", "if ")) or " choose " in low:
                if low.startswith("choose ") and line.rstrip().endswith(DASH):
                    out.append("modal")
                continue
            m = re.match(r"^([A-Z][A-Za-z' .-]{1,40}?) " + DASH, line)
            if m and not NUMERALS.fullmatch(m.group(1)):
                out.append(m.group(1).lower())
                continue
            if re.match(r"^(\{[^}]*\})+\s*:\s*level\b", low):
                out.append("level up")
                continue
            if low.startswith("enchant "):
                out.append("enchant")
                continue
            if line.endswith((".", ":", '"', DASH)):
                continue
            items = []
            for part in re.split(r"[,;]", line):
                p = re.sub(r"\{[^}]*\}", "", part)
                p = re.sub(r"\b\d+\b|\bX\b", "", p)
                p = p.split(DASH)[0].strip().lower()
                if not p or not re.search(r"[a-z]", p) or len(p.split()) > 4:
                    items = None
                    break
                items.append(p)
            for p in items or []:
                if p.startswith(("affinity for ", "equip ", "champion ", "gift ")):
                    p = p.split()[0]
                elif p.endswith("cycling") and p != "cycling":
                    p = "landcycling"
                out.append(p)
    return out


def card_concepts(card: dict, reg: Registry, missing: set, oracle: str | None = None) -> dict[str, dict[str, int]]:
    """concept counts per role for one card or token definition."""
    got: dict[str, dict[str, int]] = {r: defaultdict(int) for r in ROLES}

    def add(role: str, concepts: list[str]) -> None:
        for c in concepts:
            got[role][c] += 1

    def walk(node, where: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, str) and k in ROLE_OF:
                    add(ROLE_OF[k], reg.name(v, missing, k))
                elif k in ("keywords", "keyword") and isinstance(v, int) and "op" in node:
                    add("eff", reg.bits(v, missing, f"op {node['op']}"))
                if isinstance(v, (dict, list)):
                    walk(v, where)
        elif isinstance(node, list):
            for v in node:
                walk(v, where)

    walk(card.get("abilities", []), card.get("name", "?"))
    add("mech", reg.bits(int(card.get("keywords", 0)), missing, "card keywords"))
    for k, v in card.items():
        if k in reg.structural or v in (None, False, 0, [], {}, ""):
            continue
        if k in reg.fields:
            add("mech", reg.fields[k])
            walk(v, k)
        else:
            missing.add(f"card field {k!r}")
    for name in printed(oracle or ""):
        if name in reg.mechanics:
            add("mech", reg.mechanics[name])
        elif name not in reg.flavor and name not in {n for n, _ in reg.keywords.values()}:
            missing.add(f"printed mechanic {name!r}")
        else:
            for n, concepts in reg.keywords.values():
                if n == name:
                    add("mech", concepts)
    return got


def columns(reg: Registry | None = None) -> list[str]:
    reg = reg or Registry()
    return [f"{r}:{c}" for r in ROLES for c in reg.concepts]


def rows_of(pack: dict) -> list[tuple[dict, str | None]]:
    """card_features.py's row order (after the none row), each with its oracle text."""
    oracle = {o["name"]: o.get("oracle") for o in pack.get("oracle", [])}
    cards = sorted(pack["cards"], key=lambda c: c["grp_id"])
    return [(c, oracle.get(c["name"])) for c in cards] + [(t["def"], None) for t in pack["tokens"]]


def build(pack: dict, reg: Registry | None = None) -> tuple[np.ndarray, list[str], set]:
    reg = reg or Registry()
    if not any(o.get("oracle") for o in pack.get("oracle", [])):
        # DeckLogic publishes its packs without the printed text since sim-engine-v495. Built from one of those, every
        # keyword and ability-word column would be 0, and a net trained with them would play worse without a word.
        raise SystemExit(f"{pack.get('set_code')}: the pack has no printed text, which these columns need: use a pack that has it")
    names = columns(reg)
    index = {n: i for i, n in enumerate(names)}
    missing: set = set()
    rows = [np.zeros(len(names), dtype=np.float32)]
    for card, text in rows_of(pack):
        v = np.zeros(len(names), dtype=np.float32)
        for role, counts in card_concepts(card, reg, missing, text).items():
            for c, n in counts.items():
                v[index[f"{role}:{c}"]] = min(n, CAP) / CAP if role == "eff" else 1.0
        rows.append(v)
    return np.stack(rows), names, missing


def load(path: str) -> dict:
    with gzip.open(path) as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("check", help="list what the packs use that mechanics.json does not map")
    check.add_argument("--pack", action="append", required=True)
    show = sub.add_parser("show", help="one card's concepts by role")
    show.add_argument("--pack", required=True)
    show.add_argument("--card", required=True)
    table = sub.add_parser("table", help="write the v2 feature table")
    table.add_argument("--pack", required=True)
    table.add_argument("--out", required=True)
    args = parser.parse_args()
    reg = Registry()
    if args.cmd == "check":
        bad = 0
        for p in args.pack:
            _, _, missing = build(load(p), reg)
            print(f"{p}: {'ok' if not missing else f'{len(missing)} unmapped'}")
            for m in sorted(missing):
                print(f"  {m}")
            bad += len(missing)
        return 1 if bad else 0
    pack = load(args.pack)
    if args.cmd == "show":
        for card, text in rows_of(pack):
            if card["name"] == args.card:
                missing: set = set()
                got = card_concepts(card, reg, missing, text)
                for role in ROLES:
                    print(f"{role}: {dict(sorted(got[role].items()))}")
                print(f"printed: {printed(text or '')}")
                if missing:
                    print(f"unmapped: {sorted(missing)}")
                return 0
        raise SystemExit(f"no card named {args.card!r}")
    t, names, missing = build(pack, reg)
    if missing:
        raise SystemExit(f"{len(missing)} unmapped names; run check")
    np.savez(args.out, table=t, names=np.array(names))
    print(f"{t.shape[0]} rows, {t.shape[1]} columns, {int((t != 0).any(axis=0).sum())} used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
