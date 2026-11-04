"""Static card features read from a sim pack's own card definitions.

One row per actor vocabulary entry (0 none, the pack's cards by grp id, then
its tokens by declared index, as `encode.rs`'s `Vocab`), so a net can share
what it learns across cards that do the same thing instead of learning each
card from its own games. Columns: colours, cost by colour, printed type and
P/T, keyword bits, and each ability's operations grouped into families
(removal, draw, tokens, pump, ...) crossed with when the ability happens
(on resolution, on entering, activated, static, other triggers), with summed
literal magnitudes per family. Operation names that match no family fall in
`other` (listed by `--show`).

    python card_features.py --pack etl/sim/sim_FRA.json.gz --out cards.npz [--show]
"""

from __future__ import annotations

import argparse
import gzip
import json

import numpy as np

COLORS = ["white", "blue", "black", "red", "green"]
TYPES = ["creature", "instant", "sorcery", "enchantment", "artifact", "planeswalker", "land", "battle"]
# First matching family wins; order matters (destroy_each before destroy, ...).
FAMILIES = [
    ("sweeper", ("destroy_each", "exile_each", "damage_each", "minus_each")),
    ("removal", ("destroy", "exile", "fight", "bite", "shuffle_target", "sacrifices", "set_target_base")),
    ("damage", ("damage",)),
    ("bounce", ("bounce", "return_targets_to_hand", "put_on_library")),
    ("counter", ("counter_spell",)),
    ("tap", ("stun", "tap", "freeze")),
    ("draw", ("draw", "tutor", "search", "reveal")),
    ("selection", ("surveil", "scry", "mill")),
    ("recursion", ("return_target_to_battlefield", "return_each", "return_source", "return_linked")),
    ("discard", ("discard",)),
    ("token", ("token",)),
    ("anthem", ("anthem", "pump_each", "grow_each")),
    ("pump", ("pump", "grow", "counter_on", "add_counter", "attached_buff", "set_base")),
    ("keyword", ("keyword", "ignore_defender")),
    ("life", ("gain_life", "lose_life")),
    ("mana", ("mana", "untap", "cost_reduction")),
    ("planeswalker", ("loyalty", "empower", "emblem")),
    ("sacrifice", ("sacrifice",)),
]
WHEN = ["resolves", "etb", "activated", "static", "trigger"]
FAMILY_NAMES = [name for name, _ in FAMILIES] + ["other"]


def family(op: str) -> str:
    for name, needles in FAMILIES:
        if any(n in op for n in needles):
            return name
    return "other"


def when(ability: dict) -> str:
    if ability.get("cost"):
        return "activated"
    trigger = ability.get("trigger")
    if trigger is None:
        return "resolves" if ability.get("label") in ("resolves", "choose one", "choose two") else "static"
    if trigger == "etb" or (isinstance(trigger, str) and trigger.endswith("etb") and "other" not in trigger):
        return "etb"
    return "trigger"


def ops_of(node, out: list) -> None:
    if isinstance(node, dict):
        if "op" in node:
            out.append(node)
        for value in node.values():
            ops_of(value, out)
    elif isinstance(node, list):
        for value in node:
            ops_of(value, out)


def literal(op: dict) -> float:
    amount = op.get("amount")
    if isinstance(amount, dict) and amount.get("amount") == "literal":
        return float(amount.get("value", 0))
    if isinstance(amount, (int, float)):
        return float(amount)
    total = 0.0
    for key in ("power", "toughness", "count"):
        if isinstance(op.get(key), (int, float)):
            total += abs(float(op[key]))
    return total


def columns() -> list[str]:
    names = [f"color:{c}" for c in COLORS] + [f"cost:{c}" for c in COLORS] + ["cost:generic", "cost:x", "cost:mv"]
    names += [f"type:{t}" for t in TYPES] + ["power", "toughness", "legendary", "token"]
    names += [f"kw:{b}" for b in range(32)]
    names += [f"{w}:{f}" for w in WHEN for f in FAMILY_NAMES]
    names += [f"mag:{f}" for f in FAMILY_NAMES] + ["targets", "abilities"]
    return names


def row(card: dict, is_token: bool, index: dict, unmatched: set) -> np.ndarray:
    v = np.zeros(len(index), dtype=np.float32)
    for c in card.get("colors", []):
        if c in COLORS:
            v[index[f"color:{c}"]] = 1
    cost = card.get("cost") or {}
    colored = cost.get("colored", [0] * 6)
    for i, c in enumerate(COLORS):
        v[index[f"cost:{c}"]] = colored[i] / 2
    v[index["cost:generic"]] = cost.get("generic", 0) / 4
    v[index["cost:x"]] = cost.get("x", 0)
    v[index["cost:mv"]] = (cost.get("generic", 0) + sum(colored) + sum(cost.get("hybrid", []))) / 4
    for t in card.get("types", []):
        if t in TYPES:
            v[index[f"type:{t}"]] = 1
    v[index["power"]] = (card.get("power") or 0) / 4
    v[index["toughness"]] = (card.get("toughness") or 0) / 4
    v[index["legendary"]] = float(card.get("legendary", False))
    v[index["token"]] = float(is_token)
    for b in range(32):
        v[index[f"kw:{b}"]] = (int(card.get("keywords", 0)) >> b) & 1
    for ability in card.get("abilities", []):
        v[index["abilities"]] += 0.25
        w = when(ability)
        ops: list = []
        ops_of(ability.get("ops", []), ops)
        for op in ops:
            fam = family(op["op"])
            if fam == "other":
                unmatched.add(op["op"])
            v[index[f"{w}:{fam}"]] = 1
            v[index[f"mag:{fam}"]] += literal(op) / 3
            if "target" in op or "targets" in op:
                v[index["targets"]] = 1
    return v


def build(pack: dict) -> tuple[np.ndarray, list[str], set]:
    names = columns()
    index = {n: i for i, n in enumerate(names)}
    cards = sorted(pack["cards"], key=lambda c: c["grp_id"])
    unmatched: set = set()
    rows = [np.zeros(len(names), dtype=np.float32)]
    rows += [row(c, False, index, unmatched) for c in cards]
    rows += [row(t["def"], True, index, unmatched) for t in pack["tokens"]]
    return np.stack(rows), names, unmatched


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    with gzip.open(args.pack) as handle:
        pack = json.load(handle)
    table, names, unmatched = build(pack)
    used = (table != 0).any(axis=0)
    table, names = table[:, used], [n for n, u in zip(names, used) if u]
    np.savez(args.out, table=table, names=np.array(names))
    print(f"{table.shape[0]} vocab rows, {table.shape[1]} columns, {len(unmatched)} operation names in 'other'")
    if args.show:
        print(sorted(unmatched))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
