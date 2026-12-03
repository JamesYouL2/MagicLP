"""Replay cheaper msearch rules offline on a wide searchplay log (E32).

The log comes from `mlp_actor searchplay --spec K:W:H:Z:G` with a wide K and W and
a loose gate, so every logged decision carries `v`, the acting seat's rollout value
for each of its candidates in each of W worlds (worlds are i.i.d. draws, candidates
paired within a world).

A rule sees only some of the worlds (the "search" worlds) and picks a candidate.
Its pick is scored on the other worlds (held out): the mean paired lead of the pick
over the net's argmax there. Folds rotate which worlds are held out, so every world
is held out once. The rule's cost is the rollouts it would have run.

    python3 search_rules.py LOG.search.jsonl [LOG2 ...]

Units: held-out gain is in rollout-value units per searched decision (the value at
the horizon, or the result), summed per game in the tables. It ranks rules; only
matches measure strength.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    name: str
    k: int = 4  # candidates (the net's top k)
    worlds: int = 32  # most worlds the rule may use
    z: float = 1.0  # final switch rule: lead > 0 and lead >= z * se
    gate: float = 0.95  # search only when the top probability is below this
    # Racing: look every `step` worlds (from `first` on); drop a challenger whose
    # lead + drop * se < 0; stop when none is left. 0 = no racing.
    step: int = 0
    first: int = 8
    drop: float = 1.0
    # Stop early and switch when the best challenger's lead >= early * se (0 = never).
    early: float = 0.0
    # Skip challengers whose net probability is below this.
    pmin: float = 0.0


def mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, math.inf
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def decide(rule: Rule, v: list[list[float]], probs: list[float]) -> tuple[int, int]:
    """(pick column, rollouts used) for one decision on its search worlds `v`."""
    k = min(rule.k, len(v[0]))
    w_max = min(rule.worlds, len(v))
    alive = [c for c in range(1, k) if probs[c] >= rule.pmin]
    if not alive:
        return 0, 0
    if rule.step:
        cost = 0
        w = 0
        looks = list(range(rule.first, w_max, rule.step)) + [w_max]
        for look in looks:
            cost += (look - w) * (1 + len(alive))
            w = look
            stats = {c: mean_se([row[c] - row[0] for row in v[:w]]) for c in alive}
            if rule.early and alive:
                best = max(alive, key=lambda c: stats[c][0])
                lead, se = stats[best]
                if lead > 0 and lead >= rule.early * se and w < w_max:
                    return best, cost
            if w < w_max:
                alive = [c for c in alive if stats[c][0] + rule.drop * stats[c][1] >= 0]
            if not alive:
                return 0, cost
        pick = final(alive, v[:w], rule.z)
        return pick, cost
    return final(alive, v[:w_max], rule.z), w_max * (1 + len(alive))


def final(alive: list[int], v: list[list[float]], z: float) -> int:
    best, best_lead, best_se = 0, 0.0, 0.0
    for c in alive:
        lead, se = mean_se([row[c] - row[0] for row in v])
        if lead > best_lead:
            best, best_lead, best_se = c, lead, se
    if best and best_lead > 0 and best_lead >= z * best_se:
        return best
    return 0


def load(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        with open(p) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line still being written
                out.append({"p0": d["probs"][0], "probs": d["probs"], "v": d["v"], "game": d["game"]})
    return out


def evaluate(rule: Rule, decs: list[dict], folds: int, held: int) -> dict:
    gain = cost = switched = searched = 0.0
    per_game: dict = {}
    for d in decs:
        if d["p0"] >= rule.gate:
            continue
        v = d["v"]
        n = len(v)
        searched += 1
        for f in range(folds):
            lo = (f * held) % n
            hold = set(range(lo, lo + held))
            search_w = [v[i] for i in range(n) if i not in hold]
            held_w = [v[i] for i in sorted(hold)]
            pick, c = decide(rule, search_w, d["probs"])
            cost += c / folds
            if pick:
                switched += 1 / folds
                g = sum(r[pick] - r[0] for r in held_w) / len(held_w) / folds
                gain += g
                per_game[d["game"]] = per_game.get(d["game"], 0.0) + g
    games = len({(d["game"]) for d in decs}) or 1
    return {
        "rule": rule.name,
        "searched/game": searched / games,
        "switch%": 100 * switched / max(searched, 1),
        "rollouts/game": cost / games,
        "gain/game": gain / games,
        "per_game": per_game,
    }


RULES = [
    Rule("t5 4:32:z1:g.95"),
    Rule("s2-like 4:16:z2:g.9", worlds=16, z=2, gate=0.9),
    Rule("W8", worlds=8),
    Rule("W16", worlds=16),
    Rule("W24", worlds=24),
    Rule("K2", k=2),
    Rule("K3", k=3),
    Rule("K6", k=6),
    Rule("g.90", gate=0.90),
    Rule("g.80", gate=0.80),
    Rule("g.99", gate=0.99),
    Rule("z0.5", z=0.5),
    Rule("z1.5", z=1.5),
    Rule("race s8 d1", step=8),
    Rule("race s8 d0.5", step=8, drop=0.5),
    Rule("race s8 d1.5", step=8, drop=1.5),
    Rule("race s4 f8 d1", step=4),
    Rule("race s8 d1 e3", step=8, early=3),
    Rule("race s8 d1 e2.5", step=8, early=2.5),
    Rule("race K6 s8 d1", k=6, step=8),
    Rule("race g.99 s8 d1", gate=0.99, step=8),
    Rule("pmin.01", pmin=0.01),
    Rule("pmin.02", pmin=0.02),
    Rule("pmin.05", pmin=0.05),
    Rule("g.99 W8", gate=0.99, worlds=8),
    Rule("g.99 W12", gate=0.99, worlds=12),
    Rule("g.99 W16", gate=0.99, worlds=16),
    Rule("g.99 W8 pmin.02", gate=0.99, worlds=8, pmin=0.02),
    Rule("g.99 W12 pmin.02", gate=0.99, worlds=12, pmin=0.02),
    Rule("g.99 W16 pmin.02", gate=0.99, worlds=16, pmin=0.02),
    Rule("g.99 W8 z.5", gate=0.99, worlds=8, z=0.5),
    Rule("g.99 W8 z1.5", gate=0.99, worlds=8, z=1.5),
    Rule("g.99 K6 W8 pmin.02", gate=0.99, k=6, worlds=8, pmin=0.02),
    Rule("g.99 W32 race pmin.02", gate=0.99, step=8, pmin=0.02),
    Rule("g.95 W8", worlds=8),
    Rule("g.95 W8 pmin.02", worlds=8, pmin=0.02),
    Rule("g.99 K6 W4", gate=0.99, k=6, worlds=4),
    Rule("g.99 K6 W6", gate=0.99, k=6, worlds=6),
    Rule("g.99 K5 W8", gate=0.99, k=5, worlds=8),
    Rule("g.99 K6 W8", gate=0.99, k=6, worlds=8),
    Rule("g.99 K6 W8 z.5", gate=0.99, k=6, worlds=8, z=0.5),
    Rule("g.99 K6 W12", gate=0.99, k=6, worlds=12),
    Rule("g.99 K6 W16", gate=0.99, k=6, worlds=16),
    Rule("g.99 K6 W16 race", gate=0.99, k=6, worlds=16, step=8),
    Rule("g.99 K6 W32 race", gate=0.99, k=6, worlds=32, step=8),
]


def boot_ratio(a: dict, b: dict, games: list, n: int = 1000) -> tuple[float, float]:
    """5th and 95th percentile of gain(a)/gain(b), resampling games."""
    import random

    rng = random.Random(0)
    out = []
    for _ in range(n):
        pick = [rng.choice(games) for _ in games]
        ga = sum(a["per_game"].get(g, 0.0) for g in pick)
        gb = sum(b["per_game"].get(g, 0.0) for g in pick)
        out.append(ga / gb if gb else math.nan)
    out.sort()
    return out[n // 20], out[n - n // 20 - 1]


def main() -> None:
    decs = load(sys.argv[1:])
    n = len(decs[0]["v"])
    held = 16
    folds = n // held
    print(f"{len(decs)} logged decisions, {n} worlds, {folds} folds of {held} held out")
    rows = [evaluate(r, decs, folds, held) for r in RULES]
    base = rows[0]
    games = sorted({d["game"] for d in decs})
    hdr = ["rule", "searched/game", "switch%", "rollouts/game", "cost×t5", "gain/game", "gain×t5 [90%]"]
    print(" | ".join(hdr))
    for r in rows:
        lo, hi = boot_ratio(r, base, games)
        print(
            f"{r['rule']:<24} {r['searched/game']:6.1f} {r['switch%']:6.1f} "
            f"{r['rollouts/game']:8.0f} {r['rollouts/game'] / base['rollouts/game']:6.2f} "
            f"{r['gain/game']:7.3f} {r['gain/game'] / base['gain/game']:6.2f} [{lo:.2f}, {hi:.2f}]"
        )


if __name__ == "__main__":
    main()
