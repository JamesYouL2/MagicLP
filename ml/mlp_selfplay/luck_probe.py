"""Luck-correction probe: how much of PPO's advantage variance is the luck of the draw?

Reads `mlp_actor luck` games (`<out>.jsonl`). For each game and seat, the seat's values at its decisions with
more than one action form the chain PPO trains on: delta_k = V_{k+1} - V_k, and reward - V_last at the end;
the GAE advantage is A_k = sum_j lambda^j delta_{k+j} (gamma 1). Each luck event (a draw between decision g and
the next) gives every seat a luck term L = V(true draw) - weighted mean over the possible draws, zero in
expectation; it belongs to the seat's last decision at or before g. The corrected chain subtracts it:
delta'_k = delta_k - L. The probe reports, per lambda, the share of Var(A) the correction removes (overall, by
quarter of the game, and with only the drawing seat's own luck), with bootstrap standard errors over games.
Because the true advantage's variance is small next to GAE's noise (noise probe 2026-11-16: signal-to-noise
0.01-0.05 per decision), the share of variance removed is close to the share of noise removed.

    python luck_probe.py RUN.jsonl [RUN2.jsonl ...] [--out report.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

LAMBDAS = (0.0, 0.9, 0.95, 0.98, 1.0)


def gae(delta: np.ndarray, lam: float) -> np.ndarray:
    out, acc = np.zeros_like(delta), 0.0
    for k in range(len(delta) - 1, -1, -1):
        acc = delta[k] + lam * acc
        out[k] = acc
    return out


def chains(game: dict, own_only: bool = False):
    """Per seat: (delta, luck per delta, position in game 0..1, real-vs-recorded agreement flags)."""
    total = max(game["decisions"], 1)
    for seat in (0, 1):
        vals = game["values"][seat]
        if not vals:
            continue
        idx = np.array([g for g, _ in vals])
        v = np.array([x for _, x in vals], dtype=np.float64)
        delta = np.append(v[1:], game["reward"][seat]) - v
        luck = np.zeros_like(delta)
        agree = []
        for e in game["luck"]:
            if e["kind"] not in ("exact", "sampled"):
                continue
            if own_only and not e["drew"][seat]:
                continue
            k = np.searchsorted(idx, e["g"], side="right") - 1
            if k < 0:
                continue
            luck[k] += e["real"][seat] - e["mean"][seat]
            if e["drew"][seat] and k + 1 < len(v):
                agree.append(abs(e["real"][seat] - v[k + 1]) < 1e-4)
        yield delta, luck, idx / total, agree


def collect(games: list[dict], own_only: bool = False) -> list[dict]:
    """Per game: for each lambda the advantages before and after, and positions."""
    rows = []
    for game in games:
        per = {lam: ([], []) for lam in LAMBDAS}
        pos, agree = [], []
        for delta, luck, where, ok in chains(game, own_only):
            for lam in LAMBDAS:
                per[lam][0].append(gae(delta, lam))
                per[lam][1].append(gae(delta - luck, lam))
            pos.append(where)
            agree += ok
        if pos:
            rows.append({"pos": np.concatenate(pos), "agree": agree,
                         **{lam: (np.concatenate(a), np.concatenate(b)) for lam, (a, b) in per.items()}})
    return rows


def removed(rows: list[dict], lam: float, mask=None) -> float:
    a = np.concatenate([r[lam][0] if mask is None else r[lam][0][mask(r)] for r in rows])
    b = np.concatenate([r[lam][1] if mask is None else r[lam][1][mask(r)] for r in rows])
    return float(1 - np.var(b) / np.var(a)) if len(a) > 1 and np.var(a) > 0 else float("nan")


def boot(rows: list[dict], fn, n: int = 200, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    vals = [fn([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(n)]
    return float(np.nanstd(vals))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    games = [json.loads(line) for path in args.runs for line in open(path)]
    games = [g for g in games if g.get("kind") == "game"]
    rows, own = collect(games), collect(games, own_only=True)
    kinds: dict = {}
    lucks, worlds = [], []
    for g in games:
        for e in g["luck"]:
            kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
            if e["kind"] in ("exact", "sampled"):
                lucks += [e["real"][s] - e["mean"][s] for s in (0, 1)]
                worlds.append(e["worlds"])
    agree = [x for r in rows for x in r["agree"]]
    quarters = [(q / 4, (q + 1) / 4) for q in range(4)]
    report = {
        "games": len(games), "decisions": int(sum(len(r["pos"]) for r in rows)), "events": kinds,
        "luck_mean": float(np.mean(lucks)), "luck_sd": float(np.std(lucks)), "worlds_mean": float(np.mean(worlds)),
        "drawer_value_agrees_with_next_decision": float(np.mean(agree)) if agree else None,
        "by_lambda": {},
    }
    for lam in LAMBDAS:
        entry = {
            "var_before": float(np.var(np.concatenate([r[lam][0] for r in rows]))),
            "var_after": float(np.var(np.concatenate([r[lam][1] for r in rows]))),
            "removed": removed(rows, lam), "removed_se": boot(rows, lambda rs, lam=lam: removed(rs, lam)),
            "removed_own_luck_only": removed(own, lam),
            "removed_by_quarter": [removed(rows, lam, lambda r, lo=lo, hi=hi: (r["pos"] >= lo) & (r["pos"] < hi))
                                   for lo, hi in quarters],
        }
        report["by_lambda"][str(lam)] = entry
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
