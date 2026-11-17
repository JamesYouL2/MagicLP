"""Analyze `mlp_actor noise` output: same-deal replays and paired rollouts.

    python analyze.py OUT.jsonl OUT.json [--workers W] > report.json
"""
import json
import sys
from collections import defaultdict

import numpy as np

LAMS = [1.0, 0.98, 0.95, 0.9]


def gae(values, y, lam):
    """Advantages along one seat's recorded decisions (gamma 1, terminal reward y)."""
    adv = np.zeros(len(values))
    run, nxt = 0.0, y
    for t in range(len(values) - 1, -1, -1):
        run = (nxt - values[t]) + lam * run
        adv[t] = run
        nxt = values[t]
    return adv


def icc(groups):
    """One-way ANOVA intraclass correlation for equal-size groups (rows)."""
    g = np.asarray(groups, float)
    n, r = g.shape
    grand = g.mean()
    msb = r * ((g.mean(1) - grand) ** 2).sum() / (n - 1)
    msw = ((g - g.mean(1, keepdims=True)) ** 2).sum() / (n * (r - 1))
    return float((msb - msw) / (msb + (r - 1) * msw))


def boot_se(fn, n, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.std([fn(rng.integers(0, n, n)) for _ in range(reps)]))


def main():
    path, summary_path = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 5
    summary = json.load(open(summary_path))
    replays, probes = defaultdict(dict), []
    for line in open(path):
        d = json.loads(line)
        if d["kind"] == "replay":
            replays[d["game"]][d["replay"]] = d
        else:
            probes.append(d)
    R = max(len(v) for v in replays.values())
    games = sorted(g for g, v in replays.items() if len(v) == R)
    out = {"games": len(games), "replays_per_game": R, "probes": len(probes)}

    # ---- A. same-deal replays -------------------------------------------------
    y0 = np.array([[replays[g][r]["reward"][0] for r in range(R)] for g in games])
    first = np.array([[[replays[g][r]["values"][s][0] if replays[g][r]["values"][s] else 0.5 for s in (0, 1)]
                       for r in range(R)] for g in games])  # [game, replay, seat]
    # seat 0's first-decision estimate, from both seats' views (zero-sum)
    v0 = 0.5 * (first[:, :, 0] + 1 - first[:, :, 1])
    out["deal"] = {
        "seat0_win": float(y0.mean()),
        "icc_outcome": icc(y0),
        "icc_outcome_se": boot_se(lambda i: icc(y0[i]), len(games)),
        "icc_after_first_value": icc(y0 - v0),
        "icc_after_first_value_se": boot_se(lambda i: icc((y0 - v0)[i]), len(games)),
        "r2_first_value": float(1 - ((y0 - v0) ** 2).mean() / y0.var()),
        "all_replays_same_winner": float(np.mean(np.all(y0 == y0[:, :1], axis=1))),
    }
    # per decision: does a leave-one-out sibling baseline remove noise beyond the value?
    rows = defaultdict(list)  # lam -> list of (adv, sibling residual)
    for gi, g in enumerate(games):
        for r in range(R):
            rep = replays[g][r]
            for s in (0, 1):
                vals = np.array(rep["values"][s], float)
                if len(vals) == 0:
                    continue
                y = rep["reward"][s]
                sib = [o for o in range(R) if o != r]
                ys = np.array([replays[g][o]["reward"][s] for o in sib])
                vs = np.array([v0[gi, o] if s == 0 else 1 - v0[gi, o] for o in sib])
                sres = float((ys - vs).mean())  # siblings' luck beyond their first value
                for lam in LAMS:
                    a = gae(vals, y, lam)
                    q = np.minimum((np.arange(len(a)) + 0.5) / len(a) * 4, 3).astype(int)
                    rows[lam].append(np.stack([a, np.full(len(a), sres), q], 1))
    dup = {}
    for lam in LAMS:
        m = np.concatenate(rows[lam])
        a, sres = m[:, 0], m[:, 1]
        beta = float(np.cov(a, sres)[0, 1] / sres.var())
        by_q = []
        for qq in range(4):
            mq = m[:, 2] == qq
            bq = float(np.cov(a[mq], sres[mq])[0, 1] / sres[mq].var())
            by_q.append(float(1 - (a[mq] - bq * sres[mq]).var() / a[mq].var()))
        dup[str(lam)] = {"adv_var": float(a.var()), "beta": beta, "reduction_by_quarter": by_q,
                         "var_after_sibling_baseline": float((a - beta * sres).var()),
                         "reduction": float(1 - (a - beta * sres).var() / a.var())}
    out["deal"]["sibling_baseline"] = dup

    # ---- B. paired rollouts ---------------------------------------------------
    if not probes:
        print(json.dumps(out, indent=2))
        return
    adv_gae = {lam: {} for lam in LAMS}
    for g in games:
        rep = replays[g][0]
        for s in (0, 1):
            vals = np.array(rep["values"][s], float)
            for lam in LAMS:
                if len(vals):
                    adv_gae[lam][(g, s)] = gae(vals, rep["reward"][s], lam)
    P = []
    for p in probes:
        if (p["game"], p["seat"]) not in adv_gae[1.0]:
            continue
        y = np.array(p["y"], float)  # [K, C]
        v = np.array(p["v"], float)  # [K, C, D]
        pi = np.array(p["probs"], float)
        cover = pi.sum()
        pt = pi / cover
        ch = p["cand"].index(p["chosen"])
        K = y.shape[0]
        d = y[:, ch] - y @ pt  # paired advantage per world
        ent = float(-(pi * np.log(np.maximum(pi, 1e-12))).sum())
        row = {"A_roll": d.mean(), "noise_roll": d.var(ddof=1) / K,
               "noise_unpaired": (y[:, ch].var(ddof=1) + (y @ pt).var(ddof=1)) / K,
               "all_same": float(np.all(y == y[0, 0])), "ent": ent, "pmax": pi.max(), "cover": cover,
               "C": y.shape[1], "K": K, "ms": p["ms"], "ord": p["ord"],
               "spread_roll": float(pt @ (y.mean(0) - y.mean(0) @ pt) ** 2),
               "spread_noise": float(pt @ ((y - (y @ pt)[:, None]).var(0, ddof=1) / K))}
        for lam in LAMS:
            row[f"A_gae_{lam}"] = adv_gae[lam][(p["game"], p["seat"])][p["ord"]]
        for di, depth in enumerate(summary["depths"]):
            dd = v[:, ch, di] - v[:, :, di] @ pt
            row[f"A_d{depth}"] = dd.mean()
            row[f"noise_d{depth}"] = dd.var(ddof=1) / K
        P.append(row)
    cols = {k: np.array([r[k] for r in P]) for k in P[0]}
    n = len(P)
    sig = float(cols["A_roll"].var() - cols["noise_roll"].mean())  # true advantage variance (chosen action)
    roll = {"probes_used": n, "mean_candidates": float(cols["C"].mean()), "mean_cover": float(cols["cover"].mean()),
            "share_all_outcomes_equal": float(cols["all_same"].mean()),
            "share_pmax_over_0.99": float((cols["pmax"] > 0.99).mean()),
            "signal_var_chosen": sig,
            "noise_var_paired": float(cols["noise_roll"].mean()),
            "noise_var_unpaired": float(cols["noise_unpaired"].mean()),
            "pairing_gain": float(cols["noise_unpaired"].mean() / cols["noise_roll"].mean()),
            "spread_all_actions": float(cols["spread_roll"].mean() - cols["spread_noise"].mean()),
            "ms_per_probe": float(cols["ms"].mean()),
            "rollouts_per_probe": float((cols["C"] * cols["K"]).mean())}
    gae_out = {}
    for lam in LAMS:
        a = cols[f"A_gae_{lam}"]
        cov = float(np.cov(a, cols["A_roll"])[0, 1])
        gae_out[str(lam)] = {"var": float(a.var()), "noise_var": float(a.var() - sig),
                             "snr": sig / float(a.var() - sig),
                             "corr_with_roll": float(np.corrcoef(a, cols["A_roll"])[0, 1]),
                             "slope_on_roll": cov / float(cols["A_roll"].var() - cols["noise_roll"].mean())}
    roll["snr_paired"] = sig / roll["noise_var_paired"]
    roll["gae"] = gae_out
    trunc = {}
    for depth in summary["depths"]:
        a = cols[f"A_d{depth}"]
        cov = float(np.cov(a, cols["A_roll"])[0, 1])
        trunc[str(depth)] = {"noise_var": float(cols[f"noise_d{depth}"].mean()),
                             "signal_var": float(a.var() - cols[f"noise_d{depth}"].mean()),
                             "corr_with_full": float(np.corrcoef(a, cols["A_roll"])[0, 1]),
                             "slope_full_on_trunc": cov / float(a.var() - cols[f"noise_d{depth}"].mean())}
    roll["truncated"] = trunc
    # by entropy of the policy at the decision
    bins = [(0, 0.05), (0.05, 0.3), (0.3, 10)]
    roll["by_entropy"] = {}
    for lo, hi in bins:
        m = (cols["ent"] >= lo) & (cols["ent"] < hi)
        if m.sum() < 10:
            continue
        s_ = float(cols["A_roll"][m].var() - cols["noise_roll"][m].mean())
        roll["by_entropy"][f"{lo}-{hi}"] = {
            "share": float(m.mean()), "signal_var": s_, "noise_paired": float(cols["noise_roll"][m].mean()),
            "gae_0.98_noise": float(cols["A_gae_0.98"][m].var() - s_),
            "corr_gae_0.98_roll": float(np.corrcoef(cols["A_gae_0.98"][m], cols["A_roll"][m])[0, 1])}
    # cost: game time from the replays (wall * workers minus probe time), per recorded decision
    decisions = sum(len(replays[g][r]["values"][s]) for g in games for r in range(R) for s in (0, 1))
    core_s = summary["wall_s"] * workers - cols["ms"].sum() / 1000
    roll["ms_per_recorded_decision_selfplay"] = 1000 * core_s / decisions
    roll["probe_cost_in_selfplay_decisions"] = roll["ms_per_probe"] / roll["ms_per_recorded_decision_selfplay"]
    for lam in LAMS:
        roll[f"probe_worth_in_gae_{lam}_decisions"] = roll["snr_paired"] / gae_out[str(lam)]["snr"]
    out["rollouts"] = roll
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
