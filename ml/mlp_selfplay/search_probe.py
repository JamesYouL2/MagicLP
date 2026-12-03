"""E32 probe: can search's corrections be predicted from what the net already computes?

E29's students fitted search's switches on training games but copied few on held-out
ones. That could mean the net's representation doesn't carry what makes a move better
(an input or representation limit), or that fine-tuning the whole net is the wrong tool
(a training limit). A probe separates the two: a small model reads frozen features of
each candidate and predicts its search lead over the net's argmax, and is scored on
games it never saw.

Data: `mlp_actor searchplay` shards and their search logs (as `distill.py`). Each
searched decision gives one row per challenger c (a candidate other than the argmax):
the target is c's paired lead over the argmax, mean over worlds.

Worlds are split in two halves A and B. The probe trains on the A-half lead (on
training games) and is scored against the B-half lead (on test games), so its target
noise and its scoring noise are independent. "search(A)" is the search itself read off
half A, scored on B: the ceiling a perfect copy of a W/2-world search would reach.

Feature sets (frozen magiclp-6):

* F0: probabilities only: log p(c), log p(top), rank, log #actions, the value, the
  entropy, and the action kinds of c and of the argmax (one-hot).
* F1: F0 plus the net's action-head hidden layer for c and for the argmax, and the
  trunk output: everything the policy head reads.
* F2 (logs with `v1`): F0 plus c's afterstate lead on half A, the net's value right
  after c minus right after the argmax: one step of lookahead, no rollout. F1+F2 both.
  "1ply(A)" plays the afterstate lead alone, as a search without rollouts.

Scores on test games, per searched decision (rollout-value units, as `search_rules.py`):

* corr: correlation of predicted lead with the B-half lead, over challengers.
* gain: play the challenger with the largest predicted lead if it is above a threshold
  (picked on training games), else the argmax; the B-half lead of the pick.

    python search_probe.py --net magiclp-6.bin --data PREFIX[,PREFIX] [--test 0.3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distill import load, load_bin, offsets_of  # noqa: E402
from net import tensors  # noqa: E402
from shard import subset  # noqa: E402


@torch.no_grad()
def net_features(net, batch, rows: np.ndarray, size: int = 2048):
    """For decisions `rows`: value [n], logits per action (list), trunk [n, T], and the
    action-head hidden layer per action (list of [nact, H])."""
    captured = {}
    hook = net.a_out.register_forward_hook(lambda m, inp, out: captured.__setitem__("z", inp[0]))
    values, trunks, logits, hidden = [], [], [], []
    try:
        for part_idx in np.array_split(rows, max(1, -(-len(rows) // size))):
            part = subset(batch, part_idx)
            value, logit, h = net(tensors(part), trunk=True)
            z = captured["z"]
            off = offsets_of(part.dec["nact"])
            for j, n in enumerate(part.dec["nact"].astype(np.int64)):
                logits.append(logit[off[j]: off[j] + n].numpy().astype(np.float64))
                hidden.append(z[off[j]: off[j] + n].numpy())
            values.append(value.numpy())
            trunks.append(h.numpy())
    finally:
        hook.remove()
    return np.concatenate(values), np.concatenate(trunks), logits, hidden


def build(batch, search, rows, feats, n_kinds: int):
    """Challenger rows: F0, F1 matrices, A/B leads, A-half afterstate leads (NaN when the
    log has no `v1`), decision index."""
    value, trunk, logits, hidden = feats
    f0, f1, lead_a, lead_b, dec_of, after_a = [], [], [], [], [], []
    act_off = offsets_of(batch.dec["nact"])
    for j, k in enumerate(rows):
        d = search[k]
        v = np.asarray(d["v"], dtype=np.float64)
        half = len(v) // 2
        a = (v[:half] - v[:half, :1]).mean(0)
        b = (v[half:] - v[half:, :1]).mean(0)
        if "v1" in d:
            v1 = np.asarray(d["v1"], dtype=np.float64)
            a1 = (v1[:half] - v1[:half, :1]).mean(0)
        else:
            a1 = np.full(len(d["cand"]), np.nan)
        lg = logits[j]
        lp = lg - lg.max()
        lp = lp - np.log(np.exp(lp).sum())
        p = np.exp(lp)
        ent = float(-(p * lp).sum())
        cand = d["cand"]
        top = cand[0]
        kind_top = int(batch.act["kind"][act_off[k] + top])
        for r, c in enumerate(cand[1:], start=1):
            kind_c = int(batch.act["kind"][act_off[k] + c])
            onehot = np.zeros(2 * n_kinds, dtype=np.float32)
            onehot[kind_c] = 1
            onehot[n_kinds + kind_top] = 1
            base = np.array([lp[c], lp[top], r, np.log(len(lg)), value[j], ent, lp[top] - lp[c]],
                            dtype=np.float32)
            x0 = np.concatenate([base, onehot])
            x1 = np.concatenate([x0, hidden[j][c], hidden[j][top], hidden[j][c] - hidden[j][top], trunk[j]])
            f0.append(x0)
            f1.append(x1)
            lead_a.append(a[r])
            lead_b.append(b[r])
            after_a.append(a1[r])
            dec_of.append(j)
    return (np.stack(f0), np.stack(f1), np.asarray(lead_a), np.asarray(lead_b), np.asarray(dec_of),
            np.asarray(after_a, dtype=np.float32))


def fit_mlp(x, y, xv, yv, seed: int, hidden: int = 128, wd: float = 1e-3, epochs: int = 60):
    """A small MLP regressor, early-stopped on a validation split; returns a predict fn."""
    torch.manual_seed(seed)
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd < 1e-3, 1.0, sd)  # constant in training: leave unscaled
    tx = torch.as_tensor((x - mu) / sd, dtype=torch.float32)
    ty = torch.as_tensor(y, dtype=torch.float32)
    tv = torch.as_tensor((xv - mu) / sd, dtype=torch.float32)
    yv_t = torch.as_tensor(yv, dtype=torch.float32)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(),
                                torch.nn.Dropout(0.2), torch.nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(tx)).split(256):
            opt.zero_grad()
            loss = ((model(tx[idx]).squeeze(1) - ty[idx]) ** 2).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(((model(tv).squeeze(1) - yv_t) ** 2).mean())
        if vl < best - 1e-7:
            best, best_state, bad = vl, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(z):
        with torch.no_grad():
            return model(torch.as_tensor((z - mu) / sd, dtype=torch.float32)).squeeze(1).numpy()
    return predict


def decision_gain(pred, lead_b, dec_of, thr: float) -> tuple[float, float, int]:
    """Mean over decisions of the B lead of the pick (0 when keeping the argmax), its SE, switches."""
    decs = np.unique(dec_of)
    gains = np.zeros(len(decs))
    pos = {d: i for i, d in enumerate(decs)}
    best = {}
    for i, d in enumerate(dec_of):
        if pred[i] > thr and (d not in best or pred[i] > pred[best[d]]):
            best[d] = i
    for d, i in best.items():
        gains[pos[d]] = lead_b[i]
    return float(gains.mean()), float(gains.std(ddof=1) / np.sqrt(len(gains))), len(best)


def corr(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True)
    ap.add_argument("--data", required=True, help="comma-separated searchplay prefixes")
    ap.add_argument("--test", type=float, default=0.3, help="share of games held out (last by id)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fracs", default="1", help="comma-separated shares of training games (a learning curve)")
    ap.add_argument("--out", default=None, help="write the summary JSON here")
    args = ap.parse_args()
    t0 = time.time()
    enc, batch, game_id, search = load(args.data.split(","))
    net = load_bin(args.net, enc)
    net.eval()
    rows = np.asarray([k for k, s in enumerate(search) if s is not None and len(s["cand"]) > 1])
    feats = net_features(net, batch, rows)
    f0, f1, la, lb, dec_of, aa = build(batch, search, rows, feats, enc["n_kinds"])
    has_v1 = not np.isnan(aa).any()
    games = game_id[rows][dec_of]
    ids = np.unique(games)
    cut = ids[int(len(ids) * (1 - args.test))]
    test = games >= cut
    rng = np.random.default_rng(0)
    train_games = ids[ids < cut]
    val_games = set(rng.choice(train_games, size=max(1, len(train_games) // 6), replace=False).tolist())
    val = np.array([g in val_games for g in games]) & ~test
    fit = ~test & ~val
    print(f"{len(rows)} searched decisions, {len(la)} challengers, {len(ids)} games "
          f"({(~test).sum()} train rows / {test.sum()} test rows); features F0 {f0.shape[1]}, F1 {f1.shape[1]}; "
          f"{time.time() - t0:.0f} s")

    out = {"decisions": int(len(rows)), "challengers": int(len(la)), "games": int(len(ids))}
    # The search itself on half A, scored on half B (test games).
    out["search(A)"] = {"corr": corr(la[test], lb[test])}
    g, se, n = decision_gain(la[test], lb[test], dec_of[test], 0.0)
    out["search(A)"].update(gain=g, se=se, switches=n)
    if has_v1:
        # One-ply search: the afterstate lead on half A, no rollouts, scored on B.
        out["1ply(A)"] = {"corr": corr(aa[test], lb[test])}
        g, se, n = decision_gain(aa[test], lb[test], dec_of[test], 0.0)
        out["1ply(A)"].update(gain=g, se=se, switches=n)
    # Probability rank alone: never switch.
    fit_games = np.unique(games[fit])
    runs = []
    for frac in [float(f) for f in args.fracs.split(",")]:
        keep = set(rng.permutation(fit_games)[: max(1, int(len(fit_games) * frac))].tolist())
        sub = fit & np.array([g in keep for g in games])
        sets = [("F0", f0), ("F1", f1)]
        if has_v1:
            sets += [("F2", np.concatenate([f0, aa[:, None]], 1)), ("F1+F2", np.concatenate([f1, aa[:, None]], 1))]
        for name, x in sets:
            runs.append((f"{name}@{frac:g}" if frac < 1 else name, x, sub))
    for name, x, sub in runs:
        preds = []
        for s in range(args.seeds):
            predict = fit_mlp(x[sub], la[sub], x[val], la[val], seed=s)
            preds.append((predict(x[test]), predict(x[val])))
        pt = np.mean([p[0] for p in preds], axis=0)
        pv = np.mean([p[1] for p in preds], axis=0)
        # Threshold on the validation games (A-half leads there, never test B).
        thrs = np.quantile(pv, [0.5, 0.7, 0.8, 0.9, 0.95, 0.98])
        best_thr = max(thrs, key=lambda t: decision_gain(pv, la[val], dec_of[val], t)[0])
        g, se, n = decision_gain(pt, lb[test], dec_of[test], best_thr)
        out[name] = {"corr": corr(pt, lb[test]), "corr_A": corr(pt, la[test]), "gain": g, "se": se,
                     "switches": n, "thr": float(best_thr)}
    n_test_dec = len(np.unique(dec_of[test]))
    print(f"test: {n_test_dec} searched decisions")
    for k in ["search(A)"] + (["1ply(A)"] if has_v1 else []) + [r[0] for r in runs]:
        r = out[k]
        print(f"{k:<10} corr {r['corr']:+.3f}  gain/decision {r['gain']:+.4f} ± {r['se']:.4f}  "
              f"switches {r['switches']} ({100 * r['switches'] / n_test_dec:.1f}%)")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
