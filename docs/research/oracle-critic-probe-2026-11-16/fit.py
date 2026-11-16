"""Oracle-critic probe: how much more of the outcome does a value estimate explain when it
also sees what the opponent sees?

    python fit.py --out REPORT.json S1.npz S2.npz ...

Each variant is a residual on MagicLP's own value: logit p = logit v + g(x), g a small
MLP (in -> 256 -> 1) whose output layer starts at zero, fit with BCE on frozen trunk
features. Games are split 70/10/20 into train / early-stopping / test, and every variant
scores the same test rows (decisions with an own previous decision and an opponent
decision before and after).

  own_value       MagicLP's value output, no fit
  h               g sees the deciding seat's trunk output (own view: the refit alone)
  h+mine          plus the trunk output at its own previous decision (control: more
                  inputs, no hidden information)
  h+hand_prev     plus the opponent's hand at the opponent's previous decision
  h+hand_next     plus the opponent's hand at its next decision (includes up to one draw)
  h+opp_prev      plus the opponent's trunk output at its previous decision (everything
                  the opponent knew then, including its hand)
  h+opp_next      plus the opponent's trunk output at its next decision (also sees the
                  result of this decision: an upper bound with one step of future)
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
from torch import nn

MAX_HAND = 24


def load(paths):
    parts = [dict(np.load(p)) for p in paths]
    out = {k: np.concatenate([d[k] for d in parts]) for k in ["v", "y", "game", "phase"]}
    out["h"] = torch.from_numpy(np.concatenate([d["h"] for d in parts]))  # float16
    for k in ["prev", "nxt", "mine"]:
        acc, base = [], 0
        for d in parts:
            acc.append(np.where(d[k] >= 0, d[k] + base, -1))
            base += len(d["y"])
        out[k] = np.concatenate(acc)
    vocab = int(parts[0]["vocab"])
    pads = []
    for d in parts:
        ptr, ids = d["hand_ptr"], d["hand_ids"]
        pad = np.full((len(d["y"]), MAX_HAND), vocab, np.int64)  # column `vocab` is a dummy
        for i in range(len(d["y"])):
            row = ids[ptr[i]:ptr[i + 1]][:MAX_HAND]
            pad[i, :len(row)] = row
        pads.append(pad)
    out["hand"] = torch.from_numpy(np.concatenate(pads))
    out["vocab"] = vocab
    out["draws"] = int(sum(int(d["draws"]) for d in parts))
    return out


def multihot(d, rows):
    m = torch.zeros(len(rows), d["vocab"] + 1)
    m.scatter_(1, d["hand"][rows], 1.0)
    return m[:, :-1]


def width(d, name):
    return {"h": 512, "h+mine": 1024, "h+opp_prev": 1024, "h+opp_next": 1024,
            "h+hand_prev": 512 + d["vocab"], "h+hand_next": 512 + d["vocab"]}[name]


def features(d, name, rows):
    """rows: LongTensor of decision indices; returns float32 [len, width]."""
    h = d["h"]
    own = h[rows].float()
    if name == "h":
        return own
    other = {"h+mine": lambda: h[d["mine_t"][rows]].float(),
             "h+hand_prev": lambda: multihot(d, d["prev_t"][rows]),
             "h+hand_next": lambda: multihot(d, d["nxt_t"][rows]),
             "h+opp_prev": lambda: h[d["prev_t"][rows]].float(),
             "h+opp_next": lambda: h[d["nxt_t"][rows]].float()}[name]()
    return torch.cat([own, other], 1)


class Residual(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.l1 = nn.Linear(n_in, 256)
        self.l2 = nn.Linear(256, 1)
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def forward(self, x, base):
        return base + self.l2(torch.relu(self.l1(x))).squeeze(1)


def predict(net, d, name, rows, base):
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 16384):
            j = rows[i:i + 16384]
            out.append(net(features(d, name, j), base[j]))
    return torch.cat(out)


def fit(d, name, tr, va, base, y, seed, epochs=30, patience=3, batch=2048):
    torch.manual_seed(seed)
    net = Residual(width(d, name))
    opt = torch.optim.Adam(net.parameters(), lr=5e-4, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad, log = float("inf"), None, 0, []
    g = torch.Generator().manual_seed(seed)
    yv = y[va]
    for epoch in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=g)]
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            opt.zero_grad()
            lossf(net(features(d, name, j), base[j]), y[j]).backward()
            opt.step()
        net.eval()
        val = float(lossf(predict(net, d, name, va, base), yv))
        log.append(val)
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, log


def scores(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)), (p - y) ** 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--variants", default="h,h+mine,h+hand_prev,h+hand_next,h+opp_prev,h+opp_next")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    started = time.time()
    d = load(a.files)
    for k in ["prev", "nxt", "mine"]:
        d[k + "_t"] = torch.from_numpy(np.maximum(d[k], 0))
    games = np.unique(d["game"])
    rng = np.random.default_rng(a.seed)
    rng.shuffle(games)
    n = len(games)
    pos = {g: i for i, g in enumerate(games)}
    part = np.array([0 if pos[g] < 0.7 * n else 1 if pos[g] < 0.8 * n else 2 for g in d["game"]])
    usable = (d["prev"] >= 0) & (d["nxt"] >= 0) & (d["mine"] >= 0)
    tr, va, te = (torch.from_numpy(np.flatnonzero(usable & (part == k))) for k in range(3))
    v = np.clip(d["v"].astype(np.float64), 1e-6, 1 - 1e-6)
    base = torch.from_numpy(np.log(v / (1 - v)).astype(np.float32))
    y = torch.from_numpy(d["y"].astype(np.float32))
    yt = d["y"][te.numpy()]
    var = float(yt.var())
    report = {"games": int(n), "decisions": int(len(d["y"])), "usable": int(usable.sum()), "train_rows": int(len(tr)),
              "test_rows": int(len(te)), "test_games": int(len(np.unique(d["game"][te.numpy()]))),
              "draws": d["draws"], "test_var": var, "variants": {}}
    test_game = d["game"][te.numpy()]
    phase_bin = np.minimum((d["phase"][te.numpy()] * 4).astype(int), 3)
    per = {}

    def record(name, p, extra=None):
        ll, br = scores(p, yt)
        per[name] = ll
        report["variants"][name] = {"logloss": float(ll.mean()), "brier": float(br.mean()), "r2": 1 - float(br.mean()) / var,
                                    "r2_by_quarter": [1 - float(br[phase_bin == q].mean()) / float(yt[phase_bin == q].var())
                                                      for q in range(4)], **(extra or {})}
        print(name, json.dumps(report["variants"][name]), f"{time.time() - started:.0f}s", flush=True)

    record("own_value", d["v"][te.numpy()])
    for name in a.variants.split(","):
        net, log = fit(d, name, tr, va, base, y, a.seed)
        record(name, torch.sigmoid(predict(net, d, name, te, base)).numpy(), {"val_log": log})

    uniq, inv = np.unique(test_game, return_inverse=True)
    for ref in ("own_value", "h", "h+mine"):
        for name, ll in per.items():
            if name == ref or ref not in per:
                continue
            diff = np.bincount(inv, weights=per[ref] - ll, minlength=len(uniq))  # positive: `name` is better
            report["variants"][name][f"logloss_gain_vs_{ref}"] = {
                "mean": float(diff.sum() / len(te)), "se": float(diff.std(ddof=1) * np.sqrt(len(uniq)) / len(te))}
    report["wall_s"] = time.time() - started
    json.dump(report, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
