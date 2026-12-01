"""E29 expert iteration: distil the searching net's choices back into the net.

`mlp_actor searchplay` plays games with `msearch` in both seats and records every
decision with more than one action: the net's own logits and value, the action played
(`chosen`: the search's pick where it ran), and a flag byte (bit 0 searched, bit 1
switched). `<out>.search.jsonl` holds each search: candidates, their probabilities and
per-world values (`v[world][candidate]`), the pick and the net's argmax (`top`).

The student starts from the net that played (`--init`, an actor `.bin`) and learns
three terms over minibatches of recorded decisions:

* `--ce` x cross-entropy toward the search's pick on searched decisions (switched ones
  weighted `--switch-weight` times more);
  With `--soft TAU`, the target is instead a distribution: on the search's candidates,
  softmax(mean value / TAU) scaled to the candidates' total probability under the net;
  elsewhere the net's own probabilities;
* `--kl` x KL(original || student) on every decision, from the stored logits: the
  anchor that keeps the student where the search had nothing to say;
* `--value-anchor` x squared error to the stored value (the value head shares the
  trunk; the search's rollouts used it).

Held-out games (the last `--holdout` share by game id) give the pre-registered check,
from DeepStruggle's lesson that search corrections on a mature net could be reproduced
but not learnt. On held-out searched decisions:

* `depart`: share where the student's argmax differs from the original net's;
* `agree_switch`: on decisions the search switched, share where the student picks
  the search's pick;
* `gain`: mean over searched decisions of mean_value(student's argmax) -
  mean_value(net's argmax) from the search's own worlds (0 where the student keeps the
  net's argmax; decisions where it picks an action outside the candidates are counted in
  `outside` and scored 0). The student never saw these games, so this is an honest
  estimate of what its departures are worth (in win probability per searched decision);
* `teacher_gain`: the search's own gain with its worlds split in two, picking on the
  first half and scoring on the second, the same quantity for the teacher;
* `fit_switch`: `agree_switch` on the training games' switched decisions: whether the
  student can fit the switches at all, against whether what it fits generalises;
* `depart_unsearched`: share of held-out decisions the search left alone where the
  student departs anyway (unscored: those departures are the risk).

The rule: a student goes to games only if `gain` > 0 with `depart` >= 0.05.

    python distill.py --init magiclp-6.bin --data DIR[,DIR] --work OUT [--epochs 4]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import average  # noqa: E402
from learn import segment_log_softmax  # noqa: E402
from net import MlpNet, save_weights, tensors  # noqa: E402
from shard import read, subset  # noqa: E402


def load_bin(path: str, enc: dict) -> MlpNet:
    """An actor weight file as an `MlpNet`, its sizes read from the weight shapes."""
    header, named = average.read_weights(path)
    state = {name: torch.as_tensor(array) for name, array in named}
    blocks = {int(name.split(".")[1]) for name in state if name.startswith("blocks.")}
    heads = 4
    if header[:5] == b"MLPW3" and blocks:
        heads = int(np.frombuffer(header, "<u4", 1, 13)[0])
    elif header[:5] == b"MLPW2":
        heads = int(np.frombuffer(header, "<u4", 1, 9)[0])
    depth = 2 + sum(1 for name in state if name.startswith("tr") and name.endswith(".weight")
                    and name[2:-7].isdigit() and int(name[2:-7]) >= 3)
    net = MlpNet(enc, emb=state["emb.weight"].shape[1], obj=state["obj1.weight"].shape[0],
                 trunk=state["tr1.weight"].shape[0], head=state["v1.weight"].shape[0],
                 depth=depth, attn=len(blocks), heads=heads)
    net.load_state_dict(state)
    return net


def offsets_of(nact: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(nact.astype(np.int64))[:-1]]).astype(np.int64)


def seg_argmax(values: np.ndarray, nact: np.ndarray) -> np.ndarray:
    """Per decision, the index (within the decision) of its first largest value."""
    off = offsets_of(nact)
    peak = np.maximum.reduceat(values, off)
    seg = np.repeat(np.arange(len(nact)), nact.astype(np.int64))
    local = np.arange(len(values)) - off[seg]
    masked = np.where(values >= peak[seg], local, np.iinfo(np.int64).max)
    return np.minimum.reduceat(masked, off)


def load(prefixes: list[str]):
    """The shards, their encoder and a per-decision index of the search log."""
    enc = json.loads(Path(prefixes[0] + ".json").read_text())["encoder"]
    batch = read([p + ".bin" for p in prefixes], enc)
    log = {}
    for p in prefixes:
        with open(p + ".search.jsonl") as handle:
            for line in handle:
                d = json.loads(line)
                log[(int(d["game"]), int(d["row"]))] = d
    first = np.concatenate([[0], np.cumsum(batch.games["ndec"].astype(np.int64))[:-1]])
    game_id = batch.games["game"].astype(np.int64)[batch.game]
    row = np.arange(len(batch.dec)) - first[batch.game]
    search = [log.get((int(g), int(r))) for g, r in zip(game_id, row)]
    flags = batch.dec["pad"]
    mismatched = sum(1 for s, f in zip(search, flags) if (s is not None) != bool(f & 1))
    if mismatched:
        raise ValueError(f"{mismatched} rows disagree between the flag byte and the search log")
    return enc, batch, game_id, search


def scores(student_pick: np.ndarray, top: np.ndarray, search: list, idx: np.ndarray) -> dict:
    """The held-out check on decisions `idx` (all searched)."""
    gain, outside, depart, sw, sw_agree, teacher = [], 0, 0, 0, 0, []
    for k in idx:
        d = search[k]
        s, t = int(student_pick[k]), int(top[k])
        cand = d["cand"]
        means = d["means"]
        depart += s != t
        if s == t:
            gain.append(0.0)
        elif s in cand:
            gain.append(means[cand.index(s)] - means[cand.index(t)])
        else:
            outside += 1
            gain.append(0.0)
        if d["pick"] != d["top"]:
            sw += 1
            sw_agree += s == d["pick"]
        v = np.asarray(d["v"], dtype=np.float64)
        half = len(v) // 2
        a, b = v[:half].mean(0), v[half:].mean(0)
        teacher.append(b[int(np.argmax(a))] - b[0])
    n = max(1, len(idx))
    g = np.asarray(gain)
    return {"searched": int(len(idx)), "depart": depart / n, "agree_switch": sw_agree / max(1, sw), "switched": sw,
            "gain": float(g.mean()) if len(g) else 0.0,
            "gain_se": float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else 0.0,
            "outside": outside, "teacher_gain": float(np.mean(teacher)) if teacher else 0.0,
            "teacher_gain_se": float(np.std(teacher, ddof=1) / np.sqrt(len(teacher))) if len(teacher) > 1 else 0.0}


@torch.no_grad()
def student_picks(net: MlpNet, batch, size: int = 4096) -> np.ndarray:
    out = np.zeros(len(batch.dec), dtype=np.int64)
    for idx in np.array_split(np.arange(len(batch.dec)), max(1, -(-len(batch.dec) // size))):
        part = subset(batch, idx)
        _, logits = net(tensors(part))
        out[idx] = seg_argmax(logits.numpy().astype(np.float64), part.dec["nact"])
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="actor weights the search played with")
    p.add_argument("--data", required=True, help="comma-separated searchplay output prefixes or directories")
    p.add_argument("--work", required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--minibatch", type=int, default=1024)
    p.add_argument("--ce", type=float, default=1.0)
    p.add_argument("--kl", type=float, default=1.0)
    p.add_argument("--value-anchor", type=float, default=1.0)
    p.add_argument("--switch-weight", type=float, default=1.0)
    p.add_argument("--keep-weight", type=float, default=1.0,
                   help="weight of searched decisions the search left alone (0: learn the switches only)")
    p.add_argument("--soft", type=float, default=0.0,
                   help="if > 0, learn toward softmax(candidate mean / SOFT) over the candidates (keeping their net "
                        "mass; other actions keep the net's probabilities) in place of the hard pick")
    p.add_argument("--train-frac", type=float, default=1.0,
                   help="train on this share of the training games (the first by id), for a learning curve")
    p.add_argument("--holdout", type=float, default=0.15, help="share of games, the last by id")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.work, exist_ok=True)

    prefixes = []
    for item in filter(None, args.data.split(",")):
        if os.path.isdir(item):
            prefixes += sorted(str(Path(item) / f[: -len(".search.jsonl")]) for f in os.listdir(item)
                               if f.endswith(".search.jsonl"))
        else:
            prefixes.append(item)
    enc, batch, game_id, search = load(prefixes)
    nact = batch.dec["nact"]
    top = seg_argmax(batch.act["logit"].astype(np.float64), nact)
    pick = batch.dec["chosen"].astype(np.int64)
    searched = np.array([s is not None for s in search])
    switched = (batch.dec["pad"] & 2).astype(bool)
    if (switched != (searched & (pick != top))).any():
        raise ValueError("switch flags disagree with pick != argmax of the stored logits")
    games = np.unique(game_id)
    cut = games[int(len(games) * (1 - args.holdout))]
    held = np.flatnonzero(game_id >= cut)
    train = np.flatnonzero(game_id < cut)
    if args.train_frac < 1:
        train_games = games[games < cut]
        train = np.flatnonzero(game_id < train_games[int(len(train_games) * args.train_frac)])
    held_searched = held[searched[held]]
    print(f"{len(games)} games, {len(batch.dec)} decisions, {searched.sum()} searched, {switched.sum()} switched; "
          f"train {len(train)}, held-out {len(held)} ({len(held_searched)} searched)", flush=True)

    net = load_bin(args.init, enc)
    base = scores(top, top, search, held_searched)
    print("teacher on held-out:", json.dumps({k: base[k] for k in ("searched", "switched", "teacher_gain",
                                                                   "teacher_gain_se")}), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    log = open(os.path.join(args.work, "distill.jsonl"), "a")
    held_batch = subset(batch, held)
    train_switched = train[switched[train]]
    flat_off = offsets_of(nact)
    soft_target = None
    if args.soft > 0:
        logit = batch.act["logit"].astype(np.float64)
        seg = np.repeat(np.arange(len(nact)), nact.astype(np.int64))
        prob = np.exp(logit - np.maximum.reduceat(logit, flat_off)[seg])
        prob /= np.add.reduceat(prob, flat_off)[seg]
        soft_target = prob.copy()
        for k in np.flatnonzero(searched):
            d = search[k]
            at = flat_off[k] + np.asarray(d["cand"], dtype=np.int64)
            m = np.asarray(d["means"], dtype=np.float64) / args.soft
            w = np.exp(m - m.max())
            soft_target[at] = prob[at].sum() * w / w.sum()
        soft_target = soft_target.astype(np.float32)
    train_switched_batch = subset(batch, train_switched)
    for epoch in range(args.epochs + 1):
        if epoch:
            started, steps = time.time(), 0
            perm = rng.permutation(train)
            for start in range(0, len(perm), args.minibatch):
                idx = np.sort(perm[start : start + args.minibatch])
                part = subset(batch, idx)
                t = tensors(part)
                value, logits = net(t)
                seg = t["act_dec"]
                n = len(idx)
                logp = segment_log_softmax(logits, seg, n)
                old = segment_log_softmax(torch.as_tensor(np.ascontiguousarray(part.act["logit"]), dtype=torch.float32), seg, n)
                kl = torch.zeros(n).index_add(0, seg, old.exp() * (old - logp))
                off = torch.as_tensor(offsets_of(part.dec["nact"]))
                if soft_target is None:
                    ce = -logp[off + torch.as_tensor(pick[idx])]
                else:
                    flat = np.concatenate([np.arange(flat_off[i], flat_off[i] + nact[i]) for i in idx])
                    ce = torch.zeros(n).index_add(0, seg, -torch.as_tensor(soft_target[flat]) * logp)
                w = torch.as_tensor(searched[idx] * np.where(switched[idx], args.switch_weight, args.keep_weight),
                                    dtype=torch.float32)
                va = (value - torch.as_tensor(np.ascontiguousarray(part.dec["value"]), dtype=torch.float32)) ** 2
                loss = args.ce * (w * ce).sum() / n + args.kl * kl.mean() + args.value_anchor * va.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                steps += 1
            save_weights(net, os.path.join(args.work, f"student-ep{epoch}.bin"))
        net.eval()
        held_pick = np.zeros(len(batch.dec), dtype=np.int64)
        held_pick[held] = student_picks(net, held_batch)
        fit_switch = float(np.mean(student_picks(net, train_switched_batch) == pick[train_switched])) \
            if len(train_switched) else 0.0
        net.train()
        unsearched = held[~searched[held]]
        row = {"epoch": epoch, **scores(held_pick, top, search, held_searched),
               "fit_switch": fit_switch, "depart_unsearched": float(np.mean(held_pick[unsearched] != top[unsearched])) if len(unsearched) else 0.0}
        if epoch:
            row.update({"steps": steps, "train_s": round(time.time() - started, 1)})
        row["passes"] = bool(row["gain"] > 0 and row["depart"] >= 0.05)
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
