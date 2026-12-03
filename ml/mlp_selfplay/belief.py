"""E34: train a belief over the opponent's hand, for msearch's honest worlds.

msearch draws the opponent's unseen cards uniformly from the format's card pool,
whatever the opponent has shown. This trains a scorer of sampled hands on the frozen
net's trunk (what the net computes from the acting seat's observation):

    q = L2 relu(L1 trunk + b1) + b2,      score(hand) = sum over cards c of C[c].q + bias[c]

Data: `mlp_actor selfplay --hands N --out P` writes P.bin (the decisions) and
P.hands.jsonl, one line per sampled decision: the opponent's true hand and N hands the
search's own sampler drew there, as belief ids (`Vocab::belief_id`: the net's card ids,
plus one id per basic land, which the net sees as id 0).

Loss: pick the true hand out of the N+1 (InfoNCE). At its optimum score(hand) is
log p(hand | observation) - log q(hand | observation) plus a constant per decision, so
keeping the sampler's draws in proportion to exp(score) draws from the belief.

Reports, on held-out games and on a second data set (`--test`, e.g. heldout-64 decks):
- accuracy: the true hand scored highest of the N+1 (chance 1/(N+1)), and the loss
  against log(N+1);
- overlap: the share of the true hand's cards that a world holds (multiset), for a
  world drawn as msearch draws it (one of the N) and for the one the belief would keep
  (Gumbel-max over the N's scores, averaged over draws);
- basics error: how far the world's count of basic lands in hand is from the truth,
  for the same two worlds.

Writes the scorer for `msearch-belief:R:K:W:H:Z:G:<belief>:<weights>` (MLPB1).

    python3 belief.py --net magiclp-6.bin --data P[,P2] [--test Q] --out belief.bin
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill import load_bin  # noqa: E402
from net import tensors  # noqa: E402
from shard import read, subset  # noqa: E402


def load(prefixes: list[str]):
    """The decisions with a hands line: their encoder, batch, rows, games, true hands
    and samples, and the belief vocabulary's size."""
    report = json.loads(Path(prefixes[0] + ".json").read_text())
    enc, size = report["encoder"], int(report["belief_size"])
    batch = read([p + ".bin" for p in prefixes], enc)
    first = np.concatenate([[0], np.cumsum(batch.games["ndec"].astype(np.int64))[:-1]])
    index = {(int(g), int(r)): k for k, (g, r) in enumerate(zip(
        batch.games["game"].astype(np.int64)[batch.game], np.arange(len(batch.dec)) - first[batch.game]))}
    rows, games, true, samples = [], [], [], []
    for p in prefixes:
        with open(p + ".hands.jsonl") as handle:
            for line in handle:
                d = json.loads(line)
                if not d["check"]:
                    raise ValueError(f"{p}: game {d['game']} row {d['row']}: a sampled hand disagrees with its world")
                k = index.get((int(d["game"]), int(d["row"])))
                if k is None:
                    raise ValueError(f"{p}: game {d['game']} row {d['row']} has no decision")
                if int(batch.dec["seat"][k]) != int(d["seat"]):
                    raise ValueError(f"{p}: game {d['game']} row {d['row']}: seat mismatch")
                rows.append(k)
                games.append(int(d["game"]) + (len(prefixes) > 1) * 10**9 * prefixes.index(p))
                true.append(d["true"])
                samples.append(d["samples"])
    order = np.argsort(rows, kind="stable")
    pick = lambda xs: [xs[i] for i in order]  # noqa: E731
    return enc, batch, np.asarray(rows)[order], np.asarray(games)[order], pick(true), pick(samples), size


@torch.no_grad()
def trunks(net, batch, rows: np.ndarray, size: int = 4096) -> np.ndarray:
    out = []
    for part in np.array_split(rows, max(1, -(-len(rows) // size))):
        _, _, h = net(tensors(subset(batch, part)), trunk=True)
        out.append(h.numpy())
    return np.concatenate(out).astype(np.float32)


def bags(true: list, samples: list) -> tuple[np.ndarray, np.ndarray]:
    """Every hand flattened, decision by decision (the true hand first, then the
    samples): card ids and each hand's offset."""
    ids, offsets = [], []
    for t, ss in zip(true, samples):
        for hand in [t, *ss]:
            offsets.append(len(ids))
            ids.extend(hand)
    return np.asarray(ids, np.int64), np.asarray(offsets, np.int64)


class Belief(nn.Module):
    def __init__(self, trunk: int, vocab: int, hidden: int = 256, width: int = 64):
        super().__init__()
        self.l1 = nn.Linear(trunk, hidden)
        self.l2 = nn.Linear(hidden, width)
        self.cards = nn.EmbeddingBag(vocab, width, mode="sum")
        self.bias = nn.EmbeddingBag(vocab, 1, mode="sum")
        nn.init.normal_(self.cards.weight, std=0.05)
        nn.init.zeros_(self.bias.weight)

    def forward(self, trunk: torch.Tensor, ids: torch.Tensor, offsets: torch.Tensor, per: int) -> torch.Tensor:
        """Scores [n, per] of the `per` hands of each of the n decisions."""
        q = self.l2(torch.relu(self.l1(trunk)))
        hand = self.cards(ids, offsets).view(len(trunk), per, -1)
        return (hand * q[:, None, :]).sum(-1) + self.bias(ids, offsets).view(len(trunk), per)

    def export(self, path: str) -> None:
        tensors_ = [self.l1.weight, self.l1.bias, self.l2.weight, self.l2.bias,
                    self.cards.weight, self.bias.weight[:, 0]]
        d, h, e, v = self.l1.in_features, self.l1.out_features, self.l2.out_features, self.cards.num_embeddings
        with open(path, "wb") as handle:
            handle.write(b"MLPB1" + struct.pack("<4I", d, h, e, v))
            for t in tensors_:
                handle.write(t.detach().cpu().numpy().astype("<f4").tobytes())


def subset_hands(ids, offsets, per: int, dec: np.ndarray):
    """The hands of decisions `dec` (bags of `per` hands each), re-based."""
    hands = (dec[:, None] * per + np.arange(per)[None, :]).ravel()
    ends = np.r_[offsets[1:], len(ids)]
    lens = ends[hands] - offsets[hands]
    new_ids = np.concatenate([ids[offsets[h]: ends[h]] for h in hands]) if len(hands) else np.zeros(0, np.int64)
    new_off = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    return torch.as_tensor(new_ids), torch.as_tensor(new_off)


def evaluate(model, x, ids, offsets, per, dec, true, samples, rng, draws: int = 32, basics_from: int = 0) -> dict:
    with torch.no_grad():
        s = []
        for part in np.array_split(dec, max(1, -(-len(dec) // 8192))):
            i, o = subset_hands(ids, offsets, per, part)
            s.append(model(x[part], i, o, per).numpy())
        s = np.concatenate(s)
    loss = float(np.mean(np.log(np.exp(s - s.max(1, keepdims=True)).sum(1)) + s.max(1) - s[:, 0]))
    acc = float(np.mean(s.argmax(1) == 0))

    def overlap(a, b):
        ca, cb = {}, {}
        for c in a:
            ca[c] = ca.get(c, 0) + 1
        for c in b:
            cb[c] = cb.get(c, 0) + 1
        return sum(min(n, cb.get(c, 0)) for c, n in ca.items()) / max(len(a), 1)

    lands = lambda h: sum(c >= basics_from for c in h)  # noqa: E731
    plain, kept, plain_l, kept_l = [], [], [], []
    for j, d in enumerate(dec):
        ov = np.array([overlap(true[d], h) for h in samples[d]])
        le = np.array([abs(lands(h) - lands(true[d])) for h in samples[d]])
        g = s[j, 1:][None, :] - np.log(-np.log(rng.uniform(1e-12, 1 - 1e-12, (draws, per - 1))))
        pick = g.argmax(1)
        plain.append(ov.mean())
        kept.append(ov[pick].mean())
        plain_l.append(le.mean())
        kept_l.append(le[pick].mean())
    return {"n": int(len(dec)), "loss": loss, "chance_loss": float(np.log(per)), "accuracy": acc,
            "chance": 1.0 / per, "overlap_sampler": float(np.mean(plain)), "overlap_belief": float(np.mean(kept)),
            "basics_error_sampler": float(np.mean(plain_l)), "basics_error_belief": float(np.mean(kept_l))}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--net", required=True)
    p.add_argument("--data", required=True, help="selfplay --hands prefixes, comma-separated")
    p.add_argument("--test", default="", help="another data set, scored only (e.g. heldout-64 decks)")
    p.add_argument("--out", required=True, help="the MLPB1 file to write")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    enc, batch, rows, games, true, samples, size = load(args.data.split(","))
    basics = int(enc["vocab"])  # belief ids from here up are basic lands
    per = 1 + len(samples[0])
    if any(len(s) + 1 != per for s in samples):
        raise ValueError("every line needs the same number of samples")
    net = load_bin(args.net, enc).eval()
    x = torch.as_tensor(trunks(net, batch, rows))
    ids, offsets = bags(true, samples)
    if ids.max() >= size:
        raise ValueError(f"belief id {ids.max()} outside the vocabulary of {size}")
    # Split by game: 80% train, 10% validation (early stopping), 10% test.
    unique = np.unique(games)
    u = dict(zip(unique, rng.uniform(size=len(unique))))
    r = np.array([u[g] for g in games])
    train, val, test = np.flatnonzero(r < 0.8), np.flatnonzero((r >= 0.8) & (r < 0.9)), np.flatnonzero(r >= 0.9)
    print(f"{len(rows):,} decisions from {len(unique):,} games; {per} hands each; trunk {x.shape[1]}; "
          f"vocabulary {size}; train {len(train):,} val {len(val):,} test {len(test):,}", flush=True)

    model = Belief(x.shape[1], size, args.hidden, args.width)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best, best_state, stale = float("inf"), None, 0
    for epoch in range(args.epochs):
        model.train()
        for part in np.array_split(rng.permutation(train), max(1, len(train) // 1024)):
            i, o = subset_hands(ids, offsets, per, part)
            s = model(x[part], i, o, per)
            loss = nn.functional.cross_entropy(s, torch.zeros(len(part), dtype=torch.long))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        v = evaluate(model, x, ids, offsets, per, val, true, samples, rng, draws=1)
        print(f"epoch {epoch}: val loss {v['loss']:.4f} (chance {v['chance_loss']:.4f}) accuracy {v['accuracy']:.3f}", flush=True)
        if v["loss"] < best - 1e-4:
            best, best_state, stale = v["loss"], {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= 3:
                break
    model.load_state_dict(best_state)
    model.eval()
    report = {"data": args.data, "decisions": int(len(rows)), "per": per, "vocabulary": size,
              "hidden": args.hidden, "width": args.width,
              "test": evaluate(model, x, ids, offsets, per, test, true, samples, rng, basics_from=basics)}
    if args.test:
        enc2, batch2, rows2, games2, true2, samples2, size2 = load(args.test.split(","))
        if size2 != size or len(samples2[0]) + 1 != per:
            raise ValueError("--test needs the same vocabulary and number of samples")
        x2 = torch.as_tensor(trunks(net, batch2, rows2))
        ids2, off2 = bags(true2, samples2)
        report["transfer"] = evaluate(model, x2, ids2, off2, per, np.arange(len(rows2)), true2, samples2, rng,
                                      basics_from=basics)
        report["transfer"]["data"] = args.test
    model.export(args.out)
    print(json.dumps(report, indent=1))
    Path(args.out + ".json").write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
