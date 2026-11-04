"""Behaviour-cloning warm start: fit the net to a teacher bot's choices.

The actor's `imitate` mode plays `--games` games with the teacher in both
seats and records its choices in `--per-shard` game shards under
`DIR/data/` (the last shard is held out). The net learns the teacher's pick
by cross-entropy over the offered actions and the game outcome by the same
value regression PPO uses, streamed one shard at a time. Each epoch writes
`DIR/bc-epN.bin` (the actor's weights) and `DIR/bc.pt` (`{"net": ...}`, what
`train.py --init` loads), with held-out accuracy, cross-entropy and value
Brier to `DIR/bc.jsonl`. Resumable: existing shards are kept.

`--card-features NPZ` (`card_features.py`) makes each card's embedding
`W . features + delta_card`, with decoupled weight decay `--delta-decay` on
the deltas only, so a card seen in few games borrows from cards that do the
same thing. The saved weights fold that back into a plain embedding table,
so the actor and `train.py --init` need nothing new. `--data` and
`--train-shards` reuse existing shards and cut the training set for a
data-size comparison; held-out accuracy is also split by how often the
chosen action's card (its own, else its source object's) was offered in training (`acc_rare` under 300 offers,
`acc_mid` under 3,000, `acc_common`).

DAgger: `--student WEIGHTS` has the net play instead (sampled; the teacher's
own pick with probability `--beta`) while the teacher labels every decision
it reaches, so the shards cover the student's own mistakes; `--extra-data
DIR,...` adds every shard of earlier directories (the teacher's own games,
earlier rounds) to the training set. The holdout stays this run's last shard.

Architecture: `--emb/--obj/--trunk/--head/--depth` set the layer widths and
trunk depth (the actor reads them from the weight shapes) and `--attn N` adds
N attention blocks over the objects (torch-only: such a run writes `bc.pt`
but no `.bin`). `bc.pt` carries the sizes. Each epoch also scores a fixed
sample of `--train-probe` training shards (`train_ce`, `train_acc`), drawn
with its own generator so the training order is unchanged, which tells
underfitting (train close to holdout) from too little data.

    python bc.py --actor BIN --pack P --decks a.json --work DIR --teacher quick-blind-v10
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learn import outcomes, segment_log_softmax  # noqa: E402
from net import MlpNet, save_weights, sizes, tensors  # noqa: E402
from shard import read, subset  # noqa: E402


RARE, MID = 300, 3000


class CardEmbedding(torch.nn.Module):
    """A card's embedding as a linear map of its static features plus a per-card delta."""

    def __init__(self, table: np.ndarray, width: int):
        super().__init__()
        self.register_buffer("table", torch.as_tensor(table, dtype=torch.float32))
        self.proj = torch.nn.Linear(table.shape[1], width, bias=False)
        self.delta = torch.nn.Embedding(table.shape[0], width)
        with torch.no_grad():
            self.delta.weight.zero_()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.proj(self.table[idx]) + self.delta(idx)


def plain(net: MlpNet) -> MlpNet:
    """The same function as a plain `MlpNet`: card features folded into the embedding table."""
    if not isinstance(net.emb, CardEmbedding):
        return net
    out = MlpNet(net.enc, **net.sizes)
    state = {k: v for k, v in net.state_dict().items() if not k.startswith("emb.")}
    with torch.no_grad():
        state["emb.weight"] = net.emb(torch.arange(net.emb.table.shape[0], device=net.emb.table.device))
    out.load_state_dict(state)
    return out


def action_cards(part) -> np.ndarray:
    """Each action row's card: its own card id, else its source object's (0: none)."""
    refs, role = part.refs_global, part.act["role"]
    first = np.argmax((refs >= 0) & (role == 0), axis=1)
    row = refs[np.arange(len(refs)), first]
    ok = (row >= 0) & (role[np.arange(len(refs)), first] == 0)
    source = np.where(ok, part.obj["vocab"][np.where(ok, row, 0)], 0)
    return np.where(part.act["card"] != 0, part.act["card"], source)


def chosen_cards(part) -> np.ndarray:
    offsets = np.concatenate([[0], np.cumsum(part.dec["nact"].astype(np.int64))[:-1]])
    return action_cards(part)[offsets + part.dec["chosen"].astype(np.int64)]


def scored(net: MlpNet, part, value_coef: float) -> list[dict]:
    """`losses` stats over `part` in chunks of about 8192 decisions."""
    return [losses(net, subset(part, idx), value_coef)[1]
            for idx in np.array_split(np.arange(len(part.dec)), max(1, len(part.dec) // 8192))]


def losses(net: MlpNet, part, value_coef: float) -> tuple[torch.Tensor, dict]:
    dev = next(net.parameters()).device
    t = tensors(part, dev)
    value, logits = net(t)
    seg = t["act_dec"]
    logp_all = segment_log_softmax(logits, seg, len(part.dec))
    offsets = torch.as_tensor(np.concatenate([[0], np.cumsum(part.dec["nact"].astype(np.int64))[:-1]]), device=dev)
    chosen = offsets + torch.as_tensor(part.dec["chosen"].astype(np.int64), device=dev)
    ce = -logp_all[chosen]
    peak = torch.full((len(part.dec),), -torch.inf, device=dev).scatter_reduce(0, seg, logits, "amax", include_self=True)
    hit = (logits[chosen] >= peak).float()
    sq = (value - torch.as_tensor(outcomes(part), dtype=torch.float32, device=dev)) ** 2
    loss = ce.mean() + value_coef * sq.mean()
    return loss, {"ce": float(ce.detach().mean()), "acc": float(hit.mean()), "brier": float(sq.detach().mean()),
                  "hit": hit.cpu().numpy()}


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--actor", "--pack", "--decks", "--work"):
        parser.add_argument(name, required=True)
    parser.add_argument("--teacher", default="quick-blind-v10")
    parser.add_argument("--knowledge", default="format-pool-v1")
    parser.add_argument("--games", type=int, default=12000)
    parser.add_argument("--per-shard", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--minibatch", type=int, default=2048)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", default="cpu", help="torch device for the learner (cuda on a GPU box)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--data", default="", help="shard directory (default WORK/data)")
    parser.add_argument("--train-shards", type=int, default=0, help="train on the first N shards only (0: all)")
    parser.add_argument("--student", default="", help="actor weights that play while the teacher labels (DAgger)")
    parser.add_argument("--beta", type=float, default=0.0, help="DAgger: chance the teacher's pick is played")
    parser.add_argument("--extra-data", default="", help="comma-separated shard directories added to training")
    parser.add_argument("--card-features", default="", help="card_features.py table: embedding = W . features + delta")
    parser.add_argument("--delta-decay", type=float, default=0.1)
    for key, value in sizes().items():
        parser.add_argument(f"--{key}", type=int, default=value)
    parser.add_argument("--train-probe", type=int, default=4, help="training shards scored each epoch (0: none)")
    args = parser.parse_args()
    arch = {key: getattr(args, key) for key in sizes()}
    torch.set_num_threads(args.threads)
    data = args.data or os.path.join(args.work, "data")
    os.makedirs(data, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)

    shards = []
    for k in range(-(-args.games // args.per_shard)):
        out = os.path.join(data, f"imit-{k:03d}")
        if not os.path.exists(out + ".json"):
            subprocess.run([args.actor, "imitate", "--pack", args.pack, "--decks", args.decks,
                            "--teacher", args.teacher, "--knowledge", args.knowledge,
                            "--games", str(min(args.per_shard, args.games - k * args.per_shard)),
                            "--seed", str(args.seed), "--first-id", str(k * args.per_shard),
                            "--workers", str(args.workers), "--out", out]
                           + (["--student", args.student, "--beta", str(args.beta)] if args.student else []), check=True)
        shards.append(out)
    with open(shards[0] + ".json") as handle:
        enc = json.load(handle)["encoder"]
    train, held = shards[:-1], shards[-1]
    if args.train_shards:
        train = train[: args.train_shards]
    for extra in filter(None, args.extra_data.split(",")):
        train += sorted(os.path.join(extra, f[:-5]) for f in os.listdir(extra) if f.endswith(".json"))
    holdout = read([held + ".bin"], enc)
    uniform = float(np.mean(1.0 / holdout.dec["nact"]))
    offered = np.zeros(enc["vocab"], dtype=np.int64)
    for path in train:
        offered += np.bincount(action_cards(read([path + ".bin"], enc)), minlength=enc["vocab"])
    seen = offered[chosen_cards(holdout)]
    card = chosen_cards(holdout) != 0
    buckets = {"rare": card & (seen < RARE), "mid": card & (seen >= RARE) & (seen < MID), "common": card & (seen >= MID)}
    print(f"{len(train)} train shards, holdout {len(holdout.dec)} decisions, uniform acc {uniform:.3f}, "
          + ", ".join(f"{k} {int(v.sum())}" for k, v in buckets.items()), flush=True)

    probe = None
    if args.train_probe:
        picked = np.random.default_rng(args.seed + 1000).choice(len(train), min(args.train_probe, len(train)), replace=False)
        probe = read([train[i] + ".bin" for i in sorted(picked)], enc)
        probe = subset(probe, np.arange(min(len(probe.dec), len(holdout.dec))))

    torch.manual_seed(args.seed)
    net = MlpNet(enc, **arch)
    if args.card_features:
        net.emb = CardEmbedding(np.load(args.card_features)["table"], arch["emb"])
    net.to(args.device)
    if args.card_features:
        delta = [net.emb.delta.weight]
        rest = [p for p in net.parameters() if p is not net.emb.delta.weight]
        opt = torch.optim.AdamW([{"params": rest, "weight_decay": 0.0},
                                 {"params": delta, "weight_decay": args.delta_decay}], lr=args.lr)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        started, steps = time.time(), 0
        for g in opt.param_groups:  # cosine over epochs
            g["lr"] = args.lr * 0.5 * (1 + np.cos(np.pi * epoch / args.epochs))
        for path in rng.permutation(train):
            batch = read([path + ".bin"], enc)
            perm = rng.permutation(len(batch.dec))
            for start in range(0, len(perm), args.minibatch):
                loss, _ = losses(net, subset(batch, np.sort(perm[start : start + args.minibatch])), args.value_coef)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                steps += 1
        with torch.no_grad():
            parts = scored(net, holdout, args.value_coef)
            probed = scored(net, probe, args.value_coef) if probe is not None else []
        hit = np.concatenate([p.pop("hit") for p in parts])
        row = {"epoch": epoch + 1, "steps": steps, "lr": opt.param_groups[0]["lr"], "train_s": time.time() - started,
               **{k: float(np.mean([p[k] for p in parts])) for k in ("ce", "acc", "brier")}, "uniform_acc": uniform,
               **{f"acc_{k}": float(hit[v].mean()) if v.any() else float("nan") for k, v in buckets.items()}}
        if probed:
            row.update({f"train_{k}": float(np.mean([p[k] for p in probed])) for k in ("ce", "acc")})
        flat = plain(net)
        if not arch["attn"]:
            save_weights(flat, os.path.join(args.work, f"bc-ep{epoch + 1}.bin"))
        torch.save({"net": flat.state_dict(), "sizes": arch}, os.path.join(args.work, "bc.pt"))
        with open(os.path.join(args.work, "bc.jsonl"), "a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
