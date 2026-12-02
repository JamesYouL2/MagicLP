"""Has PPO training worn out the net's ability to learn? Cheap checks on actor weight files.

For each net, on the same self-play decisions:
- **Dead and dormant units** per ReLU layer. A unit is dead if it is zero on every decision (or object
  row), dormant if its mean |activation| is at most TAU of its layer's mean (Sokar et al. 2023).
- **Effective rank** (srank, Kumar et al. 2021) of each layer's features: the fewest singular values
  that hold 99% of their sum.
- **Fit speed.** A copy of the net is trained with Adam on fixed random targets: a random policy over
  each decision's offered actions and a random win label. The output layers are reset first, so every net
  starts from the same uniform policy and even value and only its features differ. Lower loss after the
  same steps means more plasticity (Lyle et al. 2022). A freshly initialized net is the reference.

    python plasticity.py --data runs/plasticity/pool6.bin --encoder runs/plasticity/encoder.json \
        --nets fresh runs/magiclp/magiclp-1.bin ... --out runs/plasticity/report.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distill import load_bin  # noqa: E402
from learn import segment_log_softmax  # noqa: E402
from net import MlpNet, tensors  # noqa: E402
from shard import read, subset  # noqa: E402

TAU = 0.025
LAYERS = ("obj1", "obj2", "tr1", "tr2", "v1", "a_out")  # a_out: its input, relu(z), the action layer


def activations(net: MlpNet, t: dict) -> dict[str, torch.Tensor]:
    """Post-ReLU features of each layer on one batch."""
    out: dict[str, torch.Tensor] = {}
    hooks = []
    for name in LAYERS:
        module = getattr(net, name)
        if name == "a_out":
            hooks.append(module.register_forward_pre_hook(lambda m, inp, n=name: out.__setitem__(n, inp[0].detach())))
        else:
            hooks.append(module.register_forward_hook(lambda m, inp, o, n=name: out.__setitem__(n, torch.relu(o).detach())))
    with torch.no_grad():
        net(t)
    for h in hooks:
        h.remove()
    return out


def srank(x: torch.Tensor, delta: float = 0.01) -> int:
    s = torch.linalg.svdvals(x.double())
    c = torch.cumsum(s, 0) / s.sum()
    return int((c < 1 - delta).sum()) + 1


def describe(feats: dict[str, torch.Tensor], rank_rows: int, rng: np.random.Generator) -> dict:
    rows = {}
    for name, x in feats.items():
        mean = x.abs().mean(0)
        score = mean / mean.mean().clamp(min=1e-12)
        pick = torch.as_tensor(rng.choice(len(x), min(rank_rows, len(x)), replace=False))
        rows[name] = {"units": x.shape[1], "dead": float((x.abs().amax(0) == 0).float().mean()),
                      "dormant": float((score <= TAU).float().mean()), "srank": srank(x[pick]),
                      "active": float((x > 0).float().mean())}
    return rows


def fit(net: MlpNet, batch, steps: int, lr: float, minibatch: int, seed: int) -> list[float]:
    """Loss curve of fitting fixed random targets (the same for every net)."""
    net = copy.deepcopy(net).train()
    with torch.no_grad():  # output layers as a fresh net's, so every net starts uniform and even: only features differ
        for layer in (net.a_out, net.v2):
            torch.manual_seed(seed)
            layer.reset_parameters()
            layer.weight.mul_(0.01)
            layer.bias.zero_()
    g = np.random.default_rng(seed)
    n_dec = len(batch.dec)
    target_logit = torch.as_tensor(g.normal(0.0, 2.0, int(batch.dec["nact"].sum())), dtype=torch.float32)
    target_win = torch.as_tensor(g.integers(0, 2, n_dec), dtype=torch.float32)
    off = np.concatenate([[0], np.cumsum(batch.dec["nact"].astype(np.int64))[:-1]])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    curve = []
    for step in range(steps + 1):
        idx = np.sort(g.choice(n_dec, minibatch, replace=False))
        sub = subset(batch, idx)
        t = tensors(sub)
        rows = np.concatenate([np.arange(off[k], off[k] + batch.dec["nact"][k]) for k in idx])
        value, logits = net(t)
        seg = t["act_dec"]
        lp = segment_log_softmax(logits, seg, len(idx))
        tp = segment_log_softmax(target_logit[rows], seg, len(idx)).exp()
        ce = -(tp * lp).sum() / len(idx)
        bce = torch.nn.functional.binary_cross_entropy(value.clamp(1e-6, 1 - 1e-6), target_win[idx])
        loss = ce + bce
        if step % 50 == 0:
            curve.append(round(float(loss), 4))
        if step < steps:
            opt.zero_grad()
            loss.backward()
            opt.step()
    return curve


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="a self-play shard (.bin)")
    p.add_argument("--encoder", required=True, help="the actor's encoder report (.json)")
    p.add_argument("--nets", nargs="+", required=True, help="weight files; 'fresh' is a new net of the first file's sizes")
    p.add_argument("--decisions", type=int, default=20000)
    p.add_argument("--rank-rows", type=int, default=4000)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lrs", default="1e-4,1e-3")
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(6)
    enc = json.load(open(args.encoder))["encoder"]
    batch = read([args.data], enc)
    rng = np.random.default_rng(args.seed)
    keep = np.sort(rng.choice(len(batch.dec), min(args.decisions, len(batch.dec)), replace=False))
    batch = subset(batch, keep)
    t = tensors(batch)
    first = next(n for n in args.nets if n != "fresh")
    report = {"data": args.data, "decisions": len(batch.dec), "tau": TAU, "nets": {}}
    for name in args.nets:
        if name == "fresh":
            torch.manual_seed(args.seed)
            ref = load_bin(first, enc)
            net = MlpNet(enc, **{k: ref.sizes[k] for k in ("emb", "obj", "trunk", "head", "depth")})
        else:
            net = load_bin(name, enc)
        net.eval()
        row = {"layers": describe(activations(net, t), args.rank_rows, rng),
               "weight_norm": {n: round(float(getattr(net, n).weight.detach().norm()), 2) for n in LAYERS},
               "fit": {lr: fit(net, batch, args.steps, float(lr), args.minibatch, args.seed + 1) for lr in args.lrs.split(",")}}
        report["nets"][os.path.basename(name)] = row
        print(os.path.basename(name), json.dumps({k: (v["dead"], v["dormant"], v["srank"]) for k, v in row["layers"].items()}),
              {lr: c[-1] for lr, c in row["fit"].items()}, flush=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
