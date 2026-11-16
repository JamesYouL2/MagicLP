"""Per-decision features for the oracle-critic probe, one self-play shard at a time.

    python extract.py --repo REPO --net NET.bin --shard S.bin [S.json beside it] --out S.npz

For every recorded decision of a game that recorded both seats:
  h      trunk output of the deciding seat (float16)
  v      the net's own value
  y      the deciding seat's outcome (0, 0.5, 1)
  game   game id, phase (position of the decision in the game, 0..1)
  mine   index of the deciding seat's own previous recorded decision, -1 none
  prev / nxt   index (into this file's rows) of the opponent's previous / next recorded decision, -1 none
  hand   the deciding seat's own hand (vocab ids), as a CSR (hand_ptr, hand_ids)
The opponent's hand at prev/nxt is hand[prev]/hand[nxt]; its view is h[prev]/h[nxt].
"""
import argparse
import json
import sys

import numpy as np
import torch


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--net", required=True)
    p.add_argument("--shard", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sys.path.insert(0, f"{a.repo}/ml/mlp_selfplay")
    from average import read_weights
    from net import MlpNet, tensors
    from shard import read

    enc = json.load(open(a.shard[:-4] + ".json"))["encoder"]
    header, ws = read_weights(a.net)
    shape = {n: w.shape for n, w in ws}
    sizes = {"emb": shape["emb.weight"][1], "obj": shape["obj2.weight"][0], "trunk": shape["tr2.weight"][0],
             "head": shape["v1.weight"][0], "depth": sum(n.startswith("tr") and n.endswith(".weight") for n in shape)}
    net = MlpNet(enc, **sizes).eval()
    net.load_state_dict({n: torch.from_numpy(w) for n, w in ws})

    b = read([a.shard], enc)
    n = len(b.dec)
    with torch.no_grad():
        v, _, h = net(tensors(b), trunk=True)
    v, h = v.numpy(), h.numpy()

    seat = b.dec["seat"].astype(np.int64)
    keep = ((b.games["mask"] & 3) == 3)[b.game]
    prev = np.full(n, -1, np.int64)
    nxt = np.full(n, -1, np.int64)
    mine = np.full(n, -1, np.int64)
    phase = np.zeros(n, np.float32)
    starts = np.flatnonzero(np.r_[True, b.game[1:] != b.game[:-1]])
    ends = np.r_[starts[1:], n]
    for lo, hi in zip(starts, ends):
        last = [-1, -1]
        for d in range(lo, hi):
            prev[d] = last[1 - seat[d]]
            mine[d] = last[seat[d]]
            last[seat[d]] = d
        last = [-1, -1]
        for d in range(hi - 1, lo - 1, -1):
            nxt[d] = last[1 - seat[d]]
            last[seat[d]] = d
        phase[lo:hi] = (np.arange(hi - lo) + 0.5) / (hi - lo)
    y = b.games["reward"][b.game, seat].astype(np.float32)

    hand = b.obj["group"] == 2
    owner = b.obj_dec[hand]
    ids = b.obj["vocab"][hand].astype(np.int32)
    order = np.argsort(owner, kind="stable")
    owner, ids = owner[order], ids[order]
    ptr = np.searchsorted(owner, np.arange(n + 1)).astype(np.int64)

    # keep only two-seat games; remap indices
    rows = np.flatnonzero(keep)
    remap = np.full(n, -1, np.int64)
    remap[rows] = np.arange(len(rows))
    fix = lambda x: np.where(x >= 0, remap[np.maximum(x, 0)], -1)  # noqa: E731
    sel_ptr = np.concatenate([[0], np.cumsum(ptr[rows + 1] - ptr[rows])])
    sel_ids = np.concatenate([ids[ptr[r]:ptr[r + 1]] for r in rows]) if len(rows) else np.zeros(0, np.int32)
    np.savez(a.out, h=h[rows].astype(np.float16), v=v[rows], y=y[rows],
             game=b.games["game"][b.game[rows]].astype(np.int64), phase=phase[rows],
             prev=fix(prev[rows]), mine=fix(mine[rows]), seat=seat[rows].astype(np.int8), nxt=fix(nxt[rows]), hand_ptr=sel_ptr, hand_ids=sel_ids,
             vocab=np.int64(enc["vocab"]), draws=np.int64(int((b.games["reward"][:, 0] == 0.5).sum())))
    print(json.dumps({"shard": a.shard, "decisions": int(len(rows)), "games": int(len(b.games))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
