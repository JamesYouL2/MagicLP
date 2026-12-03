"""E33: how the search targets move the acting policy's mass, on a teach shard.

mlp_actor selfplay --net magiclp-6.bin --teach 6:8:16:1:0.99 --teach-frac 1 --out OUT ...
cd ml/mlp_selfplay; PYTHONPATH=. python3 PATH/TO/targets.py ENCODER.json OUT
"""
import json
import sys

import numpy as np
from learn import act_offsets, search_rows, search_targets
from shard import read

enc = json.load(open(sys.argv[1]))
enc = enc.get("encoder", enc)
out = sys.argv[2]
batch = read([out + ".bin"], enc)
rows = search_rows(batch, out + ".search.jsonl")
off, nact = act_offsets(batch), batch.dec["nact"].astype(np.int64)


def entropy(q):
    q = q[q > 0]
    return float(-(q * np.log(q)).sum())


for tau in (0.03, 0.1):
    target, _ = search_targets(batch, rows, tau)
    err, moved, h0, h1, top_ok = [], [], [], [], 0
    for k, d in enumerate(rows):
        if d is None:
            continue
        lg = batch.act["logit"][off[k]: off[k] + nact[k]].astype(np.float64)
        p = np.exp(lg - lg.max())
        p /= p.sum()
        q = target[off[k]: off[k] + nact[k]].astype(np.float64)
        err.append(np.abs(p[d["cand"]] - np.array(d["probs"])).max())
        top_ok += int(np.argmax(p) == d["top"])
        moved.append(p[d["top"]] - q[d["top"]])
        h0.append(entropy(p))
        h1.append(entropy(q))
    moved = np.array(moved)
    print(f"tau {tau}: {len(moved)} searched; max |p[cand] - logged| {max(err):.1e}; argmax == search top {top_ok / len(moved):.2f}")
    print(f"  entropy pi_old {np.mean(h0):.3f}, target {np.mean(h1):.3f}; argmax mass moved off {moved.mean():+.4f}"
          f" (loses on {np.mean(moved > 1e-4):.2f}, gains on {np.mean(moved < -1e-4):.2f})")
