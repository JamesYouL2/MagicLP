"""Stage 1 plumbing checks for the Rust actor against the torch net.

1. Parity: torch recomputes every recorded value and logit from the shard's
   integers; both must match what the actor stored.
2. Legality: every chosen index is inside the offered set, the stored
   log-probability is the chosen action's log-softmax, and the actor counted
   no invalid action.
3. Determinism: the same seeds give byte-identical game blocks with 3 workers
   and with 1.

    python check_actor.py --actor BIN --pack sim_HOB.json.gz --decks pod.json --work DIR

--emb, --obj, --trunk, --head and --depth check a net of other sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from net import MlpNet, save_weights, sizes, tensors  # noqa: E402
from shard import blocks, read  # noqa: E402


def run(actor: str, *args: str) -> None:
    subprocess.run([actor, *args], check=True)


def raw_blocks(path: str, enc: dict) -> dict[int, bytes]:
    data = open(path, "rb").read()
    out, at = {}, 0
    for head, dec, obj, act in blocks(data, enc):
        size = 32 + dec.nbytes + obj.nbytes + act.nbytes
        out[int(head["game"])] = data[at : at + size]
        at += size
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor", required=True)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--decks", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--tol", type=float, default=1e-5)
    for key, value in sizes().items():
        if key not in ("attn", "heads"):  # the actor has no attention
            parser.add_argument(f"--{key}", type=int, default=value)
    args = parser.parse_args()
    os.makedirs(args.work, exist_ok=True)
    common = ["--pack", args.pack, "--decks", args.decks]
    enc_path = os.path.join(args.work, "encoder")
    run(args.actor, "encoder", *common, "--out", enc_path)
    enc = json.load(open(enc_path + ".json"))["encoder"]

    torch.manual_seed(0)
    net = MlpNet(enc, **{key: getattr(args, key) for key in sizes() if key not in ('attn', 'heads')})
    with torch.no_grad():
        # Undo the near-uniform head init so logits and values are O(1) and
        # the parity check measures something.
        net.a_out.weight.mul_(100)
        net.v2.weight.mul_(100)
        net.a_kind.weight.mul_(10)
    weights = os.path.join(args.work, "init.bin")
    save_weights(net, weights)

    outs = {}
    for workers in (3, 1):
        out = os.path.join(args.work, f"sp-w{workers}")
        run(args.actor, "selfplay", *common, "--net", weights, "--games", str(args.games),
            "--seed", "7", "--workers", str(workers), "--out", out)
        outs[workers] = out
    report = json.load(open(outs[3] + ".json"))
    totals = report["totals"]
    failures = []

    a, b = raw_blocks(outs[3] + ".bin", enc), raw_blocks(outs[1] + ".bin", enc)
    if a != b:
        differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        failures.append(f"determinism: games {differ[:10]} differ between 3 and 1 workers")

    batch = read([outs[3] + ".bin"], enc)
    with torch.no_grad():
        value, logits = net(tensors(batch))
    value_err = float(np.abs(value.numpy() - batch.dec["value"]).max())
    logit_err = float(np.abs(logits.numpy() - batch.act["logit"]).max())
    if value_err > args.tol or logit_err > args.tol:
        failures.append(f"parity: max |value| error {value_err:.2e}, max |logit| error {logit_err:.2e}")

    nact = batch.dec["nact"].astype(np.int64)
    if (batch.dec["chosen"] >= nact).any():
        failures.append("legality: a chosen index lies outside the offered set")
    if (nact < 2).any():
        failures.append("legality: a forced decision was recorded")
    offsets = np.concatenate([[0], np.cumsum(nact)[:-1]])
    stored = torch.as_tensor(batch.act["logit"].astype(np.float64))
    logp_err = 0.0
    for d in range(len(nact)):
        row = stored[offsets[d] : offsets[d] + nact[d]]
        expected = torch.log_softmax(row, 0)[int(batch.dec["chosen"][d])].item()
        logp_err = max(logp_err, abs(expected - float(batch.dec["logp"][d])))
    if logp_err > 1e-4:
        failures.append(f"legality: stored log-probability off by {logp_err:.2e}")
    if totals["invalid"] or totals["errors"] or totals["internal"]:
        failures.append(f"actor: invalid {totals['invalid']}, errors {totals['errors']}, internal {totals['internal']}")

    print(json.dumps({
        "games": totals["games"], "decisions": totals["decisions"], "forced": totals["forced"],
        "recorded": int(len(batch.dec)), "objects": int(len(batch.obj)), "actions": int(len(batch.act)),
        "value_err": value_err, "logit_err": logit_err, "logp_err": logp_err,
        "blocks_identical": a == b, "wall_s": report["wall_s"],
    }, indent=1))
    for failure in failures:
        print("FAIL", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
