"""Stage 1 plumbing checks for the Rust actor against the torch net.

1. Parity: torch recomputes every recorded value and logit from the shard's
   integers; both must match what the actor stored.
2. Legality: every chosen index is inside the offered set, the stored
   log-probability is the chosen action's log-softmax, and the actor counted
   no invalid action.
3. Determinism: the same seeds give byte-identical game blocks with 3 workers
   and with 1.
4. Frozen-net partner: `selfplay --gauntlet mlp:<weights> --gauntlet-frac 1` seats
   that net against the learner in every game (opponent -2, one learner seat),
   records only the learner's decisions (parity against the learner, not the
   partner) and is deterministic across worker counts; with the learner's own
   weights as the partner the games differ, so the partner plays its own net.
5. Eval's per-game record: `pair_games` has one entry per pair, on the deck pair
   the actor's strided schedule names, and each pair's mean is its pair score.
   With sides A and B swapped, each pair's first game is the original second
   game, so side A holds the pair's first deck in the first game.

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
        parser.add_argument(f"--{key}", type=int, default=value)
    args = parser.parse_args()
    os.makedirs(args.work, exist_ok=True)
    common = ["--pack", args.pack, "--decks", args.decks]
    enc_path = os.path.join(args.work, "encoder")
    run(args.actor, "encoder", *common, "--out", enc_path)
    enc = json.load(open(enc_path + ".json"))["encoder"]

    torch.manual_seed(0)
    torch.set_num_threads(3)
    net = MlpNet(enc, **{key: getattr(args, key) for key in sizes()}).eval()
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
    # Bound attention's padded batch memory; a whole game panel can have
    # thousands of decisions with very different object counts.
    from shard import subset
    values, all_logits = [], []
    with torch.no_grad():
        for start in range(0, len(batch.dec), 64):
            part = subset(batch, np.arange(start, min(start + 64, len(batch.dec))))
            value, logits = net(tensors(part))
            values.append(value.numpy())
            all_logits.append(logits.numpy())
    value_err = float(np.abs(np.concatenate(values) - batch.dec["value"]).max())
    logit_err = float(np.abs(np.concatenate(all_logits) - batch.act["logit"]).max())
    if not np.isfinite([value_err, logit_err]).all() or value_err > args.tol or logit_err > args.tol:
        failures.append(f"parity: max |value| error {value_err:.2e}, max |logit| error {logit_err:.2e}")

    nact = batch.dec["nact"].astype(np.int64)
    if (batch.dec["chosen"] >= nact).any():
        failures.append("legality: a chosen index lies outside the offered set")
    if (nact < 2).any():
        failures.append("legality: a forced decision was recorded")
    offsets = np.concatenate([[0], np.cumsum(nact)[:-1]])
    stored = torch.as_tensor(batch.act["logit"].astype(np.float64))
    if not torch.isfinite(stored).all() or not np.isfinite(batch.dec["logp"]).all():
        failures.append("legality: non-finite stored logits or log-probabilities")
    logp_err = 0.0
    for d in range(len(nact)):
        row = stored[offsets[d] : offsets[d] + nact[d]]
        expected = torch.log_softmax(row, 0)[int(batch.dec["chosen"][d])].item()
        logp_err = max(logp_err, abs(expected - float(batch.dec["logp"][d])))
    if logp_err > 1e-4:
        failures.append(f"legality: stored log-probability off by {logp_err:.2e}")
    if totals["invalid"] or totals["errors"] or totals["internal"]:
        failures.append(f"actor: invalid {totals['invalid']}, errors {totals['errors']}, internal {totals['internal']}")

    # 4. A frozen net as the gauntlet partner, in every game.
    torch.manual_seed(1)
    other = MlpNet(enc, **{key: getattr(args, key) for key in sizes()}).eval()
    with torch.no_grad():
        other.a_out.weight.mul_(100)
        other.a_kind.weight.mul_(10)
    partner = os.path.join(args.work, "partner.bin")
    save_weights(other, partner)
    gouts = {}
    for workers in (3, 1):
        out = os.path.join(args.work, f"gp-w{workers}")
        run(args.actor, "selfplay", *common, "--net", weights, "--gauntlet", f"mlp:{partner}", "--gauntlet-frac", "1",
            "--games", str(args.games), "--seed", "9", "--workers", str(workers), "--out", out)
        gouts[workers] = out
    # The same games with the learner itself as the partner: they must differ, or the partner was not its own net.
    same = os.path.join(args.work, "gp-self")
    run(args.actor, "selfplay", *common, "--net", weights, "--gauntlet", f"mlp:{weights}", "--gauntlet-frac", "1",
        "--games", str(args.games), "--seed", "9", "--workers", "1", "--out", same)
    gtotals = json.load(open(gouts[3] + ".json"))["totals"]
    if raw_blocks(gouts[3] + ".bin", enc) != raw_blocks(gouts[1] + ".bin", enc):
        failures.append("partner: games differ between 3 and 1 workers")
    if raw_blocks(same + ".bin", enc) == raw_blocks(gouts[1] + ".bin", enc):
        failures.append("partner: the same games with the learner as partner; the partner net is not its own")
    gbatch = read([gouts[3] + ".bin"], enc)
    games = gbatch.games
    if len(games) != args.games or (games["opponent"] != -2).any() or not np.isin(games["mask"], [1, 2]).all():
        failures.append(f"partner: opponents {sorted(set(games['opponent'].tolist()))}, masks {sorted(set(games['mask'].tolist()))}")
    with torch.no_grad():
        gvalues, glogits = [], []
        for start in range(0, len(gbatch.dec), 64):
            part = subset(gbatch, np.arange(start, min(start + 64, len(gbatch.dec))))
            value, logits = net(tensors(part))
            gvalues.append(value.numpy())
            glogits.append(logits.numpy())
    gerr = max(float(np.abs(np.concatenate(gvalues) - gbatch.dec["value"]).max()),
               float(np.abs(np.concatenate(glogits) - gbatch.act["logit"]).max()))
    if not np.isfinite(gerr) or gerr > args.tol:
        failures.append(f"partner: a recorded decision is not the learner's (parity error {gerr:.2e})")
    if gtotals["invalid"] or gtotals["errors"] or gtotals["internal"]:
        failures.append(f"partner: invalid {gtotals['invalid']}, errors {gtotals['errors']}, internal {gtotals['internal']}")

    # 5. Eval's per-game record.
    pairs = args.games
    deck_count = len(json.load(open(args.decks)))
    deck_pairs = [(i, j) for i in range(deck_count) for j in range(i + 1, deck_count)]
    reports = {}
    for name, a_side, b_side in (("ev", weights, partner), ("ev-swap", partner, weights)):
        out = os.path.join(args.work, name)
        run(args.actor, "eval", *common, "--a", f"mlp:{a_side}", "--b", f"mlp:{b_side}", "--pairs", "1",
            "--limit", str(pairs), "--seed", "11", "--out", out)
        reports[name] = json.load(open(out + ".json"))
    ev, swap = reports["ev"], reports["ev-swap"]
    games_ok = len(ev["pair_games"]) == ev["pairs"] == pairs
    for k, (g, h, score) in enumerate(zip(ev["pair_games"], swap["pair_games"], ev["pair_scores"])):
        expected = list(deck_pairs[k * len(deck_pairs) // pairs])
        valid = (all(s in (0.0, 0.5, 1.0) for s in g["a_score"]) and all(t > 0 for t in g["turns"])
                 and all(s == 0.5 for s, c in zip(g["a_score"], g["capped"]) if c))
        swapped = (h["decks"] == g["decks"] and h["a_score"] == [1 - g["a_score"][1], 1 - g["a_score"][0]]
                   and h["turns"] == g["turns"][::-1])
        if g["decks"] != expected or abs(sum(g["a_score"]) / 2 - score) > 1e-12 or not valid or not swapped:
            games_ok = False
            failures.append(f"eval: pair {k} {g} (swapped {h}, pair score {score}, decks expected {expected})")
            break
    if not games_ok and not any(f.startswith("eval:") for f in failures):
        failures.append(f"eval: {len(ev['pair_games'])} pair_games for {ev['pairs']} pairs")

    print(json.dumps({
        "eval_pairs": ev["pairs"], "eval_games_ok": games_ok,
        "partner_games": len(games), "partner_recorded": int(len(gbatch.dec)), "partner_err": gerr,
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
