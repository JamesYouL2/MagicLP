"""The self-play loop: act, learn, snapshot, probe. Resumable from `--work`.

Each iteration the Rust actor plays `--games` games with the latest net (one
seat drawn from the last `--pool-max` snapshots with probability
`--pool-frac`), the learner takes one PPO/NashPG update over that shard, and
the shard is deleted. Every `--snapshot-every` iterations the net joins the
pool and a greedy match against random-v1 on the held-out pod reports the
tier 2 probes (and the tier 1 sanity score).

Tier 1, every iteration, to `metrics.jsonl`: alarms (no pool, pool stuck at 1
for 100 iterations, KL >= 10x the run's median, smoothed brier skill <= 0,
any invalid action) and the descriptive numbers (entropy, clip fraction,
advantage std, AUC, explained variance, capped rate, decisions per game).

    python train.py --actor BIN --pack P --decks a.json,b.json --eval-decks pod.json --work DIR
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
from learn import Config, describe, update  # noqa: E402
from net import MlpNet, save_weights  # noqa: E402
from shard import read  # noqa: E402

KL_FLOOR = 1e-3
BRIER_WARMUP = 20
BRIER_EMA = 0.1


def actor(args, mode: str, *rest: str, decks: str) -> dict:
    out = rest[rest.index("--out") + 1]
    subprocess.run([args.actor, mode, "--pack", args.pack, "--decks", decks,
                    "--workers", str(args.workers), *rest], check=True)
    with open(out + ".json") as handle:
        return json.load(handle)


def probe(args, weights: str, out: str) -> dict:
    """Greedy snapshot vs random-v1: tier 2 probes and the tier 1 sanity score."""
    report = actor(args, "eval", "--a", f"mlp:{weights}", "--b", "random-v1",
                   "--knowledge", "blind-public-v1", "--pairs", "1000", "--limit", str(args.probe_pairs),
                   "--seed", "424242", "--out", out, decks=args.eval_decks)
    t, p = report["totals"], report["totals"]["probes"]
    ratio = lambda a, b: p[a] / p[b] if p[b] else float("nan")  # noqa: E731
    return {
        "vs_random": report["score"], "vs_random_se": report["paired_se"], "pairs": report["pairs"],
        "land_taken": ratio("land_taken", "land_offered"),
        "own_stack_acted": ratio("own_stack_acted", "own_stack_offered"),
        "castable_passed": ratio("castable_passed", "castable_offered"),
        "capped_rate": t["capped"] / max(t["games"], 1),
        "invalid": t["invalid"], "probe_counts": p,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--actor", "--pack", "--decks", "--eval-decks", "--work"):
        parser.add_argument(name, required=True)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--snapshot-every", type=int, default=5)
    parser.add_argument("--pool-max", type=int, default=12)
    parser.add_argument("--pool-frac", type=float, default=0.4)
    parser.add_argument("--probe-pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=3)
    for field, default in vars(Config()).items():
        parser.add_argument(f"--{field.replace('_', '-')}", type=type(default), default=default)
    args = parser.parse_args()
    cfg = Config(**{f: getattr(args, f) for f in vars(Config())})
    torch.set_num_threads(args.threads)
    os.makedirs(os.path.join(args.work, "pool"), exist_ok=True)
    path = lambda *p: os.path.join(args.work, *p)  # noqa: E731

    enc_report = actor(args, "encoder", "--out", path("encoder"), decks=args.decks)
    enc = enc_report["encoder"]
    torch.manual_seed(args.seed)
    net = MlpNet(enc)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    state = {"iteration": 0, "pool": [], "kl": [], "brier_ema": None, "pool_one_since": None,
             "config": vars(cfg), "encoder": enc["encoding"], "pack_checksum": enc_report["pack_checksum"]}
    if os.path.exists(path("state.json")):
        with open(path("state.json")) as handle:
            state = json.load(handle)
        ckpt = torch.load(path("ckpt.pt"))
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
    ref = None  # NashPG magnet; v0 runs eta = 0.

    while state["iteration"] < args.iters:
        it = state["iteration"]
        started = time.time()
        save_weights(net, path("latest.bin"))
        shard = path(f"shard-{it}")
        played = actor(args, "selfplay", "--net", path("latest.bin"),
                       "--pool", ",".join(state["pool"]), "--pool-frac", str(args.pool_frac),
                       "--games", str(args.games), "--seed", str(args.seed),
                       "--first-id", str(it * args.games), "--out", shard, decks=args.decks)
        batch = read([shard + ".bin"], enc)
        totals = played["totals"]
        row = {"iteration": it, "act_s": played["wall_s"], **describe(batch),
               "decisions_per_game": totals["decisions"] / max(totals["games"], 1),
               "forced_share": totals["forced"] / max(totals["decisions"], 1),
               "invalid": totals["invalid"] + totals["errors"] + totals["internal"],
               "pool": len(state["pool"])}
        learn_started = time.time()
        row.update(update(net, opt, batch, cfg, ref, seed=args.seed * 100_003 + it))
        row["learn_s"] = time.time() - learn_started
        os.remove(shard + ".bin")

        alarms = []
        if row["invalid"]:
            alarms.append("invalid_action")
        if it >= args.snapshot_every and not state["pool"]:
            alarms.append("no_pool")
        if len(state["pool"]) == 1:
            state["pool_one_since"] = state["pool_one_since"] if state["pool_one_since"] is not None else it
            if it - state["pool_one_since"] >= 100:
                alarms.append("pool_stuck_at_1")
        else:
            state["pool_one_since"] = None
        if len(state["kl"]) >= 5 and row["kl"] >= 10 * max(float(np.median(state["kl"])), KL_FLOOR):
            alarms.append("kl_spike")
        state["kl"].append(row["kl"])
        skill = row["brier_skill"]
        if skill == skill:  # not NaN
            ema = state["brier_ema"]
            state["brier_ema"] = skill if ema is None else (1 - BRIER_EMA) * ema + BRIER_EMA * skill
        row["brier_skill_ema"] = state["brier_ema"]
        if it >= BRIER_WARMUP and state["brier_ema"] is not None and state["brier_ema"] <= 0:
            alarms.append("brier_skill_nonpositive")
        row["alarms"] = alarms

        state["iteration"] = it + 1
        if state["iteration"] % args.snapshot_every == 0:
            snap = path("pool", f"snap-{state['iteration']:06d}.bin")
            save_weights(net, snap)
            state["pool"] = (state["pool"] + [snap])[-args.pool_max:]
            row["tier2"] = probe(args, snap, path(f"probe-{state['iteration']:06d}"))
        row["wall_s"] = time.time() - started
        with open(path("metrics.jsonl"), "a") as handle:
            handle.write(json.dumps(row) + "\n")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict()}, path("ckpt.pt"))
        with open(path("state.json"), "w") as handle:
            json.dump(state, handle)
        print(f"it {it} games {row['games']} rec {row['recorded']} kl {row['kl']:.4f} "
              f"ent {row['entropy']:.3f} bs {row['brier_skill']:.3f} auc {row['auc']:.3f} "
              f"ev {row['explained_variance']:.3f} capped {row['capped_rate']:.3f} "
              f"act {row['act_s']:.1f}s learn {row['learn_s']:.1f}s alarms {alarms}"
              + (f" | vs_random {row['tier2']['vs_random']:.3f}" if "tier2" in row else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
