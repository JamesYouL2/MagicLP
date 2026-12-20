"""The self-play loop: act, learn, snapshot, probe. Resumable from `--work`.

With `--kl-target` > 0 the learning rate adapts after every update (the
adaptive-KL PPO rule in `learn.adapt_lr`); the optimizer checkpoint carries
it across a resume.

Each iteration the Rust actor plays `--games` games with the latest net (one
seat drawn from the last `--pool-max` snapshots with probability
`--pool-frac`), the learner takes one PPO/NashPG update over that shard, and
the shard is deleted. Every `--snapshot-every` iterations the net joins the
pool, a greedy match against random-v1 on the held-out pod reports the
tier 2 probes (and the tier 1 sanity score), and a greedy match against
`--rate-vs` (default quick-blind-v10) tracks the tier 3 rating.

`--gauntlet` adds fixed partners (comma-separated bots `SPEC[@KNOWLEDGE]`,
or frozen nets `mlp:WEIGHTS` that play their top move, as in eval) that
stay for the whole run, weighted by how hard they still are (prioritized
fictitious self-play): partner k seats in a game, instead of a pool snapshot
or the learner itself, with probability `--gauntlet-frac` * w_k / K, where
w_k = min(1, 4 (1 - p_k)^2) and p_k is the learner's score over its last
`--gauntlet-window` training games, shrunk toward 0.5 by 20 pseudo-games. A
partner whose lower bound (score - 2 SE, at least `--gauntlet-min` games)
reaches `--gauntlet-beaten` is beaten and seats at the floor weight
`--gauntlet-floor`; if the bound falls back below, its weight returns. A
partner is never removed: a removed one is forgotten (the drop-out version
of this rule cost 0.03 against quick-blind-v10). The learner's training moves
are sampled, not greedy, so the bound is a conservative read.

`--teach K:W:H:Z:G` (E33) puts search inside the loop: each recorded learner seat is,
with probability `--teach-frac`, a teaching seat that runs msearch on the decisions
its gate lets through but plays its own sampled move, so the shard stays on-policy.
Its searches become targets for learn.py's `--search-coef` term (`--search-tau`).

`--init` starts a fresh run from a checkpoint's net (the behaviour-cloning
warm start, `bc.py`), with that checkpoint's layer sizes; a resume ignores it.
Without `--init`, `--emb/--obj/--trunk/--head/--depth` set the sizes. With
`--eta` > 0 the loss adds eta * KL(pi || pi_init) toward that frozen `--init`
net (NashPG's magnet, here an anchor to the imitation policy); `--ref-refresh N`
replaces that reference with the current net every N updates, NashPG's own
schedule, and `--uniform-coef` adds the zero-avoiding KL(uniform || pi).
`--opponents A.bin,B.bin` seats those fixed nets where pool snapshots would sit (with
`--pool-frac 1` every game is the learner against one of them: an exploiter run; the
actor samples pool seats at temperature 1, so the fixed nets play sampled, not greedy).
`--aux-kind` / `--aux-hand` / `--aux-card` train the opponent next-action kind, hand
and next-action card heads of `aux_heads.py` on the trunk; they live in `ckpt.pt`, not in weight files. `--card-features
NPZ` trains the embedding as `W . features + delta_card` (`bc.py`), with
decoupled weight decay `--delta-decay` on the deltas; an `--init` net's plain
table is refit to that form by least squares, so it starts as the same function.
Weight files and snapshots are always the plain net.

Tier 1, every iteration, to `metrics.jsonl`: alarms (no pool, pool stuck at 1
for 100 iterations, KL >= 10x the run's median, smoothed brier skill <= 0,
any invalid action, any skipped non-finite step, and `health.py`'s
collapse and entropy alarms against the run's own early baseline); non-finite
weights or KL after an update stop the run before anything is saved; and the
descriptive numbers (entropy, clip fraction, advantage std, AUC, explained
variance, capped rate, decisions per game). The health alarms never stop a run.

    python train.py --actor BIN --pack P --decks a.json,b.json --eval-decks pod.json --work DIR
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time

import numpy as np
from compatibility import require_checkpoint
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import health  # noqa: E402
from aux_heads import AuxHeads  # noqa: E402
from learn import Config, adapt_lr, describe, search_rows, search_targets, update  # noqa: E402
from net import CardEmbedding, MlpNet, plain, save_weights, sizes, split  # noqa: E402
from shard import read  # noqa: E402

KL_FLOOR = 1e-3
BRIER_WARMUP = 20
BRIER_EMA = 0.1


HANG_SHIFT, HANG_TRIES = 1_000_000_000, 3  # train_multi.py's


def actor(args, mode: str, *rest: str, decks: str, timeout: float | None = None) -> dict:
    out = rest[rest.index("--out") + 1]
    subprocess.run([args.actor, mode, "--pack", args.pack, "--decks", decks,
                    "--workers", str(args.workers), *rest], check=True, timeout=timeout)
    with open(out + ".json") as handle:
        return json.load(handle)


def selfplay(args, first: int, *rest: str) -> tuple[dict, int]:
    """One update's self-play games. With --actor-timeout, a call that runs too long (a game the engine stalls in)
    is killed and replayed on other deals (game ids moved by HANG_SHIFT), at most HANG_TRIES times, as in
    train_multi.py. Returns the report and how many calls were killed."""
    for hung in range(HANG_TRIES):
        try:
            return actor(args, "selfplay", *rest, "--first-id", str(first + hung * HANG_SHIFT), decks=args.decks,
                         timeout=args.actor_timeout or None), hung
        except subprocess.TimeoutExpired:
            print(f"selfplay (first id {first + hung * HANG_SHIFT}) ran past {args.actor_timeout}s; killed, "
                  "playing other deals", flush=True)
    raise SystemExit(f"selfplay hung {HANG_TRIES} times in a row")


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


def rate(args, weights: str, out: str) -> dict:
    """Greedy snapshot vs the tier 3 panel opponent: a tracker, not the verdict
    (that is the block of late snapshots over about 1,000 pairs, two seeds)."""
    report = actor(args, "eval", "--a", f"mlp:{weights}", "--b", args.rate_vs,
                   "--knowledge", "format-pool-v1", "--pairs", "1000", "--limit", str(args.rate_pairs),
                   "--seed", "424243", "--out", out, decks=args.eval_decks)
    return {"vs": args.rate_vs, "score": report["score"], "se": report["paired_se"], "pairs": report["pairs"],
            "capped_rate": report["totals"]["capped"] / max(report["totals"]["games"], 1),
            "invalid": report["totals"]["invalid"]}


PRIOR_GAMES = 20


def gauntlet_scores(gauntlet: dict, partners: list, args) -> dict:
    """Each partner's windowed learner score, its bound, weight and per-game seating probability."""
    out = {}
    for p in partners:
        r = np.asarray(gauntlet["results"].get(p, []), dtype=np.float64)
        n = len(r)
        score = float(r.mean()) if n else float("nan")
        lb = score - 2 * float(r.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        shrunk = (r.sum() + 0.5 * PRIOR_GAMES) / (n + PRIOR_GAMES)
        beaten = p in gauntlet["beaten"]
        weight = args.gauntlet_floor if beaten else max(args.gauntlet_floor, min(1.0, 4 * (1 - shrunk) ** 2))
        out[p] = {"n": n, "score": score, "lb": lb, "beaten": beaten, "weight": weight,
                  "p": args.gauntlet_frac * weight / len(partners)}
    return out


def record_gauntlet(gauntlet: dict, partners: list, games, args, it: int) -> list:
    """Append this shard's gauntlet results (opponent -2 - k is `partners[k]`) and update who is beaten."""
    for g in games[games["opponent"] <= -2]:
        p = partners[-2 - int(g["opponent"])]
        seat = 0 if g["mask"] & 1 else 1
        kept = gauntlet["results"].setdefault(p, [])
        kept.append(float(g["reward"][seat]))
        del kept[: -args.gauntlet_window]
    changes = []
    for p, score in gauntlet_scores(gauntlet, partners, args).items():
        beaten = score["n"] >= args.gauntlet_min and score["lb"] >= args.gauntlet_beaten
        if beaten and p not in gauntlet["beaten"]:
            gauntlet["beaten"][p] = {"iteration": it, "n": score["n"], "score": score["score"], "lb": score["lb"]}
            changes.append(f"beaten {p}")
        elif not beaten and p in gauntlet["beaten"]:
            del gauntlet["beaten"][p]
            changes.append(f"hard again {p}")
    return changes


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
    parser.add_argument("--opponents", default="", help="fixed MLP weight files seated in place of the snapshot pool "
                        "(an exploiter); snapshots are still saved")
    parser.add_argument("--probe-pairs", type=int, default=200)
    parser.add_argument("--rate-vs", default="quick-blind-v10", help="tier 3 tracker opponent; '' turns it off")
    parser.add_argument("--rate-pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gauntlet", default="", help="fixed partners SPEC[@KNOWLEDGE] or mlp:WEIGHTS,..., weighted by how hard they are")
    parser.add_argument("--gauntlet-frac", type=float, default=0.3, help="gauntlet share of games while every partner is hard")
    parser.add_argument("--gauntlet-beaten", type=float, default=0.55, help="score - 2 SE at which a partner is beaten")
    parser.add_argument("--gauntlet-floor", type=float, default=0.2, help="a beaten partner's weight (1 = hard)")
    parser.add_argument("--gauntlet-min", type=int, default=300, help="training games against a partner before it can count as beaten")
    parser.add_argument("--gauntlet-window", type=int, default=1000, help="recent games a partner's score is kept over")
    parser.add_argument("--teach", default="", help="E33: K:W:H:Z:G; recorded learner seats run this search on the "
                        "decisions it gates, play on, and log targets for --search-coef")
    parser.add_argument("--teach-frac", type=float, default=1.0, help="chance a recorded learner seat teaches, per game")
    parser.add_argument("--init", default="", help="a fresh run starts from this checkpoint's net (bc.py's bc.pt)")
    parser.add_argument("--card-features", default="", help="card_features.py table: embedding = W . features + delta")
    parser.add_argument("--delta-decay", type=float, default=0.1)
    for key, value in sizes().items():
        parser.add_argument(f"--{key}", type=int, default=value, help="layer size of a run without --init")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--actor-timeout", type=float, default=0,
                        help="seconds before a self-play call counts as hung and is replayed on other deals (0: never)")
    parser.add_argument("--device", default="cpu", help="torch device for the learner (cuda on a GPU box)")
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
    # The architecture comes from the checkpoint (a resume's own, else --init's); older ones are the default net.
    source = path("ckpt.pt") if os.path.exists(path("ckpt.pt")) else args.init
    arch = require_checkpoint(torch.load(source, map_location="cpu"), enc).get("sizes", {}) if source else {k: getattr(args, k) for k in sizes()}
    net = MlpNet(enc, **arch)
    ref = None  # the frozen --init net that eta > 0 pulls toward
    if args.init:
        net.load_state_dict(require_checkpoint(torch.load(args.init, map_location="cpu"), enc)["net"])
        if cfg.eta > 0:
            ref = MlpNet(enc, **arch)
            ref.load_state_dict(net.state_dict())
            ref.to(args.device).eval().requires_grad_(False)
    elif cfg.eta > 0:
        raise SystemExit("--eta > 0 needs --init: the KL anchor is the initial net")
    if args.card_features:
        table = np.load(args.card_features)["table"]
        net = split(net, table) if args.init else net
        if not isinstance(net.emb, CardEmbedding):
            net.emb = CardEmbedding(table, arch["emb"])
    net.to(args.device)
    if cfg.ref_refresh > 0:
        if ref is None:
            raise SystemExit("--ref-refresh needs --eta > 0 and --init")
        # The refreshed reference is a copy of the trained net, card-feature embedding included.
        ref = copy.deepcopy(net).eval().requires_grad_(False)
    heads = None
    if cfg.aux_kind > 0 or cfg.aux_hand > 0 or cfg.aux_card > 0:
        heads = AuxHeads(arch["trunk"], arch["head"], enc["n_kinds"], enc["vocab"],
                         cards=cfg.aux_card > 0).to(args.device)
    extra = list(heads.parameters()) if heads is not None else []
    if args.card_features:
        delta = [net.emb.delta.weight]
        rest = [p for p in net.parameters() if p is not net.emb.delta.weight] + extra
        opt = torch.optim.AdamW([{"params": rest, "weight_decay": 0.0},
                                 {"params": delta, "weight_decay": args.delta_decay}], lr=cfg.lr)
    else:
        opt = torch.optim.Adam([*net.parameters(), *extra], lr=cfg.lr)
    state = {"iteration": 0, "pool": [], "kl": [], "brier_ema": None, "pool_one_since": None,
             "config": vars(cfg), "init": args.init, "card_features": args.card_features, "encoder": enc["encoding"], "pack_checksum": enc_report["pack_checksum"]}
    if os.path.exists(path("state.json")):
        with open(path("state.json")) as handle:
            state = json.load(handle)
        ckpt = require_checkpoint(torch.load(path("ckpt.pt"), map_location=args.device), enc)
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
        if cfg.ref_refresh > 0:
            ref.load_state_dict(ckpt["ref"])
        if heads is not None:
            heads.load_state_dict(ckpt["aux"])
    gauntlet = state.setdefault("gauntlet", {"results": {}})
    gauntlet.setdefault("beaten", {})  # a drop-out-era state's "dropped" is ignored
    partners = [p for p in args.gauntlet.split(",") if p]

    while state["iteration"] < args.iters:
        it = state["iteration"]
        started = time.time()
        save_weights(plain(net), path("latest.bin"))
        shard = path(f"shard-{it}")
        standing = gauntlet_scores(gauntlet, partners, args)
        played, hung = selfplay(args, it * args.games, "--net", path("latest.bin"),
                       "--pool", args.opponents or ",".join(state["pool"]), "--pool-frac", str(args.pool_frac),
                       *(["--gauntlet", ",".join(partners),
                          "--gauntlet-p", ",".join(f"{standing[p]['p']:.6f}" for p in partners)] if partners else []),
                       *(["--teach", args.teach, "--teach-frac", str(args.teach_frac)] if args.teach else []),
                       "--games", str(args.games), "--seed", str(args.seed),
                       "--out", shard)
        batch = read([shard + ".bin"], enc)
        search = search_targets(batch, search_rows(batch, shard + ".search.jsonl"), cfg.search_tau) if args.teach else None
        totals = played["totals"]
        changes = record_gauntlet(gauntlet, partners, batch.games, args, it)
        row = {"iteration": it, "act_s": played["wall_s"], "hung": hung, **describe(batch),
               "decisions_per_game": totals["decisions"] / max(totals["games"], 1),
               "forced_share": totals["forced"] / max(totals["decisions"], 1),
               "invalid": totals["invalid"] + totals["errors"] + totals["internal"],
               "pool": len(state["pool"]), "gauntlet": standing, "gauntlet_changes": changes}
        learn_started = time.time()
        row["lr"] = opt.param_groups[0]["lr"]
        row.update(update(net, opt, batch, cfg, ref, seed=args.seed * 100_003 + it, heads=heads, search=search))
        if args.teach:
            search_totals = totals.get("search", {})
            row["teach"] = {k: search_totals.get(k, 0) for k in ("searched", "switched", "refused", "ns")}
        row["learn_s"] = time.time() - learn_started
        for group in opt.param_groups:
            group["lr"] = adapt_lr(group["lr"], row["kl"], cfg)
        os.remove(shard + ".bin")
        if args.teach:
            os.remove(shard + ".search.jsonl")

        alarms = []
        if row["invalid"]:
            alarms.append("invalid_action")
        if row["skipped"]:
            alarms.append("nonfinite_step")
        if not all(bool(torch.isfinite(p).all()) for p in net.parameters()) or row["kl"] != row["kl"]:
            raise SystemExit(f"iteration {it}: the update left non-finite weights or KL; stopping before it snapshots")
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
        health_alarms, row["health"] = health.check(state.setdefault("health", health.new_state()), row, it)
        alarms += health_alarms
        row["alarms"] = alarms

        state["iteration"] = it + 1
        if cfg.ref_refresh > 0 and state["iteration"] % cfg.ref_refresh == 0:
            ref.load_state_dict(net.state_dict())
            row["ref_refreshed"] = True
        if state["iteration"] % args.snapshot_every == 0:
            snap = path("pool", f"snap-{state['iteration']:06d}.bin")
            save_weights(plain(net), snap)
            state["pool"] = (state["pool"] + [snap])[-args.pool_max:]
            row["tier2"] = probe(args, snap, path(f"probe-{state['iteration']:06d}"))
            if args.rate_vs:
                row["tier3"] = rate(args, snap, path(f"rate-{state['iteration']:06d}"))
        row["wall_s"] = time.time() - started
        with open(path("metrics.jsonl"), "a") as handle:
            handle.write(json.dumps(row) + "\n")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sizes": net.sizes, "encoder": enc,
                    **({"ref": ref.state_dict()} if cfg.ref_refresh > 0 else {}),
                    **({"aux": heads.state_dict()} if heads is not None else {})}, path("ckpt.pt"))
        with open(path("state.json"), "w") as handle:
            json.dump(state, handle)
        shown = " ".join(f"{p.split('@')[0]} {g['score']:.3f} w{g['weight']:.2f}" for p, g in row["gauntlet"].items())
        print(f"it {it} games {row['games']} rec {row['recorded']} kl {row['kl']:.4f} "
              f"lr {row['lr']:.1e} ent {row['entropy']:.3f} bs {row['brier_skill']:.3f} auc {row['auc']:.3f} "
              f"ev {row['explained_variance']:.3f} capped {row['capped_rate']:.3f} "
              f"act {row['act_s']:.1f}s learn {row['learn_s']:.1f}s alarms {alarms}"
              + (f" | gauntlet {shown}" if shown else "")
              + (f" CHANGED {changes}" if changes else "")
              + (f" | vs_random {row['tier2']['vs_random']:.3f}" if "tier2" in row else "")
              + (f" vs {args.rate_vs} {row['tier3']['score']:.3f}±{row['tier3']['se']:.3f}" if "tier3" in row else ""),
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
