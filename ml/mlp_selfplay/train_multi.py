"""PPO self-play across several card sets with one feature-only card embedding (E38).

train.py trains on one pack, and its card embedding keeps a per-card delta. This loop trains one net on
several packs at once, and a card's embedding is only W . features (no delta), so a card from a set the net
never trained on gets its row the same way a trained card does. The sets' feature tables are stacked into
one global table; each set's card ids are shifted into it when its shard is read, so the network and the
PPO update are unchanged. Each update plays `--games` games split over the sets (in proportion to
`--shares`), each set with its own pack, decks and a weight file folded from the global net for that pack.

    python train_multi.py --actor BIN --work DIR --init init.pt \\
        --set FRA=PACK:DECKS --set HOB=PACK:DECKS ... --eval-decks FRA_EVAL [--features v1|ops|v2] [--ops-from PACKS]

The first --set is the home set: probes run on it, `--init` must be for its pack, and its encoder identity
(with the global row count as vocab) is the checkpoint's. `--features ops` adds one column per DeckLogic
operation name found in `--ops-from` packs (default: the --set packs) to card_features.py's columns; those
columns start at weight 0, so the start is MagicLP's function exactly. `--features v2` adds mechanics.py's
concept columns (every mechanic of every card mapped through mechanics.json), also starting at weight 0.

Writes, per snapshot, pool/snap-NNNNNN-<SET>.bin for every set, plus `w.npz` (W and the column names), from
which `fold.py`-style tables for any other pack follow: rows = features(pack) . W.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import gzip
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import card_features  # noqa: E402
import mechanics  # noqa: E402
import health  # noqa: E402
import train  # noqa: E402
from compatibility import hide, hide_weights, require_checkpoint, widen_start  # noqa: E402
from learn import Config, adapt_lr, describe, keep_freed_memory, update  # noqa: E402
from net import MlpNet, save_weights  # noqa: E402
from refresh import refit, thin  # noqa: E402
from shard import Batch, read  # noqa: E402


class FeatureEmbedding(torch.nn.Module):
    """A card's embedding as a linear map of its static features, nothing per card."""

    def __init__(self, table: np.ndarray, width: int):
        super().__init__()
        self.register_buffer("table", torch.as_tensor(table, dtype=torch.float32))
        self.proj = torch.nn.Linear(table.shape[1], width, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # One product per card, not per occurrence: a batch names the same few thousand cards many times.
        return self.proj(self.table)[idx]


def pack_ops(pack: dict) -> set:
    names: set = set()
    for card in pack["cards"] + [t["def"] for t in pack["tokens"]]:
        for ability in card.get("abilities", []):
            ops: list = []
            card_features.ops_of(ability.get("ops", []), ops)
            names |= {op["op"] for op in ops}
    return names


def feature_table(pack: dict, ops: list[str], v2: bool = False) -> np.ndarray:
    """card_features.py's full-column table, plus a count column per name in `ops` (none for v1), plus with `v2`
    mechanics.py's concept columns. v2 refuses a pack that uses a name mechanics.json does not map."""
    table, _, _ = card_features.build(pack)
    if v2:
        mech, _, missing = mechanics.build(pack)
        if missing:
            raise SystemExit(f"{pack.get('set_code')}: {len(missing)} names mechanics.json does not map "
                             f"(python mechanics.py check), e.g. {sorted(missing)[:3]}")
        table = np.concatenate([table, mech], axis=1)
    if not ops:
        return table
    index = {name: i for i, name in enumerate(ops)}
    extra = np.zeros((table.shape[0], len(ops)), dtype=np.float32)
    rows = [None] + sorted(pack["cards"], key=lambda c: c["grp_id"]) + [t["def"] for t in pack["tokens"]]
    for r, card in enumerate(rows[1:], start=1):
        for ability in card.get("abilities", []):
            found: list = []
            card_features.ops_of(ability.get("ops", []), found)
            for op in found:
                if op["op"] in index:
                    extra[r, index[op["op"]]] += 1
    return np.concatenate([table, extra], axis=1)


def concat(batches: list[Batch]) -> Batch:
    """One batch from several, with every index shifted to the joined arrays."""
    games, game, dec, obj, act, obj_dec, act_dec, obj_offset = [], [], [], [], [], [], [], []
    n_games = n_dec = n_obj = 0
    for b in batches:
        games.append(b.games)
        game.append(b.game + n_games)
        dec.append(b.dec)
        obj.append(b.obj)
        act.append(b.act)
        obj_dec.append(b.obj_dec + n_dec)
        act_dec.append(b.act_dec + n_dec)
        obj_offset.append(b.obj_offset + n_obj)
        n_games, n_dec, n_obj = n_games + len(b.games), n_dec + len(b.dec), n_obj + len(b.obj)
    return Batch(*(np.concatenate(x) for x in (games, game, dec, obj, act, obj_dec, act_dec, obj_offset)))


def shifted(batch: Batch, offset: int) -> Batch:
    """`batch` with its card ids moved into the global table (0, "no card", stays 0)."""
    obj, act = batch.obj.copy(), batch.act.copy()
    obj["vocab"] = np.where(obj["vocab"] != 0, obj["vocab"] + offset, 0)
    act["card"] = np.where(act["card"] != 0, act["card"] + offset, 0)
    return Batch(batch.games, batch.game, batch.dec, obj, act, batch.obj_dec, batch.act_dec, batch.obj_offset)


HANG_SHIFT, HANG_TRIES = 1_000_000_000, 3
REFRESH_IDS = 500_000_000  # a refresh's game ids start here, above any update's and below the replayed ones


def refresh_first(it: int, every: int, games: int) -> int:
    """The first game id of the refresh before update `it`: counted in refreshes, as update numbers run to tens of thousands."""
    first = REFRESH_IDS + it // every * games
    if first + games > HANG_SHIFT:
        raise SystemExit("the refresh's game ids would run into the replayed games'")
    return first


def fold(net: MlpNet, enc: dict, lo: int, hi: int, path: str) -> None:
    """Write the plain net one pack plays with: its rows lo..hi of the global table as the embedding."""
    out = MlpNet(enc, **net.sizes)
    state = {k: v for k, v in net.state_dict().items() if not k.startswith("emb.")}
    with torch.no_grad():
        state["emb.weight"] = net.emb(torch.arange(lo, hi, device=net.emb.table.device)).cpu()
    out.load_state_dict({k: v.cpu() for k, v in state.items()})
    save_weights(out, path)


def run_actor(args, mode: str, pack: str, decks: str, *rest: str, timeout: float | None = None) -> dict:
    out = rest[rest.index("--out") + 1]
    subprocess.run([args.actor, mode, "--pack", pack, "--decks", decks, "--workers", str(args.workers), *rest], check=True,
                   timeout=timeout)
    with open(out + ".json") as handle:
        return json.load(handle)


def selfplay(args, pack: str, decks: str, first: int, rest: list[str]) -> tuple[dict, int]:
    """One set's self-play games. Some engine states never return (E44: SOS's instant-or-sorcery-only mana), so with
    --actor-timeout a call that runs too long is killed and the same games are played again on other deals (game ids
    moved by HANG_SHIFT), at most HANG_TRIES times. Returns the report and how many calls were killed."""
    for hung in range(HANG_TRIES):
        try:
            return run_actor(args, "selfplay", pack, decks, *rest, "--first-id", str(first + hung * HANG_SHIFT),
                             timeout=args.actor_timeout or None), hung
        except subprocess.TimeoutExpired:
            print(f"selfplay on {pack} (first id {first + hung * HANG_SHIFT}) ran past {args.actor_timeout}s; "
                  "killed, playing other deals", flush=True)
    raise SystemExit(f"selfplay on {pack} hung {HANG_TRIES} times in a row")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--actor", "--work", "--init", "--eval-decks"):
        parser.add_argument(name, required=True)
    parser.add_argument("--set", action="append", required=True, help="NAME=PACK:DECKS; the first is the home set")
    parser.add_argument("--shares", default="", help="comma-separated game shares per set (default equal)")
    parser.add_argument("--features", choices=("v1", "ops", "v2"), default="v1")
    parser.add_argument("--ops-from", default="", help="comma-separated packs whose operation names become columns")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--max-seconds", type=float, default=0,
                        help="stop once the updates of this --work took this long in all, restarts included (0: no limit)")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--snapshot-every", type=int, default=25)
    parser.add_argument("--pool-max", type=int, default=20)
    parser.add_argument("--pool-frac", type=float, default=0.4)
    parser.add_argument("--probe-pairs", type=int, default=200)
    parser.add_argument("--gauntlet", default="")
    parser.add_argument("--gauntlet-frac", type=float, default=0.3)
    parser.add_argument("--gauntlet-beaten", type=float, default=0.55)
    parser.add_argument("--gauntlet-floor", type=float, default=0.2)
    parser.add_argument("--gauntlet-min", type=int, default=300)
    parser.add_argument("--gauntlet-window", type=int, default=1000)
    parser.add_argument("--parallel-sets", action="store_true",
                        help="run the sets' self-play calls at the same time (same games, less waiting on slow ones)")
    parser.add_argument("--actor-timeout", type=float, default=0,
                        help="seconds before a self-play call counts as hung and is replayed on other deals (0: never)")
    parser.add_argument("--refresh-every", type=int, default=0,
                        help="retrain the value on fresh games before every this many updates (refresh.py; 0: never)")
    parser.add_argument("--refresh-games", type=int, default=14000, help="games of a refresh, over all the sets")
    parser.add_argument("--refresh-keep", type=int, default=8, help="decisions it keeps of each seat in each game")
    parser.add_argument("--refresh-epochs", type=int, default=1)
    parser.add_argument("--refresh-lr", type=float, default=1e-4)
    parser.add_argument("--hide-blocks", type=int, choices=(0, 1), default=0,
                        help="1: zero the block results (v4) in the net and in what it learns from, so it plays without them (E65's control)")
    parser.add_argument("--hide-mana", type=int, choices=(0, 1), default=0, help="1: the same for the mana columns (v5; E66's control)")
    for field, default in vars(Config()).items():
        parser.add_argument(f"--{field.replace('_', '-')}", type=type(default), default=default)
    args = parser.parse_args()
    cfg = Config(**{f: getattr(args, f) for f in vars(Config())})
    hidden = [x for x in ("blocks", "mana") if getattr(args, f"hide_{x}")]
    load = (lambda paths, enc: hide(read(paths, enc), hidden)) if hidden else read
    torch.set_num_threads(args.threads)
    path = lambda *p: os.path.join(args.work, *p)  # noqa: E731
    os.makedirs(path("pool"), exist_ok=True)

    sets = []
    for spec in args.set:
        name, rest = spec.split("=", 1)
        pack, decks = rest.split(":", 1)
        sets.append({"name": name, "pack": pack, "decks": decks})
    shares = [float(x) for x in args.shares.split(",")] if args.shares else [1.0] * len(sets)
    if len(shares) != len(sets):
        raise SystemExit("--shares needs one share per --set")
    counts = [int(args.games * s / sum(shares)) for s in shares]
    counts[0] += args.games - sum(counts)

    packs = {}
    for s in sets:
        with gzip.open(s["pack"]) as handle:
            packs[s["name"]] = json.load(handle)
    ops: list[str] = []
    if args.features == "ops":
        sources = args.ops_from.split(",") if args.ops_from else [s["pack"] for s in sets]
        names: set = set()
        for p in sources:
            with gzip.open(p) as handle:
                names |= pack_ops(json.load(handle))
        ops = sorted(names)
    columns = card_features.columns() + (mechanics.columns() if args.features == "v2" else []) + [f"op:{o}" for o in ops]
    offset = 0
    tables = []
    for s in sets:
        enc_report = run_actor(args, "encoder", s["pack"], s["decks"], "--out", path(f"encoder-{s['name']}"))
        s["enc"] = enc_report["encoder"]
        table = feature_table(packs[s["name"]], ops, v2=args.features == "v2")
        if table.shape[0] != s["enc"]["vocab"]:
            raise SystemExit(f"{s['name']}: {table.shape[0]} feature rows, encoder vocab {s['enc']['vocab']}")
        s["lo"], s["hi"] = offset, offset + table.shape[0]
        offset += table.shape[0]
        tables.append(table)
    table = np.concatenate(tables).astype(np.float32)
    home = sets[0]
    enc = {**home["enc"], "vocab": int(table.shape[0])}

    torch.manual_seed(args.seed)
    keep_freed_memory()
    if os.path.exists(path("ckpt.pt")):
        ckpt = require_checkpoint(torch.load(path("ckpt.pt"), map_location="cpu"), enc)
        arch = ckpt["sizes"]
    else:
        ckpt = None
        init = widen_start(torch.load(args.init, map_location="cpu"), home["enc"])
        arch = init.get("sizes", {})
    net = MlpNet(enc, **arch)
    net.emb = FeatureEmbedding(table, arch["emb"])
    if ckpt is None:
        # The home pack's rows of the init net, fitted by least squares from v1's columns; added columns start at 0.
        state = {k: v for k, v in init["net"].items() if not k.startswith("emb.")}
        weight = init["net"]["emb.weight"].double().numpy()
        v1 = len(card_features.columns())
        w = np.zeros((table.shape[1], weight.shape[1]))
        w[:v1] = np.linalg.lstsq(tables[0][:, :v1].astype(np.float64), weight, rcond=None)[0]
        state["emb.proj.weight"] = torch.as_tensor(w.T, dtype=torch.float32)
        state["emb.table"] = torch.as_tensor(table)
        net.load_state_dict(state)
    ref = copy.deepcopy(net).eval().requires_grad_(False) if cfg.eta > 0 else None
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    state = {"iteration": 0, "pool": [], "kl": [], "brier_ema": None, "config": vars(cfg), "init": args.init,
             "sets": [{k: s[k] for k in ("name", "pack", "decks", "lo", "hi")} for s in sets], "counts": counts,
             "features": args.features, "columns": len(columns)}
    if ckpt is not None:
        with open(path("state.json")) as handle:
            state = json.load(handle)
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
        if ref is not None:
            ref.load_state_dict(ckpt["ref"])
    for m in filter(None, (net, ref)):
        hide_weights(m, hidden)
    gauntlet = state.setdefault("gauntlet", {"results": {}, "beaten": {}})
    partners = [p for p in args.gauntlet.split(",") if p]
    probe_args = SimpleNamespace(actor=args.actor, pack=home["pack"], workers=args.workers, eval_decks=args.eval_decks,
                                 probe_pairs=args.probe_pairs)

    def save_w() -> None:
        np.savez(path("w.npz"), w=net.emb.proj.weight.detach().cpu().numpy().T, columns=np.array(columns))

    def refresh(it: int) -> dict:
        """Play `refresh_games` games of the current net against itself and retrain its value on them."""
        started, rng, kept, faults = time.time(), np.random.default_rng((args.seed, it)), [], 0
        rounds = -(-args.refresh_games // args.games)
        base = refresh_first(it, args.refresh_every, rounds * args.games)
        for s in sets:
            fold(net, s["enc"], s["lo"], s["hi"], path(f"latest-{s['name']}.bin"))
        for k in range(rounds):  # an update's worth at a time, so that whole games are never all in memory
            jobs, first = [], base + k * args.games
            for s, n in zip(sets, counts):
                if n:
                    shard = path(f"shard-refresh-{s['name']}")
                    jobs.append((s, shard, first, ["--net", path(f"latest-{s['name']}.bin"), "--pool", "", "--pool-frac", "0",
                                                   "--games", str(n), "--seed", str(args.seed), "--out", shard]))
                    first += n
            with ThreadPoolExecutor(max_workers=len(jobs) if args.parallel_sets else 1) as pool:
                played = [r["totals"] for r, _ in pool.map(lambda j: selfplay(args, j[0]["pack"], j[0]["decks"], j[2], j[3]), jobs)]
            faults += sum(t["invalid"] + t["errors"] + t["internal"] for t in played)
            for s, shard, _, _ in jobs:
                kept.append(thin(shifted(load([shard + ".bin"], s["enc"]), s["lo"]), args.refresh_keep, rng))
                os.remove(shard + ".bin")
        act_s = time.time() - started
        report = refit(net, concat(kept), lr=args.refresh_lr, epochs=args.refresh_epochs, minibatch=cfg.minibatch,
                       seed=args.seed * 100_003 + it)
        return {**report, "invalid": faults, "act_s": act_s, "learn_s": time.time() - started - act_s}

    while state["iteration"] < args.iters and not (args.max_seconds and state.get("seconds", 0) >= args.max_seconds):
        it = state["iteration"]
        started = time.time()
        standing = train.gauntlet_scores(gauntlet, partners, args)
        refreshed = refresh(it) if args.refresh_every and it % args.refresh_every == 0 else None
        batches, totals, hung = [], [], {}
        jobs, first = [], it * args.games
        for s, n in zip(sets, counts):
            if n == 0:
                continue
            latest = path(f"latest-{s['name']}.bin")
            fold(net, s["enc"], s["lo"], s["hi"], latest)
            shard = path(f"shard-{it}-{s['name']}")
            jobs.append((s, shard, first, [
                "--net", latest, "--pool", ",".join(f"{p}-{s['name']}.bin" for p in state["pool"]),
                "--pool-frac", str(args.pool_frac),
                *(["--gauntlet", ",".join(partners),
                   "--gauntlet-p", ",".join(f"{standing[p]['p']:.6f}" for p in partners)] if partners else []),
                "--games", str(n), "--seed", str(args.seed), "--out", shard]))
            first += n
        act_started = time.time()
        # Each game's deal and seats follow from its id, so playing the sets side by side plays the same games.
        with ThreadPoolExecutor(max_workers=len(jobs) if args.parallel_sets else 1) as pool:
            played_all = list(pool.map(lambda j: selfplay(args, j[0]["pack"], j[0]["decks"], j[2], j[3]), jobs))
        act_s = time.time() - act_started
        for (s, shard, _, _), (played, killed) in zip(jobs, played_all):
            hung[s["name"]] = killed
            totals.append(played["totals"])
            batches.append(shifted(load([shard + ".bin"], s["enc"]), s["lo"]))
            os.remove(shard + ".bin")
        batch = concat(batches)
        changes = train.record_gauntlet(gauntlet, partners, batch.games, args, it)
        decisions = sum(t["decisions"] for t in totals)
        games = sum(t["games"] for t in totals)
        row = {"iteration": it, "act_s": act_s, **describe(batch),
               "decisions_per_game": decisions / max(games, 1),
               "forced_share": sum(t["forced"] for t in totals) / max(decisions, 1),
               "invalid": sum(t["invalid"] + t["errors"] + t["internal"] for t in totals),
               "per_set": {s["name"]: {"games": t["games"], "first_wins": t["first_wins"], "capped": t["capped"]}
                           for s, t in zip([s for s, n in zip(sets, counts) if n], totals)},
               "faults": {s["name"]: {k: t[k] for k in ("invalid", "errors", "internal") if t[k]} for s, t in
                          zip([s for s, n in zip(sets, counts) if n], totals) if t["invalid"] + t["errors"] + t["internal"]},
               "hung": {k: v for k, v in hung.items() if v},
               "pool": len(state["pool"]), "gauntlet": standing, "gauntlet_changes": changes}
        if refreshed:
            row["refresh"] = refreshed
            row["invalid"] += refreshed["invalid"]
        learn_started = time.time()
        row["lr"] = opt.param_groups[0]["lr"]
        row.update(update(net, opt, batch, cfg, ref, seed=args.seed * 100_003 + it))
        row["learn_s"] = time.time() - learn_started
        for group in opt.param_groups:
            group["lr"] = adapt_lr(group["lr"], row["kl"], cfg)
        if not all(bool(torch.isfinite(p).all()) for p in net.parameters()) or row["kl"] != row["kl"]:
            raise SystemExit(f"iteration {it}: the update left non-finite weights or KL; stopping before it snapshots")
        alarms = []
        if row["invalid"]:
            alarms.append("invalid_action")
        if row["skipped"] or (refreshed and refreshed["skipped"]):
            alarms.append("nonfinite_step")
        if len(state["kl"]) >= 5 and row["kl"] >= 10 * max(float(np.median(state["kl"])), train.KL_FLOOR):
            alarms.append("kl_spike")
        state["kl"].append(row["kl"])
        skill = row["brier_skill"]
        if skill == skill:
            ema = state["brier_ema"]
            state["brier_ema"] = skill if ema is None else (1 - train.BRIER_EMA) * ema + train.BRIER_EMA * skill
        health_alarms, row["health"] = health.check(state.setdefault("health", health.new_state()), row, it)
        row["alarms"] = alarms + health_alarms

        state["iteration"] = it + 1
        if ref is not None and cfg.ref_refresh > 0 and state["iteration"] % cfg.ref_refresh == 0:
            ref.load_state_dict(net.state_dict())
            row["ref_refreshed"] = True
        if state["iteration"] % args.snapshot_every == 0:
            snap = path("pool", f"snap-{state['iteration']:06d}")
            for s in sets:
                fold(net, s["enc"], s["lo"], s["hi"], f"{snap}-{s['name']}.bin")
            np.savez(f"{snap}-w.npz", w=net.emb.proj.weight.detach().cpu().numpy().T, columns=np.array(columns))
            state["pool"] = (state["pool"] + [snap])[-args.pool_max:]
            row["tier2"] = train.probe(probe_args, f"{snap}-{home['name']}.bin", path(f"probe-{state['iteration']:06d}"))
        row["wall_s"] = time.time() - started
        state["seconds"] = state.get("seconds", 0) + row["wall_s"]
        with open(path("metrics.jsonl"), "a") as handle:
            handle.write(json.dumps(row) + "\n")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sizes": net.sizes, "encoder": enc,
                    **({"ref": ref.state_dict()} if ref is not None else {})}, path("ckpt.pt"))
        save_w()
        with open(path("state.json"), "w") as handle:
            json.dump(state, handle)
        shown = " ".join(f"{p.split('@')[0]} {g['score']:.3f} w{g['weight']:.2f}" for p, g in row["gauntlet"].items())
        print(f"it {it} games {row['games']} rec {row['recorded']} kl {row['kl']:.4f} lr {row['lr']:.1e} "
              f"ent {row['entropy']:.3f} ev {row['explained_variance']:.3f} act {act_s:.1f}s learn {row['learn_s']:.1f}s "
              f"alarms {row['alarms']}" + (f" | gauntlet {shown}" if shown else "")
              + (f" | vs_random {row['tier2']['vs_random']:.3f}" if "tier2" in row else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
