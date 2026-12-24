"""Where a six-set training update spends its time, and what makes it faster.

    python speed.py act   --config CFG.json --out OUT.jsonl [--updates 6] [--variants now,w3,...]
    python speed.py learn --config CFG.json --out OUT.jsonl --ckpt E46/ckpt.pt [--threads 16,8,4] [--repeat 3]

`act` times the self-play half of an update exactly as train_multi.py --parallel-sets runs it. Every variant
plays the same updates, and the variants take turns inside each update so a slow spell on the machine hits all of
them. A variant that plays the same games must write the same shards (`digest`, sorted by game id), or it fails.
`busy` is the actors' CPU seconds over wall seconds times the machine's logical CPUs.

`learn` times learn.update on one real batch, from the same weights every time, with the card embedding worked out
per occurrence (`each`, as E44 and E46 did) and once per card (`once`, train_multi.py's now; the same function).

CFG: {"actor": BIN, "actors": {NAME: BIN}, "cpus": 16, "seed": N, "partner": SPEC, "pool": 20,
      "sets": {SET: {"pack": P, "decks": D, "net": W}}}. The net also stands in for all of the snapshot pool, so
loading costs what it does in training.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import shard  # noqa: E402

# workers: threads per set's process. games: per set per update. partner: share of games against Deep.
# only: one set alone. serial: sets one after another.
NOW = {"workers": 16, "games": 20, "partner": 0.3, "pool": 0.4, "serial": False, "only": None, "actor": None}
VARIANTS = {
    "now": {},
    "w8": {"workers": 8},
    "w4": {"workers": 4},
    "w3": {"workers": 3},
    "serial": {"serial": True},
    "nodeep": {"partner": 0.0},
    "g40": {"games": 40},
    "g80": {"games": 80},
}


def shard_digest(path: Path, enc: dict) -> str:
    """The shard's content whatever order its games finished in."""
    found = sorted(shard.blocks(path.read_bytes(), enc), key=lambda b: int(b[0]["game"]))
    h = hashlib.sha256()
    for block in found:
        for part in block:
            h.update(part.tobytes())
    return h.hexdigest()


def variant(name: str, cfg: dict) -> dict:
    if name in VARIANTS:
        return {**NOW, **VARIANTS[name]}
    if name in cfg["sets"]:
        return {**NOW, "only": name}
    if name in cfg.get("actors", {}):
        return {**NOW, "actor": name}
    raise SystemExit(f"unknown variant {name}")


def play(cfg: dict, v: dict, update: int, work: Path, encs: dict) -> dict:
    names = [v["only"]] if v["only"] else list(cfg["sets"])
    actor = cfg["actors"][v["actor"]] if v["actor"] else cfg["actor"]

    def one(name: str) -> float:
        s, out = cfg["sets"][name], work / name
        first = 1_000_000 * list(cfg["sets"]).index(name) + update * v["games"]
        cmd = [actor, "selfplay", "--pack", s["pack"], "--decks", s["decks"], "--workers", str(v["workers"]),
               "--net", s["net"], "--pool", ",".join([s["net"]] * cfg["pool"]), "--pool-frac", str(v["pool"]),
               "--games", str(v["games"]), "--seed", str(cfg["seed"]), "--first-id", str(first), "--out", str(out)]
        if v["partner"]:
            cmd += ["--gauntlet", cfg["partner"], "--gauntlet-p", str(v["partner"])]
        at = time.time()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=900)
        return time.time() - at

    before, started = resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    with ThreadPoolExecutor(max_workers=1 if v["serial"] else len(names)) as pool:
        walls = list(pool.map(one, names))
    wall, after = time.time() - started, resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    totals = {n: json.loads((work / f"{n}.json").read_text())["totals"] for n in names}
    digest = {n: shard_digest(work / f"{n}.bin", encs[n]) for n in names}
    rows = {n: sum(int(b[0]["ndec"]) for b in shard.blocks((work / f"{n}.bin").read_bytes(), encs[n])) for n in names}
    return {"wall_s": wall, "cpu_s": cpu, "busy": cpu / wall / cfg["cpus"], "set_s": dict(zip(names, walls)),
            "recorded": sum(rows.values()), "games": v["games"] * len(names),
            "errors": sum(t["errors"] + t["invalid"] + t["internal"] for t in totals.values()),
            "game_ms": {n: t["game_ms"] for n, t in totals.items() if "game_ms" in t}, "digest": digest}


def encoders(cfg: dict, work: Path) -> dict:
    encs = {}
    for name, s in cfg["sets"].items():
        subprocess.run([cfg["actor"], "encoder", "--pack", s["pack"], "--decks", s["decks"], "--workers", "1",
                        "--out", str(work / f"enc-{name}")], check=True, stdout=subprocess.DEVNULL)
        encs[name] = json.loads((work / f"enc-{name}.json").read_text())["encoder"]
    return encs


def same_games(a: dict, b: dict) -> bool:
    keys = ("games", "partner", "pool")
    return all(a[k] == b[k] for k in keys)


def act(args, cfg: dict) -> None:
    names = args.variants.split(",")
    with tempfile.TemporaryDirectory() as tmp, open(args.out, "a") as log:
        work = Path(tmp)
        encs = encoders(cfg, work)
        rows: dict[str, list] = {n: [] for n in names}
        for u in range(args.first, args.first + args.updates):
            seen: dict = {}
            turn = u % len(names)
            for name in names[turn:] + names[:turn]:
                v = variant(name, cfg)
                row = play(cfg, v, u, work, encs)
                for s, d in row["digest"].items():
                    key = (s, v["games"], v["partner"], v["pool"])
                    if seen.setdefault(key, d) != d:
                        raise SystemExit(f"{name} played update {u} of {s} differently")
                rows[name].append(row)
                log.write(json.dumps({"variant": name, "update": u, **row}) + "\n")
                log.flush()
        print(f"{'variant':10} {'wall s':>7} {'median':>7} {'cpu s':>7} {'busy':>5} {'dec/h (M)':>9}")
        for name, got in rows.items():
            wall, cpu = sum(r["wall_s"] for r in got), sum(r["cpu_s"] for r in got)
            print(f"{name:10} {wall / len(got):7.1f} {statistics.median(r['wall_s'] for r in got):7.1f} "
                  f"{cpu / len(got):7.1f} {cpu / wall / cfg['cpus']:5.2f} "
                  f"{sum(r['recorded'] for r in got) / wall * 3600 / 1e6:9.2f}  errors {sum(r['errors'] for r in got)}")


def host_probe(cpus: int) -> float:
    """Seconds for one fixed loop on every logical CPU at once: how much of the machine this guest is getting now."""
    at = time.time()
    for p in [subprocess.Popen([sys.executable, "-c", "sum(i * i for i in range(6_000_000))"]) for _ in range(cpus)]:
        p.wait()
    return time.time() - at


def learn_bench(args, cfg: dict) -> None:
    import numpy as np
    import torch
    import learn
    import train_multi
    from net import MlpNet

    class Each(train_multi.FeatureEmbedding):
        def forward(self, idx):
            return self.proj(self.table[idx])

    recipe = learn.Config(lam=0.9, lr_max=1e-4, eta=0.1, kl_target=0.01, kl_stop=0, ref_refresh=25)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        encs = encoders(cfg, work)
        tables, batches, lo = [], [], 0
        play(cfg, dict(NOW), 0, work, encs)
        for name, s in cfg["sets"].items():
            with gzip.open(s["pack"]) as handle:
                tables.append(train_multi.feature_table(json.load(handle), [], v2=args.features == "v2"))
            batches.append(train_multi.shifted(shard.read([str(work / f"{name}.bin")], encs[name]), lo))
            lo += len(tables[-1])
    table = np.concatenate(tables).astype(np.float32)
    batch = train_multi.concat(batches)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    enc = {**next(iter(encs.values())), "vocab": len(table)}
    base = MlpNet(enc, **ckpt["sizes"])
    base.emb = train_multi.FeatureEmbedding(table, ckpt["sizes"]["emb"])
    base.load_state_dict({**ckpt["net"], "emb.table": torch.as_tensor(table)})
    with open(args.out, "a") as log:
        for r in range(args.repeat):
            order = [(int(x), e) for x in args.threads.split(",") for e in args.emb.split(",")]
            random.shuffle(order)
            for threads, emb in order:
                host = host_probe(cfg["cpus"])
                torch.set_num_threads(threads)
                net = copy.deepcopy(base)
                if emb == "each":
                    net.emb.__class__ = Each
                ref = copy.deepcopy(net).eval().requires_grad_(False)
                opt = torch.optim.Adam(net.parameters(), lr=1e-4)
                at = time.time()
                got = learn.update(net, opt, batch, recipe, ref, seed=1)
                row = {"learn_threads": threads, "emb": emb, "wait": os.environ.get("OMP_WAIT_POLICY", ""), "host_s": host, "repeat": r, "s": time.time() - at, "decisions": len(batch.dec),
                       "objects": len(batch.obj), "kl": got["kl"], "explained_variance": got["explained_variance"]}
                log.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("act", "learn"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--updates", type=int, default=6)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--variants", default="now")
    parser.add_argument("--ckpt")
    parser.add_argument("--features", default="v2")
    parser.add_argument("--threads", default="16,8,4")
    parser.add_argument("--emb", default="each,once")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    (act if args.mode == "act" else learn_bench)(args, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
