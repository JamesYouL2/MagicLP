"""E11: a Deep v20 clone on the encoder-v2 engine, then long PPO read through rolling soups.

The newest Deep (deep-format-v20) needs the main-branch engine (sim-engine-v211) and its
`mlp-enc-v2` actor, which refuses every earlier MLP checkpoint; old weights are not
relabeled (README). So E11 starts again from imitation, then trains long:

1. **Clone.** `bc.py` imitates deep-format-v20 for 100k games on E9's `pool-all` trophy
   decks at E5's 4x width, then DAgger rounds of 100k games (the previous net plays,
   Deep labels, a fresh net trains on every game so far). A round runs only while the
   last one beat the best before it by 0.01 against Deep (heldout-64, seeds 9001/9002),
   at most two rounds (the clone and one DAgger round), and only while C: keeps 30 GB free
   after it (a round writes about 27 GB of shards). The best round by that score is the PPO
   start. Deep v20 imitates at about 12 games/s, so a 100k-game round takes about 3 h; the
   cap was cut from three on 2026-11-08 because a DAgger round gained only ~0.01 in E4.
2. **Long PPO** (`long`): E7's refresh25 recipe on `pool-all` (E9), seeds 31 and 47, one
   continuous run per seed grown 2.5M recorded decisions per mark, with deep-format-v20 as
   the gauntlet partner. The run stops at a plateau, not a fixed mark: from mark 6 on, once
   four marks in a row (10M decisions per seed) fail to beat the best earlier mark's L_k vs
   Deep (pooled over both heldout seeds, the clone included) by 0.01, about 1.4 pooled
   standard errors. Mark 40 (100M per seed) is the ceiling. The best mark's L_k is the
   result: it is copied to `nets/best.bin` and also played against Deep on curated10 and
   against quick-blind-v10. At each mark each seed's SWA is the uniform
   average of its last four 25-update snapshots at or before the mark, and the read soup
   L_k averages the two seeds' SWAs (both branch from the one clone).
3. **Remix** (`remix`, off: REMIX = False since 2026-11-08). It doubled the PPO time, and
   DeepStruggle gave no reason to expect a gain. The code is kept for a later run.
   The constant-remix question. R_1 = L_1; for k >= 2 each seed trains
   2.5M decisions from R_{k-1} with a fresh optimizer (seed + 1000k) and R_k is the soup of
   those segments' SWAs. DeepStruggle never fed a soup back as training weights (its R44
   continued plain RL from a soup and drifted back; EMA training weights lost to SWA);
   this arm measures it here at equal decisions per seed.

Each mark plays L_k and R_k against deep-format-v20 on heldout-64 (seeds 770M/780M), each
seed's SWA alone against Deep (770M), both against the clone, R_k against L_k, and every
fourth mark both against Deep on curated10 (730M/740M).
1,000 mirrored deals per report. A run that stops on a health rule writes `failed.json`
and ends its arm; the other arm continues. Rerun the same command to resume: completed
rounds, runs, soups and reports are kept and checked.

    & C:/Users/simwork/work/venv/Scripts/python.exe -u C:/Users/simwork/work/e11/ppo_long.py --detach

Deploy beside `ppo.py` and `source/` (train, net, learn, shard, compatibility, health,
aux_heads, average, bc, card_features) with the actor built from main in `repo/`.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

DEEP = "deep-format-v20"
QUICK = "quick-blind-v10"
GAUNTLET = f"{DEEP}@format-pool-v1"
W4 = ["--emb", "64", "--obj", "128", "--trunk", "512", "--head", "256"]
CLONE_GAMES = 100_000
CLONE_ROUNDS = 2
CLONE_SEED = 101
CLONE_GAIN = 0.01
CLONE_SEEDS = (9001, 9002)
MIN_FREE_GB = 30
ROUND_GB = 30
SEEDS = (31, 47)
MARK = 2_500_000
MAX_MARKS = 40
PLATEAU_MIN = 6
PLATEAU_PATIENCE = 4
PLATEAU_GAIN = 0.01
SNAPSHOT_EVERY = 25
LATE = 4
ITERS = 20_000
REMIX = False
REMIX_SEED_STRIDE = 1000
HELDOUT = (770000000, 780000000)
CURATED = (730000000, 740000000)
CURATED_EVERY = 4
PAIRS = 1000
SOURCES = ("train", "net", "learn", "shard", "compatibility", "health", "aux_heads", "average", "bc",
           "card_features")


# ---- pure helpers (tested in test_ppo_long.py without torch) ----

def mark_iteration(recorded: list[int], mark: int) -> int | None:
    """The number of completed updates when the run first had `mark` recorded decisions."""
    total = 0
    for n, value in enumerate(recorded, start=1):
        total += value
        if total >= mark:
            return n
    return None


def swa_parts(snaps: list[Path], upto: int, count: int = LATE) -> list[Path]:
    """The last `count` snapshots saved after at most `upto` updates (snap-N is after N updates)."""
    eligible = sorted((p for p in snaps if int(p.stem.split("-")[-1]) <= upto),
                      key=lambda p: int(p.stem.split("-")[-1]))
    if len(eligible) < count:
        raise RuntimeError(f"only {len(eligible)} snapshots at or before update {upto}")
    return eligible[-count:]


def clone_continue(means: list[float]) -> bool:
    """Another DAgger round only while the last round beat every earlier one by CLONE_GAIN."""
    if not means:
        return True
    if len(means) >= CLONE_ROUNDS:
        return False
    return len(means) == 1 or means[-1] >= max(means[:-1]) + CLONE_GAIN


def clone_pick(means: list[float]) -> int:
    """The best round by mean score against Deep; the later round on a tie."""
    return max(range(len(means)), key=lambda k: (means[k], k))


def plateaued(scores: list[float]) -> bool:
    """scores[k] is L_k's pooled heldout score vs Deep (scores[0] the clone). True from mark
    PLATEAU_MIN on once none of the last PLATEAU_PATIENCE marks beat the best earlier mark by
    PLATEAU_GAIN."""
    if len(scores) - 1 < PLATEAU_MIN:
        return False
    return max(scores[-PLATEAU_PATIENCE:]) < max(scores[:-PLATEAU_PATIENCE]) + PLATEAU_GAIN


def best_mark(scores: list[float]) -> int | None:
    """The trained mark with the best score; the later mark on a tie. None before mark 1."""
    if len(scores) < 2:
        return None
    return max(range(1, len(scores)), key=lambda k: (scores[k], k))


def final_plan() -> list[dict]:
    """Extra reports for the picked mark's L soup."""
    return [{"a": "L", "b": "deep", "pod": "curated10", "seed": s} for s in CURATED] + [
        {"a": "L", "b": "quick", "pod": "heldout-64", "seed": HELDOUT[0]}]


def tag(k: int) -> str:
    return f"k{k:02d}"


def plan(k: int, remix: bool, long: bool) -> list[dict]:
    """Mark k's reports. Net names: init, deep, quick, L, R, S31, S47 (this mark's)."""
    def task(a, b, pod, seed):
        return {"a": a, "b": b, "pod": pod, "seed": seed}
    if k == 0:
        return [task("init", "deep", "heldout-64", HELDOUT[0]), task("init", "deep", "heldout-64", HELDOUT[1]),
                task("init", "quick", "heldout-64", HELDOUT[0])]
    out = []
    if long:
        out += [task("L", "deep", "heldout-64", s) for s in HELDOUT]
        out += [task(f"S{s}", "deep", "heldout-64", HELDOUT[0]) for s in SEEDS]
        out += [task("L", "init", "heldout-64", HELDOUT[0])]
    if remix and k >= 2:
        out += [task("R", "deep", "heldout-64", s) for s in HELDOUT]
        out += [task("R", "init", "heldout-64", HELDOUT[0])]
        if long:
            out += [task("R", "L", "heldout-64", HELDOUT[0])]
    if k % CURATED_EVERY == 0:
        for arm, on in (("L", long), ("R", remix and k >= 2)):
            if on:
                out += [task(arm, "deep", "curated10", s) for s in CURATED]
    return out


def report_name(k: int, t: dict) -> str:
    return f"m{k:02d}-{t['pod']}-{t['seed']}-{t['a']}-vs-{t['b']}"


def pooled(rows: list[dict]) -> dict | None:
    """Mean and standard error of independent reports (equal weight)."""
    if not rows:
        return None
    mean = sum(r["score"] for r in rows) / len(rows)
    se = math.sqrt(sum(r["paired_se"] ** 2 for r in rows)) / len(rows)
    return {"score": mean, "se": se, "reports": len(rows)}


def unhealthy(rows: list[dict]) -> dict | None:
    """Why ppo.py stopped a run on a health rule (last update skipped/invalid/KL spike), or None."""
    if not rows:
        return None
    last = rows[-1]
    reasons = [k for k in ("skipped", "invalid") if last.get(k)]
    reasons += ["kl_spike"] if "kl_spike" in last.get("alarms", []) else []
    if not reasons:
        return None
    return {"reasons": reasons, "iteration": last["iteration"], "skipped": last.get("skipped"),
            "invalid": last.get("invalid"), "kl": last.get("kl"),
            "recorded_decisions": sum(r.get("recorded", 0) for r in rows)}


# ---- effects ----

def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(train_dir: Path) -> list[dict]:
    path = train_dir / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def detach(root: Path) -> None:
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               *[a for a in sys.argv[1:] if a != "--detach"]]
    with (root / "e11.log").open("ab") as out, (root / "e11.err").open("ab") as err:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                creationflags=0x01000208)  # breakaway, detached, new process group
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.IsProcessInJob.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    in_job = ctypes.c_int()
    if not kernel.IsProcessInJob(ctypes.c_void_p(int(proc._handle)), None, ctypes.byref(in_job)) or in_job.value:
        proc.terminate()
        raise RuntimeError("Detached driver did not escape the SSH job")
    write_json(root / "launch.json", {"pid": proc.pid, "created_unix": time.time(), "command": command,
                                      "note": "No automatic restart after a crash or reboot"})
    print(f"detached pid {proc.pid}", flush=True)


def status(root: Path, state: str, **extra) -> None:
    write_json(root / "status.json", {"updated_unix": time.time(), "state": state, **extra})
    print(json.dumps({"state": state, **extra}), flush=True)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def bin_to_checkpoint(weights: Path, like: Path, out: Path, source: Path) -> None:
    """A `train.py --init` checkpoint for an averaged net: its tensors, the clone's sizes and
    encoder identity (the same actor wrote both, and MLPW3 carries encoder version 2)."""
    sys.path.insert(0, str(source))
    import torch
    from average import read_weights
    from net import MlpNet
    _, tensors = read_weights(weights)
    base = torch.load(like, map_location="cpu")
    state = {name: torch.from_numpy(array.copy()) for name, array in tensors}
    MlpNet(base["encoder"], **base["sizes"]).load_state_dict(state)  # strict: names and shapes
    tmp = out.with_suffix(".tmp")
    torch.save({"net": state, "sizes": base["sizes"], "encoder": base["encoder"]}, tmp)
    os.replace(tmp, out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--e9-decks", default="C:/Users/simwork/work/ppo-decks/decks")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--train", nargs=6, metavar=("RUN_DIR", "SEED", "BUDGET", "INIT_PT", "INIT_BIN", "GROW"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(args.root)
    if args.detach:
        detach(root)
        return 0
    repo, source = root / "repo", root / "source"
    actor_bin = repo / "target/release/examples/mlp_actor.exe"
    pack = repo / "etl/sim/sim_FRA.json.gz"
    curated = repo / "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
    decks = root / "decks"
    pods = {"heldout-64": decks / "heldout-64.json", "curated10": curated}
    table = root / "cardfeat.npz"
    flags = ["--ref-refresh", "25", "--decks", str(decks / "pool-all.json")]
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(root))
    import average  # noqa: E402
    import ppo  # noqa: E402

    if args.train:  # one run per child process: fresh `train` module state and CUDA context
        run_dir, seed, budget, init_pt, init_bin, grow = args.train
        ppo.main(Path(run_dir), base=root, source=source, seed=int(seed), decision_budget=int(budget),
                 iters=ITERS, snapshot_every=SNAPSHOT_EVERY, eval_limit=PAIRS, late_count=LATE, eval_seeds=(),
                 extra=flags, repo=repo, init=(init_pt, init_bin), card_features=table, gauntlet=GAUNTLET,
                 budget_may_grow=grow == "1")
        return 0

    # ---- prepare: decks, card table, frozen manifest ----
    decks.mkdir(exist_ok=True)
    for name in ("pool-all.json", "heldout-64.json"):
        if not (decks / name).exists():
            shutil.copy2(Path(args.e9_decks) / name, decks / name)
    if not table.exists():
        subprocess.run([sys.executable, str(source / "card_features.py"), "--pack", str(pack), "--out", str(table)],
                       check=True)
    probe = root / "encoder"
    subprocess.run([str(actor_bin), "encoder", "--pack", str(pack), "--decks", str(decks / "pool-all.json"),
                    "--out", str(probe)], check=True)
    encoder = json.loads(Path(str(probe) + ".json").read_text())["encoder"]
    import numpy as np  # noqa: E402
    rows = np.load(table)["table"].shape[0]
    if encoder.get("encoding") != "mlp-enc-v2" or rows != encoder["vocab"]:
        raise RuntimeError(f"actor encoder {encoder.get('encoding')} vocab {encoder.get('vocab')}, card table {rows} rows")
    inputs = {str(p): digest(p) for p in [actor_bin, pack, curated, table, *sorted(decks.glob("*.json"))]}
    sources = {p.name: digest(p) for p in [*(source / f"{m}.py" for m in SOURCES), root / "ppo.py",
                                           Path(__file__).resolve()]}
    frozen = {"deep": DEEP, "quick": QUICK, "gauntlet": GAUNTLET, "flags": flags, "w4": W4,
              "clone": {"games": CLONE_GAMES, "rounds": CLONE_ROUNDS, "seed": CLONE_SEED, "gain": CLONE_GAIN,
                        "eval_seeds": list(CLONE_SEEDS), "min_free_gb": MIN_FREE_GB, "round_gb": ROUND_GB},
              "seeds": list(SEEDS), "mark": MARK, "max_marks": MAX_MARKS,
              "plateau": {"min": PLATEAU_MIN, "patience": PLATEAU_PATIENCE, "gain": PLATEAU_GAIN}, "snapshot_every": SNAPSHOT_EVERY, "late": LATE,
              "iters": ITERS, "remix": REMIX, "remix_seed_stride": REMIX_SEED_STRIDE, "heldout": list(HELDOUT),
              "curated": list(CURATED), "curated_every": CURATED_EVERY, "pairs": PAIRS,
              "knowledge": "format-pool-v1", "encoder": encoder, "input_sha256": inputs, "source_sha256": sources}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen E11 configuration, inputs or source changed; use a new root")
    write_json(manifest, frozen)

    summary = {"clone": {}, "marks": {}, "failed": {}, "reports": {}}

    def evaluate(name: str, a: str, b: str, pod: Path, seed: int) -> dict:
        out = root / "evals" / name
        out.parent.mkdir(exist_ok=True)
        path = Path(str(out) + ".json")
        if not path.exists():
            started = time.time()
            subprocess.run([str(actor_bin), "eval", "--pack", str(pack), "--decks", str(pod), "--a", a, "--b", b,
                            "--knowledge", "format-pool-v1", "--workers", "8", "--pairs", str(PAIRS),
                            "--limit", str(PAIRS), "--seed", str(seed), "--out", str(out)], check=True)
            report = json.loads(path.read_text())
            report.setdefault("driver_wall_s", time.time() - started)
            write_json(path, report)
        report = json.loads(path.read_text())
        totals = report["totals"]
        if report["pairs"] != PAIRS or totals.get("games") != 2 * PAIRS or any(
                totals.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise RuntimeError(f"Invalid report {path}")
        row = {"a": a, "b": b, "pod": pod.name, "seed": seed, "score": report["score"],
               "paired_se": report["paired_se"], "capped": totals.get("capped", 0),
               "wall_s": report.get("driver_wall_s")}
        summary["reports"][name] = row
        return row

    # ---- 1. clone ----
    clone_dir = root / "clone"
    clone_dir.mkdir(exist_ok=True)
    means: list[float] = []
    data_dirs: list[str] = []
    while clone_continue(means):
        k = len(means)
        work = clone_dir / f"r{k}"
        if not (work / "bc-ep6.bin").exists():
            if k and free_gb(root) < MIN_FREE_GB + ROUND_GB:
                summary["clone"]["stopped"] = f"C: has {free_gb(root):.0f} GB free before round {k}"
                break
            status(root, "cloning", round=k)
            started = time.time()
            command = [sys.executable, "-u", str(source / "bc.py"), "--actor", str(actor_bin), "--pack", str(pack),
                       "--decks", str(decks / "pool-all.json"), "--work", str(work), "--teacher", DEEP,
                       "--games", str(CLONE_GAMES), "--per-shard", "500", "--epochs", "6",
                       "--seed", str(CLONE_SEED + k), "--card-features", str(table), "--delta-decay", "1.0",
                       "--device", "cuda", "--workers", "12", "--threads", "4", *W4]
            if k:
                command += ["--student", str(clone_dir / f"r{k - 1}" / "bc-ep6.bin"), "--beta", "0",
                            "--extra-data", ",".join(data_dirs)]
            subprocess.run(command, check=True)
            write_json(work / "timing.json", {"driver_wall_s": time.time() - started})
        data_dirs.append(str(work / "data"))
        scores = [evaluate(f"clone-r{k}-deep-{s}", f"mlp:{work / 'bc-ep6.bin'}", DEEP, pods["heldout-64"], s)
                  for s in CLONE_SEEDS]
        means.append(sum(r["score"] for r in scores) / len(scores))
        summary["clone"][f"r{k}"] = {"mean_vs_deep": means[-1], "free_gb_after": free_gb(root)}
        write_json(root / "summary.json", summary)
    best = clone_pick(means)
    summary["clone"]["picked"] = f"r{best}"
    init_pt, init_bin = clone_dir / f"r{best}" / "bc.pt", clone_dir / f"r{best}" / "bc-ep6.bin"
    nets_dir = root / "nets"
    nets_dir.mkdir(exist_ok=True)

    # ---- 2/3. long PPO and remix, mark by mark ----
    def train(run_dir: Path, seed: int, budget: int, init: tuple[Path, Path], grow: bool) -> Path | None:
        if (run_dir / "failed.json").exists():
            return None
        done = run_dir / "summary.json"
        if not (done.exists() and json.loads(done.read_text()).get("decision_target", 0) >= budget):
            status(root, "training", run=str(run_dir), seed=seed, budget=budget)
            started = time.time()
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(root),
                       "--train", str(run_dir), str(seed), str(budget), str(init[0]), str(init[1]),
                       "1" if grow else "0"]
            code = subprocess.run(command).returncode
            if code:
                why = unhealthy(metrics(run_dir / "train"))
                if why is None:
                    raise subprocess.CalledProcessError(code, command)
                write_json(run_dir / "failed.json", why)
                return None
            with open(run_dir / "timing.jsonl", "a") as handle:
                handle.write(json.dumps({"budget": budget, "driver_wall_s": time.time() - started}) + "\n")
        return run_dir / "train"

    def swa(train_dir: Path, budget: int, out: Path) -> Path:
        if not out.exists():
            upto = mark_iteration([r["recorded"] for r in ppo.completed_metrics(train_dir)], budget)
            if upto is None:
                raise RuntimeError(f"{train_dir} never reached {budget} decisions")
            parts = swa_parts(list((train_dir / "pool").glob("snap-*.bin")), upto)
            soup(parts, out)
        return out

    def soup(parts: list[Path], out: Path) -> Path:
        if not out.exists():
            header, mean = average.average(parts)
            tmp = out.with_suffix(".tmp")
            average.write_weights(tmp, header, mean)
            os.replace(tmp, out)
            write_json(out.with_suffix(".json"), {"inputs": [{"path": str(p), "sha256": digest(p)} for p in parts],
                                                  "output_sha256": digest(out)})
        return out

    def checkpoint(weights: Path) -> Path:
        out = weights.with_suffix(".pt")
        if not out.exists():
            bin_to_checkpoint(weights, init_pt, out, source)
        return out

    def failed(arm: str, run_dir: Path) -> None:
        summary["failed"][arm] = {"run": str(run_dir), **json.loads((run_dir / "failed.json").read_text())}

    long_on, remix_on = True, REMIX
    scores: list[float] = []
    for k in range(0, MAX_MARKS + 1):
        nets = {"init": f"mlp:{init_bin}", "deep": DEEP, "quick": QUICK}
        if k >= 1 and long_on:
            for seed in SEEDS:
                run = root / "long" / f"seed-{seed}"
                trained = train(run, seed, k * MARK, (init_pt, init_bin), True)
                if trained is None:
                    failed("long", run)
                    long_on = False
                    break
                nets[f"S{seed}"] = f"mlp:{swa(trained, k * MARK, nets_dir / f'long-s{seed}-{tag(k)}.bin')}"
            if long_on:
                nets["L"] = f"mlp:{soup([Path(nets[f'S{s}'][4:]) for s in SEEDS], nets_dir / f'L-{tag(k)}.bin')}"
        if k == 1 and long_on and remix_on:
            r1 = nets_dir / f"R-{tag(1)}.bin"
            if not r1.exists():
                shutil.copy2(nets_dir / f"L-{tag(1)}.bin", r1)
        elif k == 1:
            remix_on = False  # R_1 is L_1
        if k >= 2 and remix_on:
            start = nets_dir / f"R-{tag(k - 1)}.bin"
            parts = []
            for seed in SEEDS:
                run = root / "remix" / tag(k) / f"seed-{seed}"
                trained = train(run, seed + REMIX_SEED_STRIDE * k, MARK, (checkpoint(start), start), False)
                if trained is None:
                    failed("remix", run)
                    remix_on = False
                    break
                parts.append(swa(trained, MARK, nets_dir / f"remix-s{seed}-{tag(k)}.bin"))
            if remix_on:
                nets["R"] = f"mlp:{soup(parts, nets_dir / f'R-{tag(k)}.bin')}"
        if not (long_on or remix_on):
            break
        tasks = plan(k, remix_on, long_on)
        for n, task in enumerate(tasks):
            name = report_name(k, task)
            status(root, "evaluating", mark=k, done=n, total=len(tasks), report=name)
            evaluate(name, nets[task["a"]], nets[task["b"]], pods[task["pod"]], task["seed"])
        row = {"decisions_per_seed": k * MARK}
        for arm in ("L", "R", "init") if k else ("init",):
            got = [summary["reports"][report_name(k, t)] for t in tasks
                   if t["a"] == arm and t["b"] == "deep" and t["pod"] == "heldout-64"]
            if got:
                row[f"{arm}_vs_deep"] = pooled(got)
        for t in tasks:
            row[f"{t['a']}_vs_{t['b']}_{t['pod']}_{t['seed']}"] = summary["reports"][report_name(k, t)]["score"]
        summary["marks"][tag(k)] = row
        mine = row.get("L_vs_deep") if k else row.get("init_vs_deep")
        if mine is None:
            break  # the long arm stopped on a health rule
        scores.append(mine["score"])
        if plateaued(scores):
            summary["stopped"] = {"mark": k, "reason": "plateau", "scores": scores}
        elif k == MAX_MARKS:
            summary["stopped"] = {"mark": k, "reason": "ceiling", "scores": scores}
        write_json(root / "summary.json", summary)
        write_result(root, summary)
        if "stopped" in summary:
            break
    best = best_mark(scores)
    if best is not None:
        soup_bin = nets_dir / f"L-{tag(best)}.bin"
        shutil.copy2(soup_bin, nets_dir / "best.bin")
        picked = {"mark": best, "decisions_per_seed": best * MARK, "net": str(nets_dir / "best.bin"),
                  "sha256": digest(soup_bin), "L_vs_deep": summary["marks"][tag(best)]["L_vs_deep"]}
        nets = {"L": f"mlp:{soup_bin}", "deep": DEEP, "quick": QUICK}
        tasks = final_plan()
        for n, task in enumerate(tasks):
            name = report_name(best, task)
            status(root, "evaluating best", mark=best, done=n, total=len(tasks), report=name)
            evaluate(name, nets[task["a"]], nets[task["b"]], pods[task["pod"]], task["seed"])
        picked["curated10_vs_deep"] = pooled([summary["reports"][report_name(best, t)] for t in tasks[:2]])
        picked["vs_quick"] = summary["reports"][report_name(best, tasks[2])]["score"]
        summary["picked"] = picked
        write_json(root / "summary.json", summary)
        write_result(root, summary)
    status(root, "complete", failed=summary["failed"], marks=len(summary["marks"]),
           stopped=summary.get("stopped"), picked=summary.get("picked", {}).get("mark"))
    return 0


def write_result(root: Path, summary: dict) -> None:
    lines = ["# E11: Deep v20 clone, long PPO, rolling soup" + (" vs remix" if REMIX else ""), "",
             f"Clone rounds: {json.dumps(summary['clone'])}", "",
             "| mark | decisions/seed | L vs Deep |" + (" R vs Deep | R vs L |" if REMIX else "")
             + " L vs init |" + (" R vs init |" if REMIX else "") + " S31 / S47 vs Deep |",
             "|---|---|---|" + ("---|---|" if REMIX else "") + "---|" + ("---|" if REMIX else "") + "---|"]
    fmt = lambda p: f"{p['score']:.3f} ± {p['se']:.3f}" if p else ""  # noqa: E731
    num = lambda v: f"{v:.3f}" if v is not None else ""  # noqa: E731
    for key, row in summary["marks"].items():
        k = int(key[1:])
        get = lambda a, b: row.get(f"{a}_vs_{b}_heldout-64_{HELDOUT[0]}")  # noqa: E731
        seeds = " / ".join(num(get(f"S{s}", "deep")) for s in SEEDS) if k else ""
        cells = [str(k), f"{row['decisions_per_seed']:,}",
                 fmt(row.get("L_vs_deep") or (row.get("init_vs_deep") if not k else None))]
        if REMIX:
            cells += [fmt(row.get("R_vs_deep")), num(get("R", "L"))]
        cells += [num(get("L", "init"))]
        if REMIX:
            cells += [num(get("R", "init"))]
        lines.append("| " + " | ".join(cells + [seeds]) + " |")
    if summary["failed"]:
        lines += ["", f"Stopped arms: {json.dumps(summary['failed'])}"]
    if "stopped" in summary:
        lines += ["", f"Stopped after mark {summary['stopped']['mark']} ({summary['stopped']['reason']})."]
    if "picked" in summary:
        p = summary["picked"]
        lines += ["", f"Best: mark {p['mark']} ({p['decisions_per_seed']:,} decisions per seed), "
                      f"L vs Deep {fmt(p['L_vs_deep'])}, curated10 vs Deep {fmt(p.get('curated10_vs_deep'))}, "
                      f"vs quick {num(p.get('vs_quick'))}; saved as nets/best.bin."]
    lines += ["", "Heldout-64, 1,000 mirrored deals per report; vs Deep pools seeds 770M and 780M. Mark 0 is the clone."]
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
