"""E9: train on a wider FRA trophy deck pool, judged on a held-out pod.

Every MLP run so far (E5's imitation data, E7, E8) trained on the same 96
trophy decks (`fra-pod-96.json`), and E7's gain was smaller on curated10 than on
training32 (a pod-96 subset). E9 trains E7's winning configuration, the KL
reference refreshed every 25 updates, from frozen E5 r4, to the same 5M
recorded decisions at training seeds 31 and 47, changing only the deck pool:

* `pool1000`: pod-96 plus 904 more trophy decks;
* `poolall`: pod-96 plus every trophy deck BOT-94 does not reserve for pods.

E7's `refresh25` runs (pod-96 only) are reused read-only as the baseline. The
pools and `heldout-64.json` (64 reserved trophy decks no run has trained on)
come from `trophy_pools.py`; see its docstring. Like E8, E9 imports E7's
deployed `ppo.py` and `source/` and refuses to start unless that code, the
actor, the pack and E7's pods hash as E7's manifest records them.

Reports, 1,000 mirrored deals each, per training seed: each new final against
Deep18, quick10 and the same-seed E7 refresh25 final (primary) on six blocks
(E7's curated10 and training32 blocks, plus heldout-64 at evaluation seeds
770M/780M), and E7 refresh25 against Deep18 and quick10 on the two heldout-64
blocks. heldout-64 is the comparison that matters; training32 favours the
baseline, which trained on nothing else.

Deploy as C:/Users/simwork/work/ppo-decks/{ppo_decks.py, decks/*.json}.
`--wait-for` holds the queue until that status file reads "complete" (E8), so
the two never share the box's 12 agreed threads. Rerun the same command to
resume; `--detach` escapes the Windows SSH job.

    & C:/Users/simwork/work/venv/Scripts/python.exe -u C:/Users/simwork/work/ppo-decks/ppo_decks.py --detach --wait-for C:/Users/simwork/work/ppo-refresh/status.json
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ARMS = {"pool1000": "pool-1000.json", "poolall": "pool-all.json"}
REFRESH = ["--ref-refresh", "25"]
BASELINE = ("e7-refresh25", "refresh25")
SEEDS = (31, 47)
BUDGET = 5_000_000
SNAPSHOT_EVERY = 25
LATE = 4
E7_BLOCKS = (("curated10", 730000000), ("curated10", 740000000),
             ("training32", 750000000), ("training32", 760000000))
HELDOUT_BLOCKS = (("heldout-64", 770000000), ("heldout-64", 780000000))
ANCHORS = {"deep18": "deep-format-v18", "quick10": "quick-blind-v10"}
E7_DRIVER = "ppo_arms.py"
# Deployed ppo.py revisions that differ from the one E7 froze only in self-play
# fault handling, mapped to the E7 hash they stand in for. 1254c8df also replays
# an update whose shard has an engine internal error (E9 pool1000 s31 stopped
# on one at update 619) and resumes runs frozen under 10a992af. 45a3095e was
# deployed for one failed resume on 2026-11-07 and froze E9's manifest.
PPO_REVISIONS = {"1254c8df9f6908709b59e69a253f79231307719456a7b8254a00d5a31f28c40e":
                 "10a992af505873253f8e43f4fd180a3ec075c61c026c3e4740085a62231dfaf7",
                 "45a3095e5e3749bb2504bfb882e62797a62d787c7a4ec18a21acfc65aaecb57f":
                 "10a992af505873253f8e43f4fd180a3ec075c61c026c3e4740085a62231dfaf7"}
# Earlier E9 drivers whose saved manifest may be resumed (they differ only in
# failure handling).
PRIOR_DRIVERS = {"8b041dde9f9d5b082eb20dd21dcfbfa6970c7d449f66bcdd0bcafccb1b055cb4",
                 "c1e13a058763958aab65810e20e8ae4cf2fe9e95b610191c6c2ccf3b23c13d5b"}


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def detach(root: Path) -> None:
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               *[a for a in sys.argv[1:] if a != "--detach"]]
    with (root / "decks.log").open("ab") as out, (root / "decks.err").open("ab") as err:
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


def extra_flags(arm: str, decks: Path) -> list[str]:
    # train.py's argparse keeps the last --decks, overriding ppo.py's pod-96.
    return [*REFRESH, "--decks", str(decks / ARMS[arm])]


def unhealthy(train_dir: Path) -> dict | None:
    """Why ppo.py stopped a run on a health rule (a skipped non-finite step, an
    invalid action or a KL spike in its last update), or None."""
    path = train_dir / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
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


def plan() -> list[dict]:
    """Every report, in run order: all of seed 31's, then seed 47's."""
    out = []
    for seed in SEEDS:
        for pod, eval_seed in (*HELDOUT_BLOCKS, *E7_BLOCKS):
            for arm in ARMS:
                for b in [*ANCHORS, BASELINE[0]]:
                    out.append({"seed": seed, "pod": pod, "eval_seed": eval_seed, "a": arm, "b": b})
            if (pod, eval_seed) in HELDOUT_BLOCKS:  # E7 already measured the baseline on its own blocks
                for b in ANCHORS:
                    out.append({"seed": seed, "pod": pod, "eval_seed": eval_seed, "a": BASELINE[0], "b": b})
    return out


def name(task: dict) -> str:
    return f"s{task['seed']}-{task['pod']}-{task['eval_seed']}-{task['a']}-vs-{task['b']}"


def check_against_e7(e7_manifest: dict, inputs: dict, sources: dict) -> None:
    """Refuse unless E9 runs E7's exact binary, pack, pods, training code and budget."""
    for path, sha in inputs.items():
        if e7_manifest["input_sha256"].get(path) != sha:
            raise RuntimeError(f"{path} differs from E7's frozen input")
    sources = {k: PPO_REVISIONS.get(v, v) if k == "ppo.py" else v for k, v in sources.items()}
    if sources != {k: v for k, v in e7_manifest["source_sha256"].items() if k != E7_DRIVER}:
        raise RuntimeError("E7's training source changed since its manifest was frozen")
    ours = {"budget": BUDGET, "snapshot_every": SNAPSHOT_EVERY, "late": LATE, "anchors": ANCHORS,
            "pairs": 1000, "limit": 1000, "workers": 8, "knowledge": "format-pool-v1", "seeds": list(SEEDS),
            "blocks": [list(b) for b in E7_BLOCKS]}
    for key, value in ours.items():
        if e7_manifest[key] != value:
            raise RuntimeError(f"E9 {key} differs from E7")
    if e7_manifest["arms"].get(BASELINE[1]) != REFRESH:
        raise RuntimeError("E7's baseline arm is not refresh-every-25 alone")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--base", default="C:/Users/simwork/work")
    parser.add_argument("--pods", default="C:/Users/simwork/work/attention-e6-evaluation")
    parser.add_argument("--e7", default="C:/Users/simwork/work/ppo-arms")
    parser.add_argument("--wait-for", default="", help="status.json to hold on until it reads complete")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--train", nargs=2, metavar=("ARM", "SEED"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, base, pods, e7 = Path(args.root), Path(args.base), Path(args.pods), Path(args.e7)
    decks = root / "decks"
    if args.detach:
        detach(root)
        return 0
    source = e7 / "source"
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(e7))
    import ppo  # noqa: E402

    if args.train:  # one run per child process: fresh `train` module state and CUDA context
        arm, seed = args.train[0], int(args.train[1])
        ppo.main(root / arm / f"seed-{seed}", base=base, source=source, seed=seed, decision_budget=BUDGET,
                 iters=2000, snapshot_every=SNAPSHOT_EVERY, eval_limit=1000, late_count=LATE,
                 eval_seeds=(), extra=extra_flags(arm, decks))
        return 0

    while args.wait_for and json.loads(Path(args.wait_for).read_text()).get("state") != "complete":
        status(root, "waiting", on=args.wait_for)
        time.sleep(120)

    actor_bin = base / "DeckLogic/target/release/examples/mlp_actor.exe"
    pack = base / "DeckLogic/etl/sim/sim_FRA.json.gz"
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    inputs = {str(p): digest(p) for p in [actor_bin, pack, pods / "curated10.json", pods / "training32.json"]}
    sources = {p.name: digest(p) for p in sorted([*source.glob("*.py"), e7 / "ppo.py"])}
    check_against_e7(json.loads((e7 / "manifest.json").read_text()), inputs, sources)
    pod_path = lambda pod: decks / f"{pod}.json" if pod == "heldout-64" else pods / f"{pod}.json"  # noqa: E731
    baseline = {seed: e7 / BASELINE[1] / f"seed-{seed}" / "train" / "final.bin" for seed in SEEDS}
    frozen = {"arms": {a: extra_flags(a, decks) for a in ARMS}, "baseline": list(BASELINE),
              "seeds": list(SEEDS), "budget": BUDGET, "snapshot_every": SNAPSHOT_EVERY, "late": LATE,
              "blocks": [list(b) for b in (*HELDOUT_BLOCKS, *E7_BLOCKS)], "anchors": ANCHORS,
              "pairs": 1000, "limit": 1000, "workers": 8, "knowledge": "format-pool-v1",
              "input_sha256": inputs, "source_sha256": sources,
              "decks_sha256": {p.name: digest(p) for p in sorted(decks.glob("*.json"))},
              "driver_sha256": digest(Path(__file__).resolve()),
              "baseline_sha256": {f"s{seed}": digest(p) for seed, p in baseline.items()}}
    manifest = root / "manifest.json"
    if manifest.exists():  # listed driver and ppo.py revisions touched failure handling only
        saved = json.loads(manifest.read_text())
        history = saved.pop("revision_history", [])
        if saved.get("driver_sha256") in PRIOR_DRIVERS and saved["driver_sha256"] != frozen["driver_sha256"]:
            history.append({"driver_sha256": saved["driver_sha256"]})
            saved["driver_sha256"] = frozen["driver_sha256"]
        now, before = frozen["source_sha256"].get("ppo.py"), saved.get("source_sha256", {}).get("ppo.py")
        if now != before and PPO_REVISIONS.get(now) == PPO_REVISIONS.get(before, before):
            history.append({"ppo.py": before})
            saved["source_sha256"] = {**saved["source_sha256"], "ppo.py": now}
        if saved != frozen:
            raise RuntimeError("Frozen E9 configuration, decks, source or E7 nets changed; use a new root")
        frozen["revision_history"] = history
    write_json(manifest, frozen)

    finals = {(BASELINE[0], seed): p for seed, p in baseline.items()}
    failed = {}
    for seed in SEEDS:
        for arm in ARMS:
            run = root / arm / f"seed-{seed}"
            status(root, "training", arm=arm, seed=seed)
            started = time.time()
            if (run / "failed.json").exists():
                failed[f"{arm}-s{seed}"] = json.loads((run / "failed.json").read_text())
                continue
            if not (run / "summary.json").exists():
                if (run / "timing.json").exists():
                    (run / "timing.json").unlink()  # a resumed run: wall time is no longer one span
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(root),
                           "--base", str(base), "--pods", str(pods), "--e7", str(e7), "--train", arm, str(seed)]
                code = subprocess.run(command).returncode
                if code:
                    why = unhealthy(run / "train")
                    if why is None:
                        raise subprocess.CalledProcessError(code, command)
                    write_json(run / "failed.json", why)  # a result: this arm's reports are skipped
                    failed[f"{arm}-s{seed}"] = why
                    continue
                write_json(run / "timing.json", {"driver_wall_s": time.time() - started})
            finals[(arm, seed)] = run / "train" / "final.bin"

    verdict = root / "verdict"
    verdict.mkdir(exist_ok=True)
    tasks = plan()
    summary = {}
    for k, task in enumerate(tasks):
        out = verdict / name(task)
        if any(s not in ANCHORS and (s, task["seed"]) not in finals for s in (task["a"], task["b"])):
            continue  # a side whose training stopped on a health rule
        spec = lambda s: ANCHORS[s] if s in ANCHORS else f"mlp:{finals[(s, task['seed'])]}"  # noqa: E731
        path = Path(str(out) + ".json")
        if not path.exists():
            status(root, "evaluating", done=k, total=len(tasks), report=name(task))
            started = time.time()
            subprocess.run([str(actor_bin), "eval", "--pack", str(pack), "--decks", str(pod_path(task["pod"])),
                            "--a", spec(task["a"]), "--b", spec(task["b"]), "--knowledge", "format-pool-v1",
                            "--workers", "8", "--pairs", "1000", "--limit", "1000",
                            "--seed", str(task["eval_seed"]), "--out", str(out)], check=True)
            report = json.loads(path.read_text())
            report.setdefault("driver_wall_s", time.time() - started)
            write_json(path, report)
        report = json.loads(path.read_text())
        totals = report["totals"]
        if report["pairs"] != 1000 or any(totals.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise RuntimeError(f"Invalid report {path}")
        summary[name(task)] = {**task, "score": report["score"], "paired_se": report["paired_se"],
                               "capped": totals.get("capped", 0), "games": totals.get("games"),
                               "wall_s": report.get("driver_wall_s")}
        write_json(root / "summary.json", summary)
    status(root, "complete", reports=len(summary), failed=failed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
