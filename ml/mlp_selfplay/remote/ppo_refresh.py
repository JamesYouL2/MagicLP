"""E8: sweep the NashPG reference-refresh interval around E7's winner (every 25 updates).

E7 found that refreshing the KL reference to the current net every 25 updates
beat the fixed-reference control by 0.585 head to head (both seeds). E8 trains
the same configuration with the refresh every 5, 10, 50 and 100 updates, from
frozen E5 r4, to the same 5M recorded decisions, at training seeds 31 and 47.
Nothing else changes: E8 imports E7's deployed `ppo.py` and `source/` directly
and refuses to start unless every source file, the actor binary, the pack and
both pods hash exactly as E7's frozen manifest records them. E7's own `control`
and `refresh25` runs are reused read-only as the two reference points, so the
sweep reads as one curve: 5, 10, 25 (E7), 50, 100, and no refresh (E7 control).

Per training seed, pod and evaluation seed, the queue plays 1,000 mirrored
deals of each new arm's final net against Deep18, quick10, the same-seed E7
control final and the same-seed E7 refresh25 final. The direct comparison
with refresh25 is the primary one. SWA is skipped: in E7 every arm's SWA scored
only .505-.511 against its own final net. Pods and seed blocks are E7's.

Deploy as C:/Users/simwork/work/ppo-refresh/ppo_refresh.py (nothing else; the
code comes from ../ppo-arms). Rerun the same command to resume: finished runs
and valid reports are skipped. `--detach` escapes the Windows SSH job; there is
no automatic restart after a crash or reboot.

    & C:/Users/simwork/work/venv/Scripts/python.exe -u C:/Users/simwork/work/ppo-refresh/ppo_refresh.py --detach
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

ARMS = {f"refresh{n}": ["--ref-refresh", str(n)] for n in (5, 10, 50, 100)}
E7_ARMS = {"e7-control": "control", "e7-refresh25": "refresh25"}
SEEDS = (31, 47)
# Earlier drivers whose saved manifest may be resumed (they differ only in
# failure handling).
PRIOR_DRIVERS = {"0e8884532a0452127cb5263f4521139b691d9e4d8869c7fa614bef7d5fe08597"}
BUDGET = 5_000_000
SNAPSHOT_EVERY = 25
LATE = 4
BLOCKS = (("curated10", 730000000), ("curated10", 740000000),
          ("training32", 750000000), ("training32", 760000000))
ANCHORS = {"deep18": "deep-format-v18", "quick10": "quick-blind-v10"}
E7_DRIVER = "ppo_arms.py"


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def detach(root: Path) -> None:
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               *[a for a in sys.argv[1:] if a != "--detach"]]
    with (root / "refresh.log").open("ab") as out, (root / "refresh.err").open("ab") as err:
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
        for pod, eval_seed in BLOCKS:
            for arm in ARMS:
                for b in [*ANCHORS, *E7_ARMS]:
                    out.append({"seed": seed, "pod": pod, "eval_seed": eval_seed, "a": arm, "b": b})
    return out


def name(task: dict) -> str:
    return f"s{task['seed']}-{task['pod']}-{task['eval_seed']}-{task['a']}-vs-{task['b']}"


def check_against_e7(e7_manifest: dict, inputs: dict, sources: dict) -> None:
    """Refuse unless E8 runs E7's exact binary, pack, pods and training code."""
    for path, sha in inputs.items():
        if e7_manifest["input_sha256"].get(path) != sha:
            raise RuntimeError(f"{path} differs from E7's frozen input")
    recorded = {k: v for k, v in e7_manifest["source_sha256"].items() if k != E7_DRIVER}
    if sources != recorded:
        raise RuntimeError("E7's training source changed since its manifest was frozen")
    for key in ("budget", "snapshot_every", "late", "anchors", "pairs", "limit", "workers", "knowledge"):
        ours = {"budget": BUDGET, "snapshot_every": SNAPSHOT_EVERY, "late": LATE, "anchors": ANCHORS,
                "pairs": 1000, "limit": 1000, "workers": 8, "knowledge": "format-pool-v1"}[key]
        if e7_manifest[key] != ours:
            raise RuntimeError(f"E8 {key} differs from E7")
    if [list(b) for b in BLOCKS] != e7_manifest["blocks"] or list(SEEDS) != e7_manifest["seeds"]:
        raise RuntimeError("E8 seeds or evaluation blocks differ from E7")
    for e7_arm in E7_ARMS.values():
        if e7_manifest["arms"].get(e7_arm) is None:
            raise RuntimeError(f"E7 has no {e7_arm} arm")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--base", default="C:/Users/simwork/work")
    parser.add_argument("--pods", default="C:/Users/simwork/work/attention-e6-evaluation")
    parser.add_argument("--e7", default="C:/Users/simwork/work/ppo-arms")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--train", nargs=2, metavar=("ARM", "SEED"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, base, pods, e7 = Path(args.root), Path(args.base), Path(args.pods), Path(args.e7)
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
                 eval_seeds=(), extra=ARMS[arm])
        return 0

    actor_bin = base / "DeckLogic/target/release/examples/mlp_actor.exe"
    pack = base / "DeckLogic/etl/sim/sim_FRA.json.gz"
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    inputs = {str(p): digest(p) for p in [actor_bin, pack, pods / "curated10.json", pods / "training32.json"]}
    sources = {p.name: digest(p) for p in sorted([*source.glob("*.py"), e7 / "ppo.py"])}
    e7_manifest = json.loads((e7 / "manifest.json").read_text())
    check_against_e7(e7_manifest, inputs, sources)
    e7_runs = {(label, seed): e7 / arm / f"seed-{seed}" / "train" / "final.bin"
               for label, arm in E7_ARMS.items() for seed in SEEDS}
    frozen = {"arms": ARMS, "e7_arms": E7_ARMS, "seeds": list(SEEDS), "budget": BUDGET,
              "snapshot_every": SNAPSHOT_EVERY, "late": LATE, "blocks": [list(b) for b in BLOCKS],
              "anchors": ANCHORS, "pairs": 1000, "limit": 1000, "workers": 8, "knowledge": "format-pool-v1",
              "input_sha256": inputs, "source_sha256": sources,
              "driver_sha256": digest(Path(__file__).resolve()),
              "e7_final_sha256": {f"{label}-s{seed}": digest(p) for (label, seed), p in e7_runs.items()}}
    manifest = root / "manifest.json"
    if manifest.exists():  # a driver change on this list touched failure handling only
        saved = json.loads(manifest.read_text())
        history = saved.pop("driver_history", [])
        if saved.get("driver_sha256") in PRIOR_DRIVERS and saved["driver_sha256"] != frozen["driver_sha256"]:
            history.append(saved["driver_sha256"])
            saved["driver_sha256"] = frozen["driver_sha256"]
        frozen["driver_history"] = history
        if saved != {k: v for k, v in frozen.items() if k != "driver_history"}:
            raise RuntimeError("Frozen E8 configuration, source or E7 nets changed; use a new root")
    write_json(manifest, frozen)

    finals = {key: path for key, path in e7_runs.items()}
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
            subprocess.run([str(actor_bin), "eval", "--pack", str(pack), "--decks", str(pods / f"{task['pod']}.json"),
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
