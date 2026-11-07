"""E7: matched PPO arms from E5 r4 (NashPG reference refresh, KL to uniform, opponent aux heads).

Every arm is `ppo.py`'s validated configuration (eta .1, adaptive KL target .01,
lr max 3e-4, 100 games/update, Deep18 gauntlet, FRA card features), from frozen
E5 r4, to the same 5M recorded decisions, at training seeds 31 and 47. Arms add
only their own flags:

* `control`: none (a contemporaneous rerun of the 2026-11-05 validation runs);
* `refresh25`: the KL reference becomes the current net every 25 updates, about
  DeepStruggle's 200k-step baseline at ~7,450 decisions per update;
* `refresh25-uniform`: that, plus KL(uniform || pi) at 0.01;
* `aux`: the opponent next-action-kind and hand heads at 0.1 each.

After training, each run's last four snapshots (three pool snapshots, 25 updates
apart, and the final net) are averaged into `swa.bin` (`average.py`). The queue
then plays, per training seed, pod and evaluation seed, 1,000 mirrored deals of
each arm's final net against Deep18 and quick10, its SWA against its final net,
and each non-control arm against the same-seed control final. Direct
head-to-head against the control is the primary comparison. The pods are the
pinned E6 `curated10.json` / `training32.json` and the four E6 evaluation seed
bases, so the panels match E6 and the PPO validation.

Deploy as C:/Users/simwork/work/ppo-arms/{ppo_arms.py, ppo.py, source/*.py}, with
source/ holding train, net, learn, shard, compatibility, health, aux_heads and average. Rerun the
same command to resume: finished runs and valid reports are skipped. `--detach`
escapes the Windows SSH job; there is no automatic restart after a crash or reboot.

    & C:/Users/simwork/work/venv/Scripts/python.exe -u C:/Users/simwork/work/ppo-arms/ppo_arms.py --detach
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

ARMS = {
    "control": [],
    "refresh25": ["--ref-refresh", "25"],
    "refresh25-uniform": ["--ref-refresh", "25", "--uniform-coef", "0.01"],
    "aux": ["--aux-kind", "0.1", "--aux-hand", "0.1"],
}
SEEDS = (31, 47)
BUDGET = 5_000_000
SNAPSHOT_EVERY = 25
LATE = 4
BLOCKS = (("curated10", 730000000), ("curated10", 740000000),
          ("training32", 750000000), ("training32", 760000000))
ANCHORS = {"deep18": "deep-format-v18", "quick10": "quick-blind-v10"}


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def detach(root: Path) -> None:
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               *[a for a in sys.argv[1:] if a != "--detach"]]
    with (root / "arms.log").open("ab") as out, (root / "arms.err").open("ab") as err:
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


def plan() -> list[dict]:
    """Every report, in run order: all of seed 31's, then seed 47's."""
    out = []
    for seed in SEEDS:
        for pod, eval_seed in BLOCKS:
            for arm in ARMS:
                for label in ANCHORS:
                    out.append({"seed": seed, "pod": pod, "eval_seed": eval_seed, "a": (arm, "final"), "b": label})
                out.append({"seed": seed, "pod": pod, "eval_seed": eval_seed, "a": (arm, "swa"), "b": (arm, "final")})
                if arm != "control":
                    out.append({"seed": seed, "pod": pod, "eval_seed": eval_seed, "a": (arm, "final"),
                                "b": ("control", "final")})
    return out


def name(task: dict) -> str:
    side = lambda s: s if isinstance(s, str) else f"{s[0]}-{s[1]}"  # noqa: E731
    return f"s{task['seed']}-{task['pod']}-{task['eval_seed']}-{side(task['a'])}-vs-{side(task['b'])}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--base", default="C:/Users/simwork/work")
    parser.add_argument("--pods", default="C:/Users/simwork/work/attention-e6-evaluation")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--train", nargs=2, metavar=("ARM", "SEED"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, base, pods = Path(args.root), Path(args.base), Path(args.pods)
    if args.detach:
        detach(root)
        return 0
    source = root / "source"
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(root))
    import average  # noqa: E402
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
    frozen = {"arms": ARMS, "seeds": list(SEEDS), "budget": BUDGET, "snapshot_every": SNAPSHOT_EVERY,
              "late": LATE, "blocks": [list(b) for b in BLOCKS], "anchors": ANCHORS,
              "pairs": 1000, "limit": 1000, "workers": 8, "knowledge": "format-pool-v1",
              "input_sha256": {str(p): digest(p) for p in
                               [actor_bin, pack, pods / "curated10.json", pods / "training32.json"]},
              "source_sha256": {p.name: digest(p) for p in sorted([*source.glob("*.py"), root / "ppo.py",
                                                                   Path(__file__).resolve()])}}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen E7 configuration or source changed; use a new root")
    write_json(manifest, frozen)

    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            run = root / arm / f"seed-{seed}"
            status(root, "training", arm=arm, seed=seed)
            started = time.time()
            if not (run / "summary.json").exists():
                if (run / "timing.json").exists():
                    (run / "timing.json").unlink()  # a resumed run: wall time is no longer one span
                subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(root),
                                "--base", str(base), "--pods", str(pods), "--train", arm, str(seed)], check=True)
                write_json(run / "timing.json", {"driver_wall_s": time.time() - started})
            snapshots = ppo.late_snapshots(run / "train", LATE)
            swa = run / "swa.bin"
            if not swa.exists():
                header, mean = average.average(snapshots)
                average.write_weights(swa, header, mean)
                write_json(run / "swa.json", {"inputs": [{"path": str(p), "sha256": digest(p)} for p in snapshots],
                                              "output_sha256": digest(swa)})
            runs[(arm, seed)] = {"final": run / "train" / "final.bin", "swa": swa}

    verdict = root / "verdict"
    verdict.mkdir(exist_ok=True)
    tasks = plan()
    summary = {}
    for k, task in enumerate(tasks):
        out = verdict / name(task)
        spec = lambda s: ANCHORS[s] if isinstance(s, str) else f"mlp:{runs[(s[0], task['seed'])][s[1]]}"  # noqa: E731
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
        summary[name(task)] = {**task, "a": list(task["a"]), "b": task["b"] if isinstance(task["b"], str) else list(task["b"]),
                               "score": report["score"], "paired_se": report["paired_se"],
                               "capped": totals.get("capped", 0), "games": totals.get("games"),
                               "wall_s": report.get("driver_wall_s")}
        write_json(root / "summary.json", summary)
    status(root, "complete", reports=len(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
