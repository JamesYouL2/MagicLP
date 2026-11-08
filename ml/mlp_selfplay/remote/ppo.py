"""Bounded E5-r4 PPO pilot. Deploy beside frozen source/{train,net,learn,shard,compatibility,health,aux_heads}.py.

Run with the worker venv's Python; rerun the same command to resume. Keeps
the imitation control and evaluation reports in its own directory. Completed
game counters advance at actor-batch boundaries, not within a batch.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


REPLAYS = 3  # self-play attempts per update before an engine rejection or internal error stops the run
REPLAY_ID_STRIDE = 1_000_000_000  # replayed games take ids far past any run's (2000 updates x 100 games)
# Earlier revisions of this file that differ only in self-play fault handling; a run frozen
# under one resumes under this one, recorded in its manifest's revision_history.
# 10a992af: the copy deployed for E7-E9; 6af0c8e2: a94279a2a. Both replay only rejected shards.
PRIOR_REVISIONS = {"10a992af505873253f8e43f4fd180a3ec075c61c026c3e4740085a62231dfaf7",
                   "6af0c8e2733997a159c778a63ecd393da60d5d2c8894a3f85919af9ddcbe8310"}


class BudgetReached(Exception):
    """Raised between saved updates; never interrupts an optimizer step."""


def completed_metrics(work):
    """Refuse inconsistent interrupted saves rather than silently double-count."""
    state_path = work / "state.json"
    metrics_path = work / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines()] if metrics_path.exists() else []
    iteration = json.loads(state_path.read_text())["iteration"] if state_path.exists() else 0
    if [r["iteration"] for r in rows] != list(range(iteration)):
        raise RuntimeError("metrics/state mismatch after interruption; inspect checkpoint before resuming")
    return rows


def late_snapshots(work, count):
    completed = json.loads((work / "state.json").read_text())["iteration"]
    earlier = sorted(p for p in (work / "pool").glob("snap-*.bin")
                     if int(p.stem.split("-")[-1]) < completed)
    return [*earlier[-(count - 1):], work / "final.bin"] if count > 1 else [work / "final.bin"]


def play_checked(run, mode, rest, out, log):
    """Run the actor; a self-play shard with an engine-rejected game or an engine internal error (sim
    bugs, about 1 in 30k games) is kept as evidence and the update replayed at a disjoint game-id range,
    so no such game reaches the learner. Errors, and either fault outside self-play, stop the run."""
    for attempt in range(1, REPLAYS + 1):
        report = run(rest)
        totals = report.get("totals", {})
        faulted = totals.get("invalid", 0) + totals.get("internal", 0)
        if mode != "selfplay" or not faulted or totals.get("errors"):
            break
        if attempt == REPLAYS:
            break
        stem = Path(out)
        kept = []
        for suffix in (".bin", ".json"):
            if (stem.parent / (stem.name + suffix)).exists():
                target = stem.parent / f"{stem.name}-rejected-{attempt}{suffix}"
                os.replace(stem.parent / (stem.name + suffix), target)
                kept.append(str(target))
        first = rest.index("--first-id") + 1
        rest = [*rest[:first], str(int(rest[first]) + REPLAY_ID_STRIDE), *rest[first + 1:]]
        with open(log, "a") as handle:
            handle.write(json.dumps({"output": out, "attempt": attempt, "invalid": totals.get("invalid", 0),
                                     "internal": totals.get("internal", 0),
                                     "kept": kept, "replay_first_id": int(rest[first])}) + "\n")
    totals = report.get("totals", {})
    if any(totals.get(k, 0) for k in ("invalid", "errors", "internal")):
        raise RuntimeError(f"Actor correctness failure: {out}")
    return report


def main(root=None, *, base=None, source=None, seed=31, decision_budget=0,
         iters=20, snapshot_every=5, eval_limit=500, late_count=1,
         eval_seeds=(710000000, 720000000), extra=(), repo=None, init=None,
         card_features=None, gauntlet="deep-format-v18@format-pool-v1", budget_may_grow=False):
    """`repo` is the checkout whose actor build and pack are used (default base/DeckLogic);
    `init` is a (checkpoint, weights) pair copied into control/ (default E5 r4's bc.pt and
    bc-ep6.bin); `card_features` the card table (default base/runs/cardfeat/fra.npz). With
    `budget_may_grow`, a resume may raise the decision budget (recorded in the manifest's
    budget_history) so one run can be continued mark by mark; nothing else may change."""
    root = Path(root) if root else Path(__file__).resolve().parent
    base = Path(base) if base else root.parent
    source = Path(source) if source else root / "source"
    root.mkdir(parents=True, exist_ok=True)
    repo = Path(repo) if repo else base / "DeckLogic"
    card_features = Path(card_features) if card_features else base / "runs/cardfeat/fra.npz"
    init = tuple(map(Path, init)) if init else (base / "runs/e5/r4/bc.pt", base / "runs/e5/r4/bc-ep6.bin")
    sys.path.insert(0, str(source))
    import train

    if os.name != "nt":
        raise SystemExit("This pilot's resource monitor requires Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    own = kernel.GetCurrentProcess()
    if not kernel.SetPriorityClass(own, 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())

    def cpu(handle):
        times = [ctypes.c_ulonglong() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        return (times[2].value + times[3].value) / 1e7

    # Hold a lock for the whole run to reject accidental concurrent resumes.
    import msvcrt
    lock = open(root / "pilot.lock", "a+b")
    lock.write(b"0")
    lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    control = root / "control"
    control.mkdir(exist_ok=True)
    for src, name in [(init[0], "bc.pt"), (init[1], "policy.bin")]:
        dst = control / name
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        if not dst.exists():
            shutil.copy2(src, dst)
        if digest(src) != digest(dst):
            raise RuntimeError(f"Control changed: {src}")

    actor_bin = repo / "target/release/examples/mlp_actor.exe"
    pack = repo / "etl/sim/sim_FRA.json.gz"
    decks = repo / "docs/research/rsch37-fra-human-pod-2026-10-21/fra-pod-96.json"
    pod = repo / "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
    work = root / "train"
    work.mkdir(exist_ok=True)
    options = ["--actor", str(actor_bin), "--pack", str(pack), "--decks", str(decks),
               "--eval-decks", str(pod), "--work", str(work), "--init", str(control / "bc.pt"),
               "--card-features", str(card_features), "--delta-decay", "1.0",
               "--iters", str(iters), "--games", "100", "--workers", "8", "--threads", "3",
               "--device", "cuda", "--seed", str(seed), "--snapshot-every", str(snapshot_every),
               "--probe-pairs", "200", "--rate-pairs", "200", "--eta", "0.1",
               "--kl-target", "0.01", "--kl-stop", "0", "--lr-max", "0.0003",
               *(["--gauntlet", gauntlet] if gauntlet else []), *extra]
    inputs = [actor_bin, pack, decks, pod, card_features, control / "bc.pt", control / "policy.bin"]
    manifest = {"argv": options, "decision_budget": decision_budget,
                "eval_limit": eval_limit, "late_count": late_count, "eval_seeds": list(eval_seeds),
                "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in [*source.glob("*.py"), Path(__file__).resolve()]}}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        history = saved.pop("revision_history", [])
        mine = Path(__file__).resolve().name
        before, now = saved.get("source_sha256", {}).get(mine), manifest["source_sha256"][mine]
        if before in PRIOR_REVISIONS and before != now:
            history.append({mine: before})
            saved["source_sha256"] = {**saved["source_sha256"], mine: now}
        budgets = saved.pop("budget_history", [])
        if budget_may_grow and saved.get("decision_budget", 0) <= decision_budget:
            if saved.get("decision_budget") != decision_budget:
                budgets.append(saved.get("decision_budget"))
            saved["decision_budget"] = decision_budget
        if saved != manifest:
            raise RuntimeError("Frozen configuration/source changed; use a new run directory")
        if history:
            manifest["revision_history"] = history
        if budgets:
            manifest["budget_history"] = budgets
    manifest_path.write_text(json.dumps(manifest, indent=2))

    def actor(args, mode, *rest, decks):
        if mode == "selfplay":
            rows = completed_metrics(work)
            if rows and (rows[-1]["skipped"] or rows[-1]["invalid"] or "kl_spike" in rows[-1]["alarms"]):
                raise RuntimeError("Unhealthy update; inspect metrics before continuation")
            if decision_budget and sum(r["recorded"] for r in rows) >= decision_budget:
                raise BudgetReached()
        out = rest[rest.index("--out") + 1]
        return play_checked(lambda r: run_actor(args, mode, r, decks, out), mode, list(rest), out,
                            root / "rejected.jsonl")

    def run_actor(args, mode, rest, decks, out):
        command = [args.actor, mode, "--pack", args.pack, "--decks", decks,
                   "--workers", str(args.workers), *rest]
        started = last = time.monotonic()
        with subprocess.Popen(command) as proc:
            last_cpu = cpu(own) + cpu(proc._handle)
            while True:
                try:
                    code = proc.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                    current = cpu(own) + cpu(proc._handle)
                    cores = (current - last_cpu) / (now - last)
                    row = {"version": "experiment-progress-v1", "phase": mode,
                           "elapsed_seconds": now - started, "output": out,
                           "counter_granularity": "actor batch; in-flight games unavailable",
                           "utilisation": {"workers": args.workers, "logical_cores": os.cpu_count(),
                                           "cores_in_use": cores, "worker_efficiency": cores / args.workers,
                                           "machine_efficiency": cores / os.cpu_count(),
                                           "recent_games_per_second": None}}
                    print(json.dumps(row), flush=True)
                    with open(root / "progress.jsonl", "a") as handle:
                        handle.write(json.dumps(row) + "\n")
                    last, last_cpu = now, current
        if code:
            raise subprocess.CalledProcessError(code, command)
        report = json.loads(Path(out + ".json").read_text())
        totals = report.get("totals", {})
        elapsed = time.monotonic() - started
        print(json.dumps({"phase": mode, "output": out, "completed_games": totals.get("games"),
                          "wall_s": elapsed, "batch_games_per_second": totals.get("games", 0) / elapsed}), flush=True)
        return report

    train.actor = actor
    sys.argv = ["train.py", *options]
    completed_metrics(work)
    try:
        train.main()
    except BudgetReached:
        pass
    metrics = completed_metrics(work)
    if any(r["skipped"] or r["invalid"] for r in metrics):
        raise RuntimeError("Unhealthy run; inspect metrics before continuation")
    if decision_budget and sum(r["recorded"] for r in metrics) < decision_budget:
        raise RuntimeError("Iteration safety limit reached before decision budget")
    from argparse import Namespace
    args = Namespace(actor=str(actor_bin), pack=str(pack), workers=8)
    ckpt = train.torch.load(work / "ckpt.pt", map_location="cpu")
    encoder = json.loads((work / "encoder.json").read_text())["encoder"]
    train.require_checkpoint(ckpt, encoder)
    net = train.MlpNet(encoder, **ckpt["sizes"])
    net.emb = train.CardEmbedding(train.np.load(card_features)["table"], ckpt["sizes"]["emb"])
    net.load_state_dict(ckpt["net"])
    train.save_weights(train.plain(net), str(work / "final.bin"))
    snapshots = late_snapshots(work, late_count)
    if len(snapshots) != late_count:
        raise RuntimeError("Not enough late snapshots for the declared comparison")
    verdict = root / "verdict"
    verdict.mkdir(exist_ok=True)
    for eval_seed in eval_seeds:
        for name, weights, opponents in [
            ("control", control / "policy.bin", ["deep-format-v18", "quick-blind-v10"]),
            *[(f"ppo-{weights.stem}", weights, ["deep-format-v18", "quick-blind-v10", f"mlp:{control / 'policy.bin'}"])
              for weights in snapshots]]:
            for opponent in opponents:
                label = "control" if opponent.startswith("mlp:") else opponent
                out = str(verdict / f"{name}-vs-{label}-{eval_seed}")
                if Path(out + ".json").exists():
                    report = json.loads(Path(out + ".json").read_text())
                    if report["pairs"] != eval_limit or any(report["totals"].get(k, 0) for k in ("invalid", "errors", "internal")):
                        raise RuntimeError(f"Invalid saved verdict: {out}")
                    continue
                actor(args, "eval", "--a", f"mlp:{weights}", "--b", opponent,
                      "--knowledge", "format-pool-v1", "--pairs", "1000", "--limit", str(eval_limit),
                      "--seed", str(eval_seed), "--out", out, decks=str(pod))
    result = {"training_seed": seed, "updates": len(metrics), "games": sum(r["games"] for r in metrics),
              "recorded_decisions": sum(r["recorded"] for r in metrics), "decision_target": decision_budget,
              "late_snapshots": [str(p) for p in snapshots], "reports": {}}
    for path in sorted(verdict.glob("*.json")):
        report = json.loads(path.read_text())
        result["reports"][path.stem] = {k: report[k] for k in ("score", "paired_se", "pairs")}
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    print(f"PPO DONE seed={seed} decisions={result['recorded_decisions']}; FRA only; no promotion verdict", flush=True)
    return result


if __name__ == "__main__":
    main()
