"""E10: cheap checks before a long PPO run, queued behind E9.

After E8 (reference-refresh interval) and E9 (deck pool) finish, this queue
picks the winning combination by a rule fixed here, before either result is
known, and then runs four cheap checks on it:

1. **Seed soup.** Average the combination's seed-31 and seed-47 finals (both
   start from E5 r4) and play the soup against each final and Deep18.
2. **15M pilot.** One run (seed 31) to 15M recorded decisions. Its snapshots
   nearest 5M and 10M play Deep18, and the final plays both the 5M snapshot and
   the 5M seed-31 combination run, so the slope is measured directly.
3. **Faster updates.** At seeds 31/47 and 5M decisions: `--lr-max 6e-4`;
   `--lr-max 1e-3 --kl-target 0.02`; and `--games 200`. The learning rate adapts
   toward the KL target but sat at its 3e-4 cap through E7 (KL ~0.004 against
   0.01), so raising the cap is the change that matters.
4. **Bigger Deep share.** `--gauntlet-frac 0.5` (E7: 0.3), seeds 31/47, 5M.

Selection rule. For each candidate, pool its reports against the same-seed E7
refresh25 final (E8: all eight blocks; E9: the four heldout-64 blocks only).
SE is root-sum-square of the per-report paired SEs divided by the report count.
The candidate with the largest pooled score wins only if that score minus 2 SE
is above 0.5 and each training seed's own mean is above 0.5 (a seed whose run
stopped on a health rule makes the arm ineligible) (the SE counts
deal noise only; seed-to-seed noise was ~0.018 in E5). Otherwise E7's choice stays: refresh every 25 updates, pod-96.
If the combination equals an arm already trained (E7 refresh25, an E8 arm or
an E9 arm), those runs are the 5M control. Otherwise a `combo` control is
trained at both seeds.

Reports (1,000 mirrored deals) use four blocks: heldout-64 at 770M/780M and
curated10 at 730M/740M. training32 is dropped because it is a pod-96 subset.
Every 5M variant plays the same-seed control final and Deep18, and the control
finals play Deep18.

E10 imports E7's deployed `ppo.py`/`source/`, plus `ppo_decks.py` from
../ppo-decks (its E7 hash guard and held-out pod), and freezes the selection
in its manifest. Deploy as C:/Users/simwork/work/ppo-followup/ppo_followup.py.
Rerun the same command to resume.

    & C:/Users/simwork/work/venv/Scripts/python.exe -u C:/Users/simwork/work/ppo-followup/ppo_followup.py --detach --wait-for C:/Users/simwork/work/ppo-decks/status.json
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

SEEDS = (31, 47)
BUDGET = 5_000_000
PILOT_BUDGET = 15_000_000
PILOT_SEED = 31
PILOT_MARKS = (5_000_000, 10_000_000)
SNAPSHOT_EVERY = 25
LATE = 4
VARIANTS = {
    "lr6e-4": ["--lr-max", "0.0006"],
    "lr1e-3-kl02": ["--lr-max", "0.001", "--kl-target", "0.02"],
    "games200": ["--games", "200"],
    "gauntlet50": ["--gauntlet-frac", "0.5"],
}
BLOCKS = (("heldout-64", 770000000), ("heldout-64", 780000000),
          ("curated10", 730000000), ("curated10", 740000000))
DEEP = "deep-format-v18"
E8_ARMS = {"refresh5": 5, "refresh10": 10, "refresh50": 50, "refresh100": 100}
E9_ARMS = {"pool1000": "pool-1000.json", "poolall": "pool-all.json"}
BASELINE = "e7-refresh25"


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def detach(root: Path) -> None:
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               *[a for a in sys.argv[1:] if a != "--detach"]]
    with (root / "followup.log").open("ab") as out, (root / "followup.err").open("ab") as err:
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


def pooled(summary: dict, arm: str, pod: str | None = None) -> dict:
    rows = [r for r in summary.values() if r["a"] == arm and r["b"] == BASELINE
            and (pod is None or r["pod"] == pod)]
    if not rows:
        raise RuntimeError(f"no reports of {arm} against {BASELINE}")
    mean = sum(r["score"] for r in rows) / len(rows)
    se = math.sqrt(sum(r["paired_se"] ** 2 for r in rows)) / len(rows)
    seeds = {}
    for r in rows:
        seeds.setdefault(str(r["seed"]), []).append(r["score"])
    return {"score": mean, "se": se, "reports": len(rows),
            "by_seed": {k: sum(v) / len(v) for k, v in sorted(seeds.items())}}


def pick(candidates: dict[str, dict], default: str) -> str:
    """The best pooled score wins only if it clears 0.5 by two (deal) standard
    errors and every training seed's own mean is above 0.5. The SE covers deal
    noise only; the per-seed condition is the guard against seed noise."""
    if not candidates:
        return default
    best = max(candidates, key=lambda arm: candidates[arm]["score"])
    c = candidates[best]
    wins = (c["score"] - 2 * c["se"] > 0.5 and len(c["by_seed"]) == len(SEEDS)
            and all(v > 0.5 for v in c["by_seed"].values()))
    return best if wins else default


def select(e8_summary: dict, e9_summary: dict) -> dict:
    def has(summary, arm, pod=None):  # an arm whose every run stopped on a health rule has no reports
        return any(r["a"] == arm and r["b"] == BASELINE and (pod is None or r["pod"] == pod) for r in summary.values())
    e8 = {arm: pooled(e8_summary, arm) for arm in E8_ARMS if has(e8_summary, arm)}
    e9 = {arm: pooled(e9_summary, arm, "heldout-64") for arm in E9_ARMS if has(e9_summary, arm, "heldout-64")}
    interval_arm = pick(e8, "refresh25")
    pool_arm = pick(e9, "pod96")
    interval = E8_ARMS.get(interval_arm, 25)
    if interval == 25 and pool_arm == "pod96":
        control = ("e7", "refresh25")
    elif pool_arm == "pod96":
        control = ("e8", interval_arm)
    elif interval == 25:
        control = ("e9", pool_arm)
    else:
        control = ("e10", "combo")
    return {"e8": e8, "e9": e9, "interval": interval, "pool": pool_arm,
            "interval_arm": interval_arm, "control": list(control)}


def combo_flags(selection: dict, decks: Path) -> list[str]:
    flags = ["--ref-refresh", str(selection["interval"])]
    if selection["pool"] != "pod96":
        flags += ["--decks", str(decks / E9_ARMS[selection["pool"]])]
    return flags


def plan() -> list[dict]:
    """Every report, in run order. Sides: 'deep18', ('control'|'soup'|variant, seed), ('pilot', mark)."""
    out = []
    for pod, eval_seed in BLOCKS:
        task = lambda a, b: {"pod": pod, "eval_seed": eval_seed, "a": a, "b": b}  # noqa: E731
        for seed in SEEDS:
            out.append(task(("control", seed), "deep18"))
        out += [task(("soup", 0), ("control", s)) for s in SEEDS] + [task(("soup", 0), "deep18")]
        out += [task(("pilot", "final"), "deep18"), task(("pilot", "final"), ("control", PILOT_SEED)),
                task(("pilot", "final"), ("pilot", PILOT_MARKS[0]))]
        out += [task(("pilot", m), "deep18") for m in PILOT_MARKS]
        for variant in VARIANTS:
            for seed in SEEDS:
                out += [task((variant, seed), ("control", seed)), task((variant, seed), "deep18")]
    return out


def side(s) -> str:
    return s if isinstance(s, str) else f"{s[0]}-{s[1]}"


def name(task: dict) -> str:
    return f"{task['pod']}-{task['eval_seed']}-{side(task['a'])}-vs-{side(task['b'])}"


def snapshot_at(rows: list[dict], mark: int, pool: Path) -> Path:
    """The first pool snapshot saved once `mark` decisions had been recorded.

    `rows` are ppo.completed_metrics' rows (one per update, in order). train.py
    saves snap-N after update N-1 whenever N is a multiple of SNAPSHOT_EVERY.
    """
    total = 0
    for row in rows:
        total += row["recorded"]
        done = row["iteration"] + 1
        if total >= mark and done % SNAPSHOT_EVERY == 0:
            return pool / f"snap-{done:06d}.bin"
    raise RuntimeError(f"no snapshot at {mark} decisions in {pool}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--base", default="C:/Users/simwork/work")
    parser.add_argument("--pods", default="C:/Users/simwork/work/attention-e6-evaluation")
    parser.add_argument("--e7", default="C:/Users/simwork/work/ppo-arms")
    parser.add_argument("--e8", default="C:/Users/simwork/work/ppo-refresh")
    parser.add_argument("--e9", default="C:/Users/simwork/work/ppo-decks")
    parser.add_argument("--wait-for", default="", help="status.json to hold on until it reads complete")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--train", nargs=3, metavar=("RUN", "SEED", "BUDGET"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, base, pods = Path(args.root), Path(args.base), Path(args.pods)
    e7, e8, e9 = Path(args.e7), Path(args.e8), Path(args.e9)
    decks = e9 / "decks"
    if args.detach:
        detach(root)
        return 0
    source = e7 / "source"
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(e7))
    sys.path.insert(0, str(e9))
    import average  # noqa: E402
    import ppo  # noqa: E402
    import ppo_decks  # noqa: E402

    if args.train:  # one run per child process: fresh `train` module state and CUDA context
        run, seed, budget = args.train[0], int(args.train[1]), int(args.train[2])
        flags = json.loads((root / "manifest.json").read_text())["runs"][run]
        ppo.main(root / run / f"seed-{seed}", base=base, source=source, seed=seed, decision_budget=budget,
                 iters=3000, snapshot_every=SNAPSHOT_EVERY, eval_limit=1000, late_count=LATE,
                 eval_seeds=(), extra=flags)
        return 0

    while args.wait_for and json.loads(Path(args.wait_for).read_text()).get("state") != "complete":
        status(root, "waiting", on=args.wait_for)
        time.sleep(120)
    for prior in (e8, e9):
        if json.loads((prior / "status.json").read_text()).get("state") != "complete":
            raise RuntimeError(f"{prior} is not complete")

    actor_bin = base / "DeckLogic/target/release/examples/mlp_actor.exe"
    pack = base / "DeckLogic/etl/sim/sim_FRA.json.gz"
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    inputs = {str(p): digest(p) for p in [actor_bin, pack, pods / "curated10.json", pods / "training32.json"]}
    sources = {p.name: digest(p) for p in sorted([*source.glob("*.py"), e7 / "ppo.py"])}
    ppo_decks.check_against_e7(json.loads((e7 / "manifest.json").read_text()), inputs, sources)

    selection = select(json.loads((e8 / "summary.json").read_text()), json.loads((e9 / "summary.json").read_text()))
    combo = combo_flags(selection, decks)
    runs = {"combo": combo, "pilot": combo, **{v: [*combo, *f] for v, f in VARIANTS.items()}}
    kind, arm = selection["control"]
    control_dir = {"e7": e7, "e8": e8, "e9": e9, "e10": root}[kind] / arm
    frozen = {"selection": selection, "runs": runs, "control_dir": str(control_dir), "seeds": list(SEEDS),
              "budget": BUDGET, "pilot_budget": PILOT_BUDGET, "pilot_seed": PILOT_SEED,
              "pilot_marks": list(PILOT_MARKS), "snapshot_every": SNAPSHOT_EVERY,
              "blocks": [list(b) for b in BLOCKS], "deep": DEEP, "pairs": 1000, "limit": 1000, "workers": 8,
              "knowledge": "format-pool-v1", "input_sha256": inputs, "source_sha256": sources,
              "decks_sha256": {p.name: digest(p) for p in sorted(decks.glob("*.json"))},
              "driver_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), e9 / "ppo_decks.py"]}}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen E10 configuration, selection or source changed; use a new root")
    write_json(manifest, frozen)

    failed = {}

    def train(run: str, seed: int, budget: int) -> Path | None:
        out = root / run / f"seed-{seed}"
        status(root, "training", run=run, seed=seed, budget=budget)
        started = time.time()
        if (out / "failed.json").exists():
            failed[f"{run}-s{seed}"] = json.loads((out / "failed.json").read_text())
            return None
        if not (out / "summary.json").exists():
            if (out / "timing.json").exists():
                (out / "timing.json").unlink()
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(root),
                       "--base", str(base), "--pods", str(pods), "--e7", str(e7), "--e8", str(e8),
                       "--e9", str(e9), "--train", run, str(seed), str(budget)]
            code = subprocess.run(command).returncode
            if code:
                why = unhealthy(out / "train")
                if why is None:
                    raise subprocess.CalledProcessError(code, command)
                write_json(out / "failed.json", why)  # a result: reports needing this net are skipped
                failed[f"{run}-s{seed}"] = why
                return None
            write_json(out / "timing.json", {"driver_wall_s": time.time() - started})
        return out / "train"

    nets = {}
    for seed in SEEDS:
        if kind == "e10" and train("combo", seed, BUDGET) is None:
            raise RuntimeError(f"the combo control stopped on a health rule at seed {seed}")
        nets[("control", seed)] = control_dir / f"seed-{seed}" / "train" / "final.bin"
    soup = root / "soup.bin"
    if not soup.exists():
        parts = [nets[("control", s)] for s in SEEDS]
        header, mean = average.average(parts)
        average.write_weights(soup, header, mean)
        write_json(root / "soup.json", {"inputs": [{"path": str(p), "sha256": digest(p)} for p in parts],
                                        "output_sha256": digest(soup)})
    nets[("soup", 0)] = soup
    pilot = train("pilot", PILOT_SEED, PILOT_BUDGET)
    pilot_train = root / "pilot" / f"seed-{PILOT_SEED}" / "train"
    if pilot is not None:
        nets[("pilot", "final")] = pilot / "final.bin"
    for mark in PILOT_MARKS:  # a pilot that stopped late still has its earlier snapshots
        try:
            snap = snapshot_at(ppo.completed_metrics(pilot_train), mark, pilot_train / "pool")
        except RuntimeError:
            continue
        if snap.exists():
            nets[("pilot", mark)] = snap
    for variant in VARIANTS:
        for seed in SEEDS:
            out = train(variant, seed, BUDGET)
            if out is not None:
                nets[(variant, seed)] = out / "final.bin"

    verdict = root / "verdict"
    verdict.mkdir(exist_ok=True)
    tasks = plan()
    summary = {}
    for k, task in enumerate(tasks):
        out = verdict / name(task)
        if any(s != "deep18" and tuple(s) not in nets for s in (task["a"], task["b"])):
            continue  # a net whose run stopped on a health rule
        spec = lambda s: DEEP if s == "deep18" else f"mlp:{nets[tuple(s)]}"  # noqa: E731
        pod_file = decks / "heldout-64.json" if task["pod"] == "heldout-64" else pods / f"{task['pod']}.json"
        path = Path(str(out) + ".json")
        if not path.exists():
            status(root, "evaluating", done=k, total=len(tasks), report=name(task))
            started = time.time()
            subprocess.run([str(actor_bin), "eval", "--pack", str(pack), "--decks", str(pod_file),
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
        summary[name(task)] = {"pod": task["pod"], "eval_seed": task["eval_seed"], "a": side(task["a"]),
                               "b": side(task["b"]), "a_net": spec(task["a"]), "b_net": spec(task["b"]),
                               "score": report["score"], "paired_se": report["paired_se"],
                               "capped": totals.get("capped", 0), "wall_s": report.get("driver_wall_s")}
        write_json(root / "summary.json", summary)
    status(root, "complete", reports=len(summary), selection=selection, failed=failed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
