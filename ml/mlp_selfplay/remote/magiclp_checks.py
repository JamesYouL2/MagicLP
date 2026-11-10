"""E12: is MagicLP's 0.70 robust, and can a frozen MagicLP teacher push past it?

MagicLP is E11's best soup (`e11/nets/best.bin`, mark 6): 0.701 against deep-format-v20 on
heldout-64. E12 runs three phases in order, each resumable, on E11's actor build, decks and
card table (no Rust change; E11's engine v211 worktree `e11/repo`):

A. **Robustness evals** (`robust`). MagicLP against opponents it never trained with:
   older Deeps (v18, v10), the blind Deep, the racing exploiter and Beginner, each on
   heldout-64 at seed 770M. Then Deep v20 again on two fresh seeds (790M/800M) that were
   never used to pick a mark, the unbiased read of the 0.701. Then MagicLP against its own
   past: the clone it started from, the mark 1 and 3 soups, and each seed's mark 9 SWA (the
   plain-continuation control for B). A label that fails to parse is recorded, not fatal.
B. **Exploiter** (`exploit`). Seeds 31 and 47 start from MagicLP and train only against a
   frozen MagicLP (`train.py --opponents best.bin --pool-frac 1`), E11's refresh25 recipe
   otherwise and no gauntlet, for EXPLOIT_MARKS marks of 2.5M recorded decisions per seed.
   The opponent seat plays sampled at temperature 1 (the actor's pool seat); every report
   plays it greedy. Each mark reads X_k (the soup of both seeds' SWAs) against MagicLP on
   both heldout seeds, each seed's SWA against MagicLP, and X_k against Deep v20.
   Read fixed before launch: X vs MagicLP at most 0.55 at every mark means no cheap
   exploit was found; 0.60 or more at any mark means MagicLP is exploitable; between is
   weak evidence either way. X_k vs Deep tells a targeted exploit (falls) from a stronger
   policy (holds).
C. **Frozen teacher** (`teacher`). Seeds 31 and 47 start from MagicLP with eta 0.1 toward
   a frozen MagicLP (no reference refresh, so the magnet stays MagicLP: DeepStruggle's R39
   used its soup as the frozen teacher), deep-format-v20 as gauntlet partner, pool-all, for
   marks of 2.5M recorded decisions per seed. Each mark reads F_k against Deep v20 on both
   heldout seeds, each seed's SWA against Deep, and F_k against MagicLP. F_0 is MagicLP's
   own E11 score (0.701). Stop rule fixed before launch: from mark TEACHER_MIN on, stop once
   TEACHER_PATIENCE marks in a row fail to beat the best earlier F_k (F_0 included) by 0.01;
   mark TEACHER_MAX is the ceiling. The best F_k then plays Deep v20 on the fresh seeds
   790M/800M. Verdict: F beats MagicLP if its fresh-seed pooled score exceeds MagicLP's
   fresh-seed score from phase A by at least 2 combined standard errors.

1,000 mirrored deals per report. A run that stops on a health rule writes `failed.json`
and ends its phase; later phases still run. Rerun the same command to resume.

    & C:/Users/simwork/work/venv/Scripts/python.exe -u C:/Users/simwork/work/e12/magiclp_checks.py --detach

Deploy beside `ppo.py`, `ppo_long.py` and `source/` (as for E11, with this branch's
train.py, which adds `--opponents`).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppo_long as e  # noqa: E402  (shared helpers: mark_iteration, swa_parts, pooled, unhealthy, ...)

DEEP = "deep-format-v20"
GAUNTLET = f"{DEEP}@format-pool-v1"
SEEDS = (31, 47)
MARK = 2_500_000
SNAPSHOT_EVERY = 25
LATE = 4
ITERS = 20_000
PAIRS = 1000
HELDOUT = (770000000, 780000000)
FRESH = (790000000, 800000000)
ROBUST_OPPONENTS = ("deep-format-v18", "deep-format-v10", "deep-blind-v2", "racing-exploiter-v1",
                    "beginner-blind-v3")
PAST = ("clone", "L-k01", "L-k03", "long-s31-k09", "long-s47-k09")
EXPLOIT_MARKS = 4
EXPLOIT_ROBUST = 0.55
EXPLOIT_FOUND = 0.60
TEACHER_MIN = 4
TEACHER_PATIENCE = 4
TEACHER_GAIN = 0.01
TEACHER_MAX = 16
VERDICT_SE = 2.0
SOURCES = ("train", "net", "learn", "shard", "compatibility", "health", "aux_heads", "average", "bc",
           "card_features")


# ---- pure helpers (tested in test_magiclp_checks.py without torch) ----

class InvalidReport(RuntimeError):
    """An eval report with the wrong game count or any invalid, errored or internal game."""


def teacher_stop(scores: list[float]) -> bool:
    """scores[k] is F_k's pooled heldout score vs Deep (scores[0] MagicLP's E11 score). True
    from mark TEACHER_MIN on once none of the last TEACHER_PATIENCE marks beat the best
    earlier score by TEACHER_GAIN."""
    if len(scores) - 1 < TEACHER_MIN:
        return False
    return max(scores[-TEACHER_PATIENCE:]) < max(scores[:-TEACHER_PATIENCE]) + TEACHER_GAIN


def exploit_reading(scores: list[float]) -> str:
    """The fixed-in-advance reading of X_k vs MagicLP over the marks run."""
    if not scores:
        return "no marks"
    top = max(scores)
    if top >= EXPLOIT_FOUND:
        return "exploitable"
    if top <= EXPLOIT_ROBUST:
        return "no cheap exploit found"
    return "weak evidence"


def verdict(new: dict, old: dict) -> dict:
    """Fresh-seed pooled score of the best F_k against MagicLP's, as a difference and z."""
    diff = new["score"] - old["score"]
    se = math.hypot(new["se"], old["se"])
    return {"diff": diff, "se": se, "z": diff / se if se else float("nan"),
            "beats_magiclp": diff >= VERDICT_SE * se}


def past_net(name: str, e11: Path) -> Path:
    """An earlier E11 net by short name: the picked clone or a file under e11/nets."""
    if name == "clone":
        picked = json.loads((e11 / "summary.json").read_text())["clone"]["picked"]
        return e11 / "clone" / picked / "bc-ep6.bin"
    return e11 / "nets" / f"{name}.bin"


def tag(k: int) -> str:
    return f"k{k:02d}"


# ---- effects ----

def detach(root: Path) -> None:
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               *[a for a in sys.argv[1:] if a != "--detach"]]
    with (root / "e12.log").open("ab") as out, (root / "e12.err").open("ab") as err:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                creationflags=0x01000208)  # breakaway, detached, new process group
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.IsProcessInJob.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    in_job = ctypes.c_int()
    if not kernel.IsProcessInJob(ctypes.c_void_p(int(proc._handle)), None, ctypes.byref(in_job)) or in_job.value:
        proc.terminate()
        raise RuntimeError("Detached driver did not escape the SSH job")
    e.write_json(root / "launch.json", {"pid": proc.pid, "created_unix": time.time(), "command": command,
                                        "note": "No automatic restart after a crash or reboot"})
    print(f"detached pid {proc.pid}", flush=True)


def status(root: Path, state: str, **extra) -> None:
    e.write_json(root / "status.json", {"updated_unix": time.time(), "state": state, **extra})
    print(json.dumps({"state": state, **extra}), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--e11", default="C:/Users/simwork/work/e11")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--train", nargs=6, metavar=("RUN_DIR", "SEED", "BUDGET", "PHASE", "INIT_PT", "INIT_BIN"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, e11 = Path(args.root), Path(args.e11)
    if args.detach:
        detach(root)
        return 0
    repo, source = e11 / "repo", root / "source"
    actor_bin = repo / "target/release/examples/mlp_actor.exe"
    pack = repo / "etl/sim/sim_FRA.json.gz"
    decks = e11 / "decks"
    heldout = decks / "heldout-64.json"
    table = e11 / "cardfeat.npz"
    magiclp = e11 / "nets" / "best.bin"
    flags = {"exploit": ["--ref-refresh", "25", "--decks", str(decks / "pool-all.json"),
                         "--opponents", str(magiclp), "--pool-frac", "1"],
             "teacher": ["--decks", str(decks / "pool-all.json")]}
    gauntlets = {"exploit": "", "teacher": GAUNTLET}
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(root))
    import average  # noqa: E402
    import ppo  # noqa: E402

    if args.train:  # one run per child process: fresh `train` module state and CUDA context
        run_dir, seed, budget, phase, init_pt, init_bin = args.train
        ppo.main(Path(run_dir), base=root, source=source, seed=int(seed), decision_budget=int(budget),
                 iters=ITERS, snapshot_every=SNAPSHOT_EVERY, eval_limit=PAIRS, late_count=LATE, eval_seeds=(),
                 extra=flags[phase], repo=repo, init=(init_pt, init_bin), card_features=table,
                 gauntlet=gauntlets[phase], budget_may_grow=True)
        return 0

    # ---- prepare: MagicLP identity, its checkpoint, frozen manifest ----
    e11_summary = json.loads((e11 / "summary.json").read_text())
    picked = e11_summary["picked"]
    if e.digest(magiclp) != picked["sha256"]:
        raise RuntimeError("e11/nets/best.bin is not E11's picked soup")
    magiclp_e11 = picked["L_vs_deep"]
    clone_pt = e11 / "clone" / e11_summary["clone"]["picked"] / "bc.pt"
    nets_dir = root / "nets"
    nets_dir.mkdir(parents=True, exist_ok=True)
    magiclp_pt = nets_dir / "magiclp.pt"
    if not magiclp_pt.exists():
        e.bin_to_checkpoint(magiclp, clone_pt, magiclp_pt, source)
    past = {name: past_net(name, e11) for name in PAST}
    inputs = {str(p): e.digest(p) for p in [actor_bin, pack, table, heldout, decks / "pool-all.json", magiclp,
                                            clone_pt, *past.values()]}
    sources = {p.name: e.digest(p) for p in [*(source / f"{m}.py" for m in SOURCES), root / "ppo.py",
                                             root / "ppo_long.py", Path(__file__).resolve()]}
    frozen = {"deep": DEEP, "gauntlets": gauntlets, "flags": flags, "seeds": list(SEEDS), "mark": MARK,
              "snapshot_every": SNAPSHOT_EVERY, "late": LATE, "iters": ITERS, "pairs": PAIRS,
              "heldout": list(HELDOUT), "fresh": list(FRESH), "robust_opponents": list(ROBUST_OPPONENTS),
              "past": list(PAST), "exploit": {"marks": EXPLOIT_MARKS, "robust": EXPLOIT_ROBUST,
                                              "found": EXPLOIT_FOUND},
              "teacher": {"min": TEACHER_MIN, "patience": TEACHER_PATIENCE, "gain": TEACHER_GAIN,
                          "max": TEACHER_MAX, "verdict_se": VERDICT_SE},
              "magiclp": {"path": str(magiclp), "sha256": picked["sha256"], "e11_vs_deep": magiclp_e11},
              "knowledge": "format-pool-v1", "input_sha256": inputs, "source_sha256": sources}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen E12 configuration, inputs or source changed; use a new root")
    e.write_json(manifest, frozen)

    summary_path = root / "summary.json"
    summary = {"robust": {}, "errors": {}, "exploit": {}, "teacher": {}, "failed": {}, "reports": {}}

    def save() -> None:
        e.write_json(summary_path, summary)
        write_result(root, summary, magiclp_e11)

    def evaluate(name: str, a: str, b: str, seed: int) -> dict:
        out = root / "evals" / name
        out.parent.mkdir(exist_ok=True)
        path = Path(str(out) + ".json")
        if not path.exists():
            started = time.time()
            subprocess.run([str(actor_bin), "eval", "--pack", str(pack), "--decks", str(heldout), "--a", a, "--b", b,
                            "--knowledge", "format-pool-v1", "--workers", "8", "--pairs", str(PAIRS),
                            "--limit", str(PAIRS), "--seed", str(seed), "--out", str(out)], check=True)
            report = json.loads(path.read_text())
            report.setdefault("driver_wall_s", time.time() - started)
            e.write_json(path, report)
        report = json.loads(path.read_text())
        totals = report["totals"]
        if report["pairs"] != PAIRS or totals.get("games") != 2 * PAIRS or any(
                totals.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise InvalidReport(f"invalid report {path.name}: {totals}")
        row = {"a": a, "b": b, "seed": seed, "score": report["score"], "paired_se": report["paired_se"],
               "capped": totals.get("capped", 0), "wall_s": report.get("driver_wall_s")}
        summary["reports"][name] = row
        return row

    m = f"mlp:{magiclp}"

    # ---- A. robustness evals ----
    jobs = [(f"robust-{b}-{HELDOUT[0]}", m, b, HELDOUT[0], True) for b in ROBUST_OPPONENTS]
    jobs += [(f"robust-{DEEP}-{s}", m, DEEP, s, False) for s in FRESH]
    jobs += [(f"robust-past-{name}-{HELDOUT[0]}", m, f"mlp:{path}", HELDOUT[0], False) for name, path in past.items()]
    for n, (name, a, b, seed, may_fail) in enumerate(jobs):
        status(root, "robust", done=n, total=len(jobs), report=name)
        try:
            summary["robust"][name] = evaluate(name, a, b, seed)["score"]
        except (subprocess.CalledProcessError, InvalidReport) as error:
            # The actor exits 0 when every game errors (a blind policy under format-pool-v1
            # knowledge does), so an invalid report is this label's failure as well.
            if not may_fail:
                raise
            summary["errors"][name] = (f"actor exit {error.returncode}"
                                       if isinstance(error, subprocess.CalledProcessError) else str(error))
        save()
    magiclp_fresh = e.pooled([summary["reports"][f"robust-{DEEP}-{s}"] for s in FRESH])
    summary["robust"]["magiclp_fresh_vs_deep"] = magiclp_fresh
    save()

    # ---- B/C. training phases, mark by mark ----
    def train(run_dir: Path, seed: int, budget: int, phase: str) -> Path | None:
        if (run_dir / "failed.json").exists():
            return None
        done = run_dir / "summary.json"
        if not (done.exists() and json.loads(done.read_text()).get("decision_target", 0) >= budget):
            status(root, "training", phase=phase, run=str(run_dir), seed=seed, budget=budget)
            started = time.time()
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(root), "--e11", str(e11),
                       "--train", str(run_dir), str(seed), str(budget), phase, str(magiclp_pt), str(magiclp)]
            code = subprocess.run(command).returncode
            if code:
                why = e.unhealthy(e.metrics(run_dir / "train"))
                if why is None:
                    raise subprocess.CalledProcessError(code, command)
                e.write_json(run_dir / "failed.json", why)
                return None
            with open(run_dir / "timing.jsonl", "a") as handle:
                handle.write(json.dumps({"budget": budget, "driver_wall_s": time.time() - started}) + "\n")
        return run_dir / "train"

    def swa(train_dir: Path, budget: int, out: Path) -> Path:
        if not out.exists():
            upto = e.mark_iteration([r["recorded"] for r in ppo.completed_metrics(train_dir)], budget)
            if upto is None:
                raise RuntimeError(f"{train_dir} never reached {budget} decisions")
            soup(e.swa_parts(list((train_dir / "pool").glob("snap-*.bin")), upto), out)
        return out

    def soup(parts: list[Path], out: Path) -> Path:
        if not out.exists():
            header, mean = average.average(parts)
            tmp = out.with_suffix(".tmp")
            average.write_weights(tmp, header, mean)
            os.replace(tmp, out)
            e.write_json(out.with_suffix(".json"), {"inputs": [{"path": str(p), "sha256": e.digest(p)} for p in parts],
                                                    "output_sha256": e.digest(out)})
        return out

    def mark(phase: str, letter: str, k: int, opponent: str) -> dict | None:
        """Train both seeds to mark k, soup them, and run the mark's reports; None if a run failed."""
        nets = {}
        for seed in SEEDS:
            run = root / phase / f"seed-{seed}"
            trained = train(run, seed, k * MARK, phase)
            if trained is None:
                summary["failed"][phase] = {"run": str(run), **json.loads((run / "failed.json").read_text())}
                return None
            nets[seed] = swa(trained, k * MARK, nets_dir / f"{phase}-s{seed}-{tag(k)}.bin")
        both = soup([nets[s] for s in SEEDS], nets_dir / f"{letter}-{tag(k)}.bin")
        vs = {"magiclp": m, "deep": DEEP}
        tasks = [(f"{phase}-{tag(k)}-{letter}-vs-{opponent}-{s}", f"mlp:{both}", vs[opponent], s) for s in HELDOUT]
        tasks += [(f"{phase}-{tag(k)}-S{s}-vs-{opponent}-{HELDOUT[0]}", f"mlp:{nets[s]}", vs[opponent], HELDOUT[0])
                  for s in SEEDS]
        other = "deep" if opponent == "magiclp" else "magiclp"
        tasks += [(f"{phase}-{tag(k)}-{letter}-vs-{other}-{HELDOUT[0]}", f"mlp:{both}", vs[other], HELDOUT[0])]
        for n, (name, a, b, seed) in enumerate(tasks):
            status(root, "evaluating", phase=phase, mark=k, done=n, total=len(tasks), report=name)
            evaluate(name, a, b, seed)
        row = {"decisions_per_seed": k * MARK, "net": str(both),
               f"vs_{opponent}": e.pooled([summary["reports"][t[0]] for t in tasks[:2]])}
        for s, t in zip(SEEDS, tasks[2:4]):
            row[f"S{s}_vs_{opponent}"] = summary["reports"][t[0]]["score"]
        row[f"vs_{other}"] = summary["reports"][tasks[4][0]]["score"]
        return row

    # B. exploiter: a fixed number of marks.
    for k in range(1, EXPLOIT_MARKS + 1):
        row = mark("exploit", "X", k, "magiclp")
        if row is None:
            break
        summary["exploit"][tag(k)] = row
        summary["exploit_reading"] = exploit_reading(
            [r["vs_magiclp"]["score"] for key, r in summary["exploit"].items() if key.startswith("k")])
        save()

    # C. frozen teacher: until the stop rule.
    scores = [magiclp_e11["score"]]
    for k in range(1, TEACHER_MAX + 1):
        row = mark("teacher", "F", k, "deep")
        if row is None:
            break
        summary["teacher"][tag(k)] = row
        scores.append(row["vs_deep"]["score"])
        if teacher_stop(scores):
            summary["teacher_stopped"] = {"mark": k, "reason": "plateau", "scores": scores}
        elif k == TEACHER_MAX:
            summary["teacher_stopped"] = {"mark": k, "reason": "ceiling", "scores": scores}
        save()
        if "teacher_stopped" in summary:
            break
    if summary["teacher"]:
        best = max(range(1, len(scores)), key=lambda j: (scores[j], j))
        net = Path(summary["teacher"][tag(best)]["net"])
        fresh = [evaluate(f"teacher-best-{tag(best)}-vs-deep-{s}", f"mlp:{net}", DEEP, s) for s in FRESH]
        pick = e.pooled(fresh)
        summary["teacher_picked"] = {"mark": best, "net": str(net), "sha256": e.digest(net), "fresh_vs_deep": pick,
                                     "verdict": verdict(pick, magiclp_fresh)}
        save()
    status(root, "complete", failed=summary["failed"], exploit=summary.get("exploit_reading"),
           teacher=summary.get("teacher_picked", {}).get("verdict"))
    return 0


def write_result(root: Path, summary: dict, magiclp_e11: dict) -> None:
    fmt = lambda p: f"{p['score']:.3f} ± {p['se']:.3f}" if p else ""  # noqa: E731
    num = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else ""  # noqa: E731
    lines = ["# E12: MagicLP robustness, exploiter and frozen teacher", "",
             f"MagicLP (E11 best soup) vs {DEEP}, E11 heldout seeds: {fmt(magiclp_e11)}", "",
             "## A. MagicLP against opponents it never trained with (heldout-64)", "",
             "| opponent | seed | MagicLP score |", "|---|---|---|"]
    for name, row in summary["reports"].items():
        if name.startswith("robust-"):
            label = name.removeprefix("robust-").removesuffix(f"-{row['seed']}")
            lines.append(f"| {label} | {row['seed']} | {row['score']:.3f} ± {row['paired_se']:.3f} |")
    for name, why in summary["errors"].items():
        lines.append(f"| {name} | | not run: {why} |")
    if "magiclp_fresh_vs_deep" in summary["robust"]:
        lines += ["", f"MagicLP vs {DEEP} on fresh seeds {FRESH}: {fmt(summary['robust']['magiclp_fresh_vs_deep'])}"]
    for phase, letter, opponent, other in (("exploit", "X", "magiclp", "deep"), ("teacher", "F", "deep", "magiclp")):
        title = "B. Exploiter trained only against MagicLP" if phase == "exploit" else "C. Frozen MagicLP teacher"
        lines += ["", f"## {title}", "",
                  f"| mark | decisions/seed | {letter} vs {opponent} | S31 / S47 vs {opponent} | {letter} vs {other} |",
                  "|---|---|---|---|---|"]
        for key, row in summary[phase].items():
            seeds = " / ".join(num(row.get(f"S{s}_vs_{opponent}")) for s in SEEDS)
            lines.append(f"| {int(key[1:])} | {row['decisions_per_seed']:,} | {fmt(row.get(f'vs_{opponent}'))} | "
                         f"{seeds} | {num(row.get(f'vs_{other}'))} |")
    if "exploit_reading" in summary:
        lines += ["", f"Exploiter reading (fixed before launch): {summary['exploit_reading']}."]
    if "teacher_stopped" in summary:
        lines += ["", f"Teacher stopped after mark {summary['teacher_stopped']['mark']} "
                      f"({summary['teacher_stopped']['reason']})."]
    if "teacher_picked" in summary:
        p = summary["teacher_picked"]
        v = p["verdict"]
        lines += ["", f"Best teacher mark {p['mark']}: fresh seeds vs {DEEP} {fmt(p['fresh_vs_deep'])}; "
                      f"minus MagicLP's fresh score {v['diff']:+.3f} ± {v['se']:.3f} (z {v['z']:.2f}): "
                      + ("beats MagicLP." if v["beats_magiclp"] else "does not beat MagicLP.")]
    if summary["failed"]:
        lines += ["", f"Stopped runs: {json.dumps(summary['failed'])}"]
    lines += ["", "1,000 mirrored deals per report; pooled rows average heldout seeds 770M and 780M."]
    (root / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
