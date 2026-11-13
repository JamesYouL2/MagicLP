"""E13: late branches from the E11 plateau, read against MagicLP and a matched control.

E11's two long PPO runs (seeds 31 and 47) stopped at mark 9 (22.5M recorded decisions per
seed) on a plateau rule whose threshold was close to its noise. E13 resumes both runs from
that point, optimizer, reference net, opponent pool and gauntlet standings included, once
per arm, and trains every arm MARKS more marks with no early stop:

- `control`: E11's recipe unchanged. It is also the training-length test.
- `lrdown`: the learning-rate cap cut from 3e-4 to 1e-4 (DeepStruggle R46's first step).
  E11 ran at the cap on every update; the optimizer state carries 3e-4 into the first
  update, and the adaptive rule clamps it from the second on.
- `fullbatch`: one optimizer step per epoch over the whole update (minibatch 16,384 against
  about 9,700 decisions per update), where E11 took five steps of 2,048 (DeepStruggle R47:
  fewer, less noisy steps at the same rate). A 4x minibatch would leave a 1,500-decision
  tail step here, so the arm takes the whole batch.
- `gap`: the logit-gap penalty at coefficient 1e-3, gap 7 (DeepStruggle R34's setting).
  Before launch 63% of the mark-9 nets' non-top offered actions sat more than 7 logits
  below the top one and half of all decisions had a top action above 0.99.

Each arm copies E11's run directory state (checkpoint, metrics, the pool's snapshots) into
its own directory and continues under the same training seed, so every arm starts from the
same net on the same games. Nothing under E11 is written.

At each mark an arm's net A_j is the soup of its two seeds' SWAs (last four 25-update
snapshots at or before the mark). Tracking reports on heldout-64, seeds 770M/780M: A_j
against MagicLP (both seeds), against deep-format-v20 (770M), and each treatment against
the control's soup of the same mark (both seeds). Mark 0 reads E11's mark-9 soup.

The verdict is read once, at the last mark, on seeds 810M/820M that picked nothing before
(MagicLP itself was picked on 770M/780M, which favours it there). Fixed before launch:

- A treatment wins if its soup against the control's soup scores above 0.5 by more than two
  pooled standard errors and above 0.5 on both seeds.
- Longer training pays if the control's soup clears the same rule against E11's mark-9 soup.

Scores against MagicLP and Deep v20 on the same seeds are reported beside both, as
description. 1,000 mirrored deals per report. An arm whose run stops on a health rule
writes `failed.json` and is dropped; the others continue. Rerun the same command to resume.

    & C:/Users/simwork/work/venv/Scripts/python.exe -u C:/Users/simwork/work/e13/ppo_branch.py --detach

Deploy beside `ppo.py`, `ppo_long.py` and `source/` (as for E12, with this branch's
learn.py, which adds the gap penalty). E11's actor build, decks and card table are reused.

E14 (`--exp e14`, its own root) is the same experiment one step on. E13's `lrdown` and
`fullbatch` both won (0.548 against the control on the fresh seeds) and both were still
rising at mark 10; `gap` and longer training at E11's recipe did not win. Both winners make
each update move the net less, so E14 asks whether moving it less again pays. It resumes
E13's two `lrdown` runs at their mark 10 (47.5M decisions per seed, E14's mark 0) for ten
more marks:

- `control`: `lrdown` unchanged (cap 1e-4). Its read against E13's mark-10 `lrdown` soup is
  the training-length test: is `lrdown` still improving?
- `both`: `lrdown` plus `fullbatch`, the two E13 winners together (a fifth of the steps).
- `lrdown2`: the cap cut again, to 3e-5 (DeepStruggle R46's second step).

Tracking seeds, MagicLP and Deep v20 are as in E13; the verdict seeds are 830M/840M, which
have picked nothing (810M/820M chose `lrdown` as the base).

    & C:/Users/simwork/work/venv/Scripts/python.exe -u C:/Users/simwork/work/e14/ppo_branch.py --exp e14 --detach
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppo_long as e  # noqa: E402  (shared helpers: mark_iteration, swa_parts, pooled, unhealthy, ...)

DEEP = "deep-format-v20"
GAUNTLET = f"{DEEP}@format-pool-v1"
SEEDS = (31, 47)
MARK = 2_500_000
BRANCH = 9  # E11's last mark: the branch point
BRANCH_SLACK = 100_000  # an E11 run ends within one update (about 10k decisions) of the mark
MARKS = 10
SNAPSHOT_EVERY = 25
LATE = 4
ITERS = 40_000
PAIRS = 1000
HELDOUT = (770000000, 780000000)
FRESH = (810000000, 820000000)
CONTROL = "control"
ARMS = {
    CONTROL: [],
    "lrdown": ["--lr-max", "0.0001"],
    "fullbatch": ["--minibatch", "16384"],
    "gap": ["--gap-coef", "0.001", "--gap", "7"],
}
WIN_SE = 2.0
EXPERIMENT = "e13"
TITLE = "E13: late branches from the E11 plateau"
BASE_TEXT = "E11's mark-9 soup"
LRDOWN = ARMS["lrdown"]
E14 = {
    "EXPERIMENT": "e14",
    "TITLE": "E14: smaller steps from E13's lrdown runs",
    "BASE_TEXT": "E13's mark-10 lrdown soup",
    "BRANCH": 19,  # E11's 9 marks and E13's 10
    "FRESH": (830000000, 840000000),
    "ARMS": {CONTROL: [*LRDOWN], "both": [*LRDOWN, *ARMS["fullbatch"]], "lrdown2": ["--lr-max", "0.00003"]},
}
E14_SOURCE = ("lrdown", 10)  # the E13 arm and mark E14 resumes
STAT_KEYS = ("lr", "kl", "entropy", "clip_frac", "steps", "gap_share", "gap_loss", "learn_s", "act_s")
SOURCES = ("train", "net", "learn", "shard", "compatibility", "health", "aux_heads", "average", "bc",
           "card_features")


# ---- pure helpers (tested in test_ppo_branch.py without torch) ----

def configure(name: str) -> None:
    """Select the experiment. The module's constants are E13's; E14 rebinds the ones it changes."""
    if name == "e14":
        globals().update(E14)
    elif name != "e13":
        raise ValueError(f"unknown experiment {name}")


def tag(j: int) -> str:
    return f"k{j:02d}"


def budget(j: int) -> int:
    """Recorded decisions per seed at mark j, everything before the branch point included."""
    return (BRANCH + j) * MARK


def branch_point(recorded: list[int], iteration: int) -> int:
    """The decisions of a source run that is safe to branch: its metrics match its saved state
    and it stopped at mark BRANCH, not short of it and not past it."""
    if len(recorded) != iteration:
        raise RuntimeError(f"{len(recorded)} metric rows but the saved state is at update {iteration}")
    total = sum(recorded)
    if not BRANCH * MARK <= total < BRANCH * MARK + BRANCH_SLACK:
        raise RuntimeError(f"the run holds {total} decisions, not mark {BRANCH} ({BRANCH * MARK})")
    return total


def rebased(state: dict, pool_dir: Path) -> dict:
    """The saved training state with its opponent pool pointing at the branch's own copies."""
    return {**state, "pool": [str(pool_dir / Path(p.replace("\\", "/")).name) for p in state["pool"]]}


def plan(j: int, arms: list[str]) -> list[dict]:
    """Mark j's reports for the arms still running. Net names: an arm, magiclp, deep, base."""
    def task(a, b, seed):
        return {"a": a, "b": b, "seed": seed}
    if j == 0:
        return [task("base", "magiclp", s) for s in HELDOUT] + [task("base", "deep", HELDOUT[0])]
    out = []
    for seeds, deep_seeds in ((HELDOUT, HELDOUT[:1]), *([(FRESH, FRESH)] if j == MARKS else [])):
        for arm in arms:
            out += [task(arm, "magiclp", s) for s in seeds]
            out += [task(arm, "deep", s) for s in deep_seeds]
            if arm != CONTROL and CONTROL in arms:
                out += [task(arm, CONTROL, s) for s in seeds]
    if j == MARKS and CONTROL in arms:
        out += [task(CONTROL, "base", s) for s in FRESH]
    return out


def report_name(j: int, t: dict) -> str:
    return f"m{j:02d}-{t['seed']}-{t['a']}-vs-{t['b']}"


def wins(rows: list[dict]) -> dict | None:
    """The fixed rule: above 0.5 by more than WIN_SE pooled standard errors and on every seed."""
    got = e.pooled(rows)
    if got is None:
        return None
    return {**got, "seeds": [r["score"] for r in rows],
            "wins": got["score"] - WIN_SE * got["se"] > 0.5 and all(r["score"] > 0.5 for r in rows)}


def block_stats(rows: list[dict], lo: int, hi: int) -> dict:
    """Medians over the updates that started with at least `lo` and fewer than `hi` decisions recorded."""
    done, block = 0, []
    for row in rows:
        if lo <= done < hi:
            block.append(row)
        done += row.get("recorded", 0)
    out = {"updates": len(block)}
    for key in STAT_KEYS:
        values = [r[key] for r in block if isinstance(r.get(key), (int, float)) and r[key] == r[key]]
        if values:
            out[key] = statistics.median(values)
    return out


# ---- effects ----

def detach(root: Path) -> None:
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               *[a for a in sys.argv[1:] if a != "--detach"]]
    with (root / f"{EXPERIMENT}.log").open("ab") as out, (root / f"{EXPERIMENT}.err").open("ab") as err:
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


def branch(src: Path, dst: Path) -> None:
    """Copy a source run's resumable state into a new run directory. `src` is only read."""
    if (dst / "branch.json").exists():
        return
    state = json.loads((src / "train" / "state.json").read_text())
    decisions = branch_point([r["recorded"] for r in e.metrics(src / "train")], state["iteration"])
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "train" / "pool").mkdir(parents=True)
    shutil.copytree(src / "control", tmp / "control")
    for name in ("ckpt.pt", "metrics.jsonl"):
        shutil.copy2(src / "train" / name, tmp / "train" / name)
    for snap in state["pool"]:
        shutil.copy2(snap, tmp / "train" / "pool" / Path(snap.replace("\\", "/")).name)
    e.write_json(tmp / "train" / "state.json", rebased(state, dst / "train" / "pool"))
    e.write_json(tmp / "branch.json", {"source": str(src), "iteration": state["iteration"], "decisions": decisions,
                                       "ckpt_sha256": e.digest(src / "train" / "ckpt.pt")})
    os.replace(tmp, dst)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--e11", default="C:/Users/simwork/work/e11")
    parser.add_argument("--e13", default="C:/Users/simwork/work/e13", help="E14 only: the finished E13 root")
    parser.add_argument("--exp", choices=("e13", "e14"), default="e13")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--train", nargs=4, metavar=("RUN_DIR", "SEED", "BUDGET", "ARM"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, e11, e13 = Path(args.root), Path(args.e11), Path(args.e13)
    configure(args.exp)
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
    if EXPERIMENT == "e14":
        arm, mark = E14_SOURCE
        base = e13 / "nets" / f"{arm}-{tag(mark)}.bin"
        runs = {seed: e13 / arm / f"seed-{seed}" for seed in SEEDS}
    else:
        base = e11 / "nets" / f"L-{tag(BRANCH)}.bin"
        runs = {seed: e11 / "long" / f"seed-{seed}" for seed in SEEDS}
    e11_summary = json.loads((e11 / "summary.json").read_text())
    clone = e11 / "clone" / e11_summary["clone"]["picked"]
    init = (clone / "bc.pt", clone / "bc-ep6.bin")  # E11's own start: each copied control/ must match it
    flags = {arm: ["--ref-refresh", "25", "--decks", str(decks / "pool-all.json"), *extra] for arm, extra in ARMS.items()}
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(root))
    import average  # noqa: E402
    import ppo  # noqa: E402

    if args.train:  # one run per child process: fresh `train` module state and CUDA context
        run_dir, seed, target, arm = args.train
        ppo.main(Path(run_dir), base=root, source=source, seed=int(seed), decision_budget=int(target),
                 iters=ITERS, snapshot_every=SNAPSHOT_EVERY, eval_limit=PAIRS, late_count=LATE, eval_seeds=(),
                 extra=flags[arm], repo=repo, init=init, card_features=table, gauntlet=GAUNTLET,
                 budget_may_grow=True)
        return 0

    # ---- prepare: identities and the frozen manifest ----
    if e.digest(magiclp) != e11_summary["picked"]["sha256"]:
        raise RuntimeError("e11/nets/best.bin is not E11's picked soup")
    inputs = {str(p): e.digest(p) for p in [actor_bin, pack, table, heldout, decks / "pool-all.json", magiclp, base,
                                            *init, *(run / "train" / "ckpt.pt" for run in runs.values())]}
    sources = {p.name: e.digest(p) for p in [*(source / f"{m}.py" for m in SOURCES), root / "ppo.py",
                                             root / "ppo_long.py", Path(__file__).resolve()]}
    frozen = {"experiment": EXPERIMENT, "deep": DEEP, "gauntlet": GAUNTLET, "flags": flags, "seeds": list(SEEDS), "mark": MARK,
              "branch": BRANCH, "branch_slack": BRANCH_SLACK, "marks": MARKS, "snapshot_every": SNAPSHOT_EVERY,
              "late": LATE, "iters": ITERS, "pairs": PAIRS, "heldout": list(HELDOUT), "fresh": list(FRESH),
              "win_se": WIN_SE, "knowledge": "format-pool-v1", "input_sha256": inputs, "source_sha256": sources}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen configuration, inputs or source changed; use a new root")
    e.write_json(manifest, frozen)

    nets_dir = root / "nets"
    nets_dir.mkdir(exist_ok=True)
    summary = {"marks": {}, "training": {arm: {} for arm in ARMS}, "failed": {}, "verdicts": {}, "reports": {}}

    def save() -> None:
        e.write_json(root / "summary.json", summary)
        write_result(root, summary)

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
            raise RuntimeError(f"Invalid report {path}")
        row = {"a": a, "b": b, "seed": seed, "score": report["score"], "paired_se": report["paired_se"],
               "capped": totals.get("capped", 0), "wall_s": report.get("driver_wall_s")}
        summary["reports"][name] = row
        return row

    def train(run_dir: Path, seed: int, target: int, arm: str) -> Path | None:
        if (run_dir / "failed.json").exists():
            return None
        done = run_dir / "summary.json"
        if not (done.exists() and json.loads(done.read_text()).get("decision_target", 0) >= target):
            status(root, "training", arm=arm, run=str(run_dir), seed=seed, budget=target)
            started = time.time()
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(root), "--e11", str(e11),
                       "--e13", str(e13), "--exp", EXPERIMENT, "--train", str(run_dir), str(seed), str(target), arm]
            code = subprocess.run(command).returncode
            if code:
                why = e.unhealthy(e.metrics(run_dir / "train"))
                if why is None:
                    raise subprocess.CalledProcessError(code, command)
                e.write_json(run_dir / "failed.json", why)
                return None
            with open(run_dir / "timing.jsonl", "a") as handle:
                handle.write(json.dumps({"budget": target, "driver_wall_s": time.time() - started}) + "\n")
        return run_dir / "train"

    def soup(parts: list[Path], out: Path) -> Path:
        if not out.exists():
            header, mean = average.average(parts)
            tmp = out.with_suffix(".tmp")
            average.write_weights(tmp, header, mean)
            os.replace(tmp, out)
            e.write_json(out.with_suffix(".json"), {"inputs": [{"path": str(p), "sha256": e.digest(p)} for p in parts],
                                                    "output_sha256": e.digest(out)})
        return out

    def swa(train_dir: Path, target: int, out: Path) -> Path:
        if not out.exists():
            upto = e.mark_iteration([r["recorded"] for r in ppo.completed_metrics(train_dir)], target)
            if upto is None:
                raise RuntimeError(f"{train_dir} never reached {target} decisions")
            soup(e.swa_parts(list((train_dir / "pool").glob("snap-*.bin")), upto), out)
        return out

    # ---- marks ----
    alive = list(ARMS)
    for j in range(0, MARKS + 1):
        nets = {"magiclp": f"mlp:{magiclp}", "deep": DEEP, "base": f"mlp:{base}"}
        for arm in list(alive) if j else []:
            parts, stats = [], {}
            for seed in SEEDS:
                run = root / arm / f"seed-{seed}"
                run.parent.mkdir(exist_ok=True)
                branch(runs[seed], run)
                trained = train(run, seed, budget(j), arm)
                if trained is None:
                    summary["failed"][arm] = {"run": str(run), "mark": j,
                                              **json.loads((run / "failed.json").read_text())}
                    alive.remove(arm)
                    break
                parts.append(swa(trained, budget(j), nets_dir / f"{arm}-s{seed}-{tag(j)}.bin"))
                stats[f"seed-{seed}"] = block_stats(e.metrics(trained), budget(j - 1), budget(j))
            else:
                nets[arm] = f"mlp:{soup(parts, nets_dir / f'{arm}-{tag(j)}.bin')}"
                summary["training"][arm][tag(j)] = stats
            save()
        if not alive:
            break
        tasks = plan(j, alive)
        for n, task in enumerate(tasks):
            name = report_name(j, task)
            status(root, "evaluating", mark=j, done=n, total=len(tasks), report=name)
            evaluate(name, nets[task["a"]], nets[task["b"]], task["seed"])
        row = {"decisions_per_seed": budget(j)}
        for a, b in sorted({(t["a"], t["b"]) for t in tasks}):
            for label, seeds in (("", HELDOUT), ("fresh_", FRESH)):
                got = [summary["reports"][report_name(j, t)] for t in tasks
                       if (t["a"], t["b"]) == (a, b) and t["seed"] in seeds]
                if got:
                    row[f"{label}{a}_vs_{b}"] = e.pooled(got)
        summary["marks"][tag(j)] = row
        if j == MARKS:
            fresh = lambda a, b: [summary["reports"][report_name(j, t)] for t in tasks  # noqa: E731
                                  if (t["a"], t["b"]) == (a, b) and t["seed"] in FRESH]
            if CONTROL in alive:
                summary["verdicts"]["longer_training"] = wins(fresh(CONTROL, "base"))
                for arm in alive:
                    if arm != CONTROL:
                        summary["verdicts"][arm] = wins(fresh(arm, CONTROL))
        save()
    status(root, "complete", failed=summary["failed"], marks=len(summary["marks"]),
           verdicts={k: v and v["wins"] for k, v in summary["verdicts"].items()})
    return 0


def write_result(root: Path, summary: dict) -> None:
    fmt = lambda p: f"{p['score']:.3f} ± {p['se']:.3f}" if p else ""  # noqa: E731
    arms = list(ARMS)
    fresh_text = "/".join(f"{seed // 10**6}M" for seed in FRESH)
    lines = [f"# {TITLE}", "",
             f"Soup of both seeds' SWAs per arm. Tracking seeds 770M/780M; mark 0 is {BASE_TEXT}.", "",
             "## Against MagicLP", "", "| mark | decisions/seed | " + " | ".join(arms) + " |",
             "|---|---|" + "---|" * len(arms)]
    for key, row in summary["marks"].items():
        cells = [fmt(row.get(f"{arm}_vs_magiclp") or (row.get("base_vs_magiclp") if key == tag(0) and arm == CONTROL else None))
                 for arm in arms]
        lines.append(f"| {int(key[1:])} | {row['decisions_per_seed']:,} | " + " | ".join(cells) + " |")
    treatments = [arm for arm in arms if arm != CONTROL]
    lines += ["", "## Treatments against the control's soup of the same mark", "",
              "| mark | " + " | ".join(treatments) + " |", "|---|" + "---|" * len(treatments)]
    for key, row in summary["marks"].items():
        if key != tag(0):
            lines.append(f"| {int(key[1:])} | " + " | ".join(fmt(row.get(f"{arm}_vs_{CONTROL}")) for arm in treatments) + " |")
    lines += ["", "## Against deep-format-v20 (seed 770M)", "", "| mark | " + " | ".join(arms) + " |",
              "|---|" + "---|" * len(arms)]
    for key, row in summary["marks"].items():
        cells = [fmt(row.get(f"{arm}_vs_deep") or (row.get("base_vs_deep") if key == tag(0) and arm == CONTROL else None))
                 for arm in arms]
        lines.append(f"| {int(key[1:])} | " + " | ".join(cells) + " |")
    if summary["failed"]:
        lines += ["", f"Stopped arms: {json.dumps(summary['failed'])}"]
    last = summary["marks"].get(tag(MARKS))
    if summary["verdicts"] and last:
        lines += ["", f"## Verdict at mark {MARKS}, fresh seeds {fresh_text}", ""]
        for name, got in summary["verdicts"].items():
            if got is None:
                continue
            what = (f"control against {BASE_TEXT} (does longer training pay?)" if name == "longer_training"
                    else f"{name} against control")
            seeds = " / ".join(f"{s:.3f}" for s in got["seeds"])
            lines.append(f"- {what}: {fmt(got)} (seeds {seeds}): {'wins' if got['wins'] else 'does not win'}.")
        lines += ["", "Same seeds, description only:", ""]
        for arm in arms:
            if last.get(f"fresh_{arm}_vs_magiclp"):
                lines.append(f"- {arm}: vs MagicLP {fmt(last[f'fresh_{arm}_vs_magiclp'])}, "
                             f"vs Deep v20 {fmt(last.get(f'fresh_{arm}_vs_deep'))}.")
    lines += ["", "Heldout-64, 1,000 mirrored deals per report. The rule: above 0.5 by more than two pooled "
                  "standard errors and above 0.5 on both seeds."]
    (root / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
