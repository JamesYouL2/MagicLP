"""Does changing how many games each set gets beat an even split? (E56)

Every arm goes on from the plan's start with train_multi.py on all of the plan's sets, at the same time and for the same
hours, each held to its own logical CPUs. They differ only in the games each set gets in an update, set again before
every round: `even` never changes, `weak` gives more to the sets with the lowest score against Deep, `improving` more to
the sets that gained most per game over the last rounds. At the end every arm plays Deep raw on every set, and an arm's
score is the plain mean over the sets. Rerun to resume.

    python mix.py --plan plans/e56.json --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16] [--smoke]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from beat_deep import gain  # noqa: E402
from confirm_budget import fold  # noqa: E402
from opponents import call, cpus, late, mean_gain, prepare_start, prune, valid  # noqa: E402
from race import ACTOR, KNOWLEDGE, digest, write_json  # noqa: E402
from sixset import POD, RECIPE  # noqa: E402


def deal(weights: dict[str, float], games: int, least: int, most: int) -> dict[str, int]:
    """`games` split in proportion to `weights`, in whole games, no set under `least` or over `most`."""
    if not least * len(weights) <= games <= most * len(weights):
        raise SystemExit(f"{games} games do not fit {len(weights)} sets at {least} to {most} each")
    total, n = sum(weights.values()), {s: least for s in weights}
    for _ in range(games - least * len(weights)):
        n[max((s for s in weights if n[s] < most), key=lambda s: games * weights[s] / total - n[s])] += 1
    return n


def weak_weights(scores: dict[str, float]) -> dict[str, float]:
    """Double the games for each standard deviation a set's score lies below the mean of the sets, half above it."""
    mean = sum(scores.values()) / len(scores)
    sd = (sum((x - mean) ** 2 for x in scores.values()) / (len(scores) - 1)) ** 0.5
    return {s: 2 ** ((mean - x) / sd) if sd else 1.0 for s, x in scores.items()}


def improving_weights(rates: dict[str, dict]) -> dict[str, float]:
    """The same doubling for each standard deviation a set's gain per game lies above the mean of the sets, counting only
    what noise does not explain. `rates` holds each set's gain per game and its SE. The spread the SEs do not explain is
    the real one (var); a set's lead is shrunk by var / (var + SE^2). Without a real spread every weight is 1: even."""
    n = len(rates)
    mean = sum(r["rate"] for r in rates.values()) / n
    var = sum((r["rate"] - mean) ** 2 for r in rates.values()) / (n - 1) - sum(r["se"] ** 2 for r in rates.values()) / n
    if var <= 0:
        return {s: 1.0 for s in rates}
    return {s: 2 ** (var ** 0.5 * (r["rate"] - mean) / (var + r["se"] ** 2)) for s, r in rates.items()}


def total(reports: dict[str, dict]) -> dict:
    """The plain mean over the sets, each counted once; the goal is met when it is clearly above one half."""
    n = len(reports)
    score, se = sum(r["score"] for r in reports.values()) / n, sum(r["paired_se"] ** 2 for r in reports.values()) ** 0.5 / n
    return {"score": score, "paired_se": se, "goal": score - 2 * se > 0.5}


def write_result(out: Path, plan: dict, summary: dict) -> None:
    cell = lambda r: f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else ""  # noqa: E731
    names, arms = list(plan["train"]), list(plan["arms"])
    head, line = " | ".join(names), "---|" * len(names)
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "", "## Games per set in an update", "",
             f"| round | arm | {head} |", "|---|---|" + line]
    lines += [f"| {k.replace(':', ' | ')} | " + " | ".join(str(n[s]) for s in names) + " |" for k, n in summary["games"].items()]
    lines += ["", "## Training, and each round's net against the start", "",
              f"| round | arm | updates | hours | calls played again after a stall | engine faults | alarms | {head} | mean |",
              "|---|---|---|---|---|---|---|" + line + "---|"]
    for x in summary["rounds"].values():
        lines.append(f"| {x['round']} | {x['arm']} | {x['updates']:,} | {x['hours']:.2f} | {x['hung']} | {x['faults']} | "
                     f"{', '.join(x['alarms'])} | " + " | ".join(f"{x['track'][s]['score']:.3f}" for s in names)
                     + f" | {total(x['track'])['score']:.4f} |")
    lines += ["", f"## Raw against {plan['deep']} (fresh seed {plan['fresh'][0]:,}, {plan['pairs']:,} pairs a set)", "",
              "| set | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    lines += [f"| {s} | " + " | ".join(cell(summary["reports"].get(f"{a}:{s}")) for a in arms) + " |" for s in names]
    if summary["total"]:
        t = summary["total"]
        lines.append("| **mean of all sets** | " + " | ".join(
            f"{t[a]['score']:.4f} ± {t[a]['paired_se']:.4f}" if a in t else "" for a in arms) + " |")
        lines += ["", *(f"- {a} minus {plan['baseline']}: {g['gain']:+.4f} ± {g['paired_se']:.4f}" for a, g in summary["gain"].items()),
                  "", f"Beats {plan['deep']} on the mean of all sets: " + (", ".join(a for a in t if t[a]["goal"]) or "none") + "."]
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    if "call" in summary:
        lines.append(f"**Call: {summary['call']}.**")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--plan", "--kit", "--decklogic", "--runs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="two two-minute rounds, a snapshot per update, 4-pair matches")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = json.loads(Path(args.plan).read_text())
    if args.smoke:  # a trial must not touch the fresh deals
        plan = {**plan, "rounds": 2, "round_hours": 1 / 30, "snapshot_every": 1, "pairs": 4, "fresh": plan["track"],
                "arms": {a: {**x, "track_pairs": 4} for a, x in plan["arms"].items()}}
    names, home, arms, every = list(plan["train"]), plan["start"]["home"], list(plan["arms"]), plan["snapshot_every"]
    actor = kit / ACTOR
    kit_manifest = json.loads((kit / "manifest.json").read_text())
    if kit_manifest["simulator"] != plan["simulator"]:
        raise SystemExit(f"the kit is for {kit_manifest['simulator'][:9]}, the plan for {plan['simulator'][:9]}")
    pack = {s: dl / f"etl/sim/sim_{s}.json.gz" for s in names}
    decks = {s: runs / plan["train"][s]["pool"] for s in names}
    pod = {s: runs / plan["train"][s]["pod"] for s in names}
    for s in names:
        if digest(decks[s]) != plan["train"][s]["pool_sha256"] or digest(pod[s]) != plan["train"][s]["pod_sha256"]:
            raise SystemExit(f"{s}: the decks are not the plan's")
    start, begin = runs / plan["start"]["run"], plan["start"]["iteration"]
    if json.loads((start / "state.json").read_text())["iteration"] != begin:
        raise SystemExit(f"{start} is not at update {begin}")
    known = json.loads((runs / plan["start"]["scores"]["run"] / "summary.json").read_text())["reports"]
    against_deep = {s: known[f"{plan['start']['scores']['net']}:{s}"]["score"] for s in names}
    for folder in ("nets", "evals", "init/pool"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": kit_manifest, "recipe": RECIPE, "start_against_deep": against_deep,
              "input_sha256": {str(p): digest(p) for p in (*pack.values(), *decks.values(), *pod.values(), start / "ckpt.pt",
                                                           start / "state.json")},
              "source_sha256": {p.name: digest(p) for p in (Path(__file__).resolve(), HERE / "opponents.py",
                                HERE / "beat_deep.py", HERE / "confirm_budget.py", HERE / "sixset.py",
                                HERE.parent / "mechanics.json", *sorted(HERE.parent.glob("*.py")))}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)

    import train_multi  # noqa: E402

    tables = {}
    for s in names:
        with gzip.open(pack[s]) as handle:
            tables[s] = train_multi.feature_table(json.load(handle), [], v2=plan["start"]["features"] == "v2")
    init = out / "init"
    prepare_start(plan, actor, start, init, names, pack, decks, tables)
    for arm in arms:
        if not (out / arm / "state.json").exists():
            (out / arm).mkdir(exist_ok=True)
            (out / arm / "ckpt.pt").write_bytes((init / "ckpt.pt").read_bytes())
            (out / arm / "state.json").write_text((init / "state.json").read_text())

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "games": {}, "rounds": {}, "reports": {}, "total": {}, "gain": {}}
    pair_scores = lambda tag, s: json.loads((out / "evals" / f"{tag}-{s}.json").read_text())["pair_scores"]  # noqa: E731

    def save() -> None:
        done = [a for a in arms if all(f"{a}:{s}" in summary["reports"] for s in names)]
        base = plan["baseline"]
        summary["total"] = {a: total({s: summary["reports"][f"{a}:{s}"] for s in names}) for a in done}
        summary["gain"] = {a: mean_gain([gain(pair_scores(a, s), pair_scores(base, s)) for s in names])
                           for a in done if a != base and base in done}
        if done == arms:
            summary["call"] = call(plan, {a: summary["total"][a]["score"] for a in arms}, summary["gain"])
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    def match(tag: str, s: str, a: Path, b: str, pairs: int, seed: int) -> dict:
        report = out / "evals" / f"{tag}-{s}.json"
        if not report.exists():
            print(json.dumps({"state": "match", "tag": tag, "set": s, "pairs": pairs}), flush=True)
            subprocess.run([str(actor), "eval", "--pack", str(pack[s]), "--decks", str(pod[s]), "--a", f"mlp:{a}", "--b", b,
                            "--knowledge", KNOWLEDGE, "--workers", str(args.workers), "--pairs", str(pairs), "--limit",
                            str(pairs), "--seed", str(seed), "--out", str(report.with_suffix(""))], check=True,
                           stdout=subprocess.DEVNULL, timeout=plan["eval_timeout_s"])
        r = json.loads(report.read_text())
        t = r["totals"]
        if not valid(r, plan["engine"], pairs, plan["max_faulted_games"]):
            raise SystemExit(f"Invalid report {report}")
        return {"score": r["score"], "paired_se": r["paired_se"], "pairs": pairs, "capped": t.get("capped", 0),
                "faulted": t.get("invalid", 0) + t.get("internal", 0)}

    def nets_of(tag: str, pool: Path, last: int) -> dict[str, Path]:
        folder = out / "nets" / tag
        folder.mkdir(exist_ok=True)
        # A trial snapshots every update, so its first ones do not follow on from the start's, 25 apart.
        snaps = late([init / "pool", pool], last, None if args.smoke else every)
        return {s: fold(snaps, tables[s], home, folder / f"{s}.bin") for s in names}

    def weights(arm: str, r: int) -> dict[str, float]:
        """What the arm knows before round r. A round's scores are against the start, on the same deals every round."""
        mix, last = plan["arms"][arm]["mix"], summary["rounds"].get(f"{r - 1}:{arm}")
        if mix == "weak":
            return weak_weights({s: against_deep[s] + (last["track"][s]["score"] - 0.5 if last else 0) for s in names})
        if mix == "improving" and last:
            back = r - 1 - plan["window"]
            before = summary["rounds"][f"{back}:{arm}"] if back > 0 else None
            rates = {}
            for s in names:
                now = pair_scores(f"{arm}-r{r - 1}-vs-start", s)
                g = gain(now, pair_scores(f"{arm}-r{back}-vs-start", s) if before else [0.5] * len(now))
                played = last["games"][s] - (before["games"][s] if before else 0)
                rates[s] = {"rate": g["gain"] / played, "se": g["paired_se"] / played}
            return improving_weights(rates)
        return {s: 1.0 for s in names}

    def command(arm: str, r: int, mine: list[int]) -> list[str]:
        cmd = ["taskset", "-c", ",".join(map(str, mine)), sys.executable, "-u", str(HERE.parent / "train_multi.py"),
               "--actor", str(actor), "--work", str(out / arm), "--init", "unused", "--eval-decks", str(kit / POD),
               "--features", plan["start"]["features"], "--iters", "1000000", "--max-seconds",
               str(r * plan["round_hours"] * 3600), "--games", str(plan["games"]), "--shares",
               ",".join(str(summary["games"][f"{r}:{arm}"][s]) for s in names), "--seed", str(plan["seed"]),
               "--workers", str(plan["workers_per_set"]), "--threads", str(len(mine)), "--snapshot-every", str(every),
               "--actor-timeout", str(plan["actor_timeout_s"]), "--parallel-sets", *RECIPE]
        for s in names:
            cmd += ["--set", f"{s}={pack[s]}:{decks[s]}"]
        return cmd

    first = nets_of("start", init / "pool", begin if args.smoke else begin - begin % every)
    for r in range(1, plan["rounds"] + 1):
        left = [a for a in arms if f"{r}:{a}" not in summary["rounds"]]
        for arm in left:
            if f"{r}:{arm}" not in summary["games"]:
                summary["games"][f"{r}:{arm}"] = deal(weights(arm, r), plan["games"], *plan["games_range"])
        if left:
            save()
            print(json.dumps({"state": "training", "round": r, "games": {a: summary["games"][f"{r}:{a}"] for a in left}}), flush=True)
            running = []
            for arm in left:
                with (out / f"{arm}.log").open("ab") as log:
                    running.append(subprocess.Popen(command(arm, r, cpus(plan, r)[arm]), stdout=log, stderr=subprocess.STDOUT,
                                                    env={**os.environ, "OMP_WAIT_POLICY": plan["omp_wait_policy"]}))
            failed = [a for a, p in zip(left, running) if p.wait()]
            if failed:
                raise SystemExit(f"round {r}: {', '.join(failed)} stopped; see its log")
        for arm in left:  # the machine is free again: score the round
            work = out / arm
            rows = [json.loads(x) for x in (work / "metrics.jsonl").read_text().splitlines()]
            state = json.loads((work / "state.json").read_text())
            at = state["iteration"] - state["iteration"] % every
            made = nets_of(f"{arm}-r{r}", work / "pool", at)
            track = {s: match(f"{arm}-r{r}-vs-start", s, made[s], f"mlp:{first[s]}", plan["arms"][arm]["track_pairs"],
                              plan["track"][0]) for s in names}
            summary["rounds"][f"{r}:{arm}"] = {
                "round": r, "arm": arm, "updates": len(rows), "hours": state["seconds"] / 3600, "net_update": at,
                "games": {s: sum(x["per_set"][s]["games"] for x in rows) for s in names},
                "decisions": sum(x["recorded"] for x in rows), "hung": sum(sum(x["hung"].values()) for x in rows),
                "faults": sum(x["invalid"] for x in rows), "alarms": sorted({a for x in rows for a in x["alarms"]}), "track": track}
            prune(work / "pool", {Path(p).name for p in state["pool"]}, home)
            save()

    for s in names:
        for a in arms:
            net = out / "nets" / f"{a}-r{plan['rounds']}" / f"{s}.bin"
            summary["reports"][f"{a}:{s}"] = match(a, s, net, plan["deep"], plan["pairs"], plan["fresh"][0])
            save()
    print(json.dumps({"state": "done", "call": summary["call"], "total": summary["total"], "gain": summary["gain"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
