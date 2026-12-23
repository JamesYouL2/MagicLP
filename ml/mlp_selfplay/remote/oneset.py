"""Train the six-set net on with every game on one set, to tell a lack of practice from sets that compete (E54).

Goes on from the start an earlier opponents.py run gave its arms, with train_multi.py and all games on the plan's set.
At the equal mark it has played as many games of that set as the six-set arm it is compared with; it then trains on to
the long mark. The start, the six-set arm and both marks play Deep v100 raw on the same fresh deals. Rerun to resume.

    python oneset.py --plan plans/e54.json --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16] [--smoke]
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
from opponents import SETS, late, prune, valid  # noqa: E402
from race import ACTOR, KNOWLEDGE, digest, write_json  # noqa: E402
from sixset import POD, RECIPE  # noqa: E402

NETS = ("start", "six", "equal", "long")
GAINS = (("equal", "six"), ("long", "start"), ("equal", "start"), ("six", "start"))


def equal_updates(plan: dict, six_updates: int) -> int:
    """Updates after which the one-set run has played the six-set arm's games of the set, to the nearest snapshot."""
    every = plan["snapshot_every"]
    n = round(six_updates * plan["six"]["games_per_set"] / plan["games"] / every) * every
    if not 0 < n < plan["long_updates"]:
        raise SystemExit(f"the equal mark, {n} updates, is not before the long mark, {plan['long_updates']}")
    return n


def call(gains: dict) -> str:
    beats = lambda g: g["gain"] > 2 * g["paired_se"]  # noqa: E731
    return "compete" if beats(gains["equal-six"]) else "practice" if beats(gains["long-start"]) else "stuck"


def write_result(out: Path, plan: dict, summary: dict) -> None:
    s, cell = plan["set"], lambda r: f"{r['score']:.4f} ± {r['paired_se']:.4f}"
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "", "## Training", "",
             f"| mark | new updates | {s} games | hours | decisions | games played again after a stall | "
             "updates with an invalid action | alarms |", "|---|---|---|---|---|---|---|---|"]
    for name, x in summary["marks"].items():
        lines.append(f"| {name} | {x['updates']:,} | {x['updates'] * plan['games']:,} | {x['hours']:.1f} | {x['decisions']:,} | "
                     f"{x['hung']} | {x['invalid_updates']} | {', '.join(x['alarms'])} |")
    lines += ["", f"The six-set arm ({plan['six']['run']} {plan['six']['arm']}) played "
              f"{summary['six_updates'] * plan['six']['games_per_set']:,} {s} games in {summary['six_updates']:,} updates.", "",
              f"## Raw against {plan['deep']} on {s} (fresh seed {plan['fresh'][0]:,}, {plan['pairs']:,} pairs)", "",
              "| net | score |", "|---|---|"]
    lines += [f"| {n} | {cell(summary['reports'][n])} |" for n in NETS if n in summary["reports"]]
    lines += ["", "| difference | paired |", "|---|---|"]
    lines += [f"| {k.replace('-', ' minus ')} | {g['gain']:+.4f} ± {g['paired_se']:.4f} |" for k, g in summary["gain"].items()]
    if "equal-vs-six" in summary["reports"]:
        lines += ["", f"Head to head, equal against six: {cell(summary['reports']['equal-vs-six'])}."]
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    if "call" in summary:
        lines.append(f"**Call: {summary['call']}.**")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--plan", "--kit", "--decklogic", "--runs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="marks after 2 and 4 updates, a snapshot per update, 4-pair matches")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan, sets = json.loads(Path(args.plan).read_text()), json.loads(SETS.read_text())
    begin, home, names, one = plan["start"]["iteration"], plan["start"]["home"], list(sets["train"]), plan["set"]
    arm, r = plan["six"]["arm"], plan["six"]["round"]
    six_run = runs / plan["six"]["run"]
    six_updates = json.loads((six_run / "summary.json").read_text())["rounds"][f"{r}:{arm}"]["net_update"] - begin
    marks = {"equal": begin + equal_updates(plan, six_updates), "long": begin + plan["long_updates"]}
    if args.smoke:  # on the tracking deals: a trial must not touch the fresh ones
        plan = {**plan, "snapshot_every": 1, "pairs": 4, "fresh": plan["track"]}
        marks = {"equal": begin + 2, "long": begin + 4}
    actor = kit / ACTOR
    kit_manifest = json.loads((kit / "manifest.json").read_text())
    if kit_manifest["simulator"] != plan["simulator"]:
        raise SystemExit(f"the kit is for {kit_manifest['simulator'][:9]}, the plan for {plan['simulator'][:9]}")
    pack = {s: dl / f"etl/sim/sim_{s}.json.gz" for s in names}
    decks = {s: runs / sets["decks_dir"] / sets["train"][s]["file"] for s in names}
    pod = runs / sets["decks_dir"] / sets["pods"][one]["file"]
    if any(digest(decks[s]) != sets["train"][s]["sha256"] for s in names) or digest(pod) != sets["pods"][one]["sha256"]:
        raise SystemExit("the decks are not the plan's")
    start, work = runs / plan["start"]["run"], out / "train"
    old = json.loads((start / "state.json").read_text())
    if old["iteration"] != begin:
        raise SystemExit(f"{start} is at update {old['iteration']}")
    for folder in ("nets", "evals", "train/pool"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    nets = {"start": runs / plan["start"]["nets"] / f"{one}.bin", "six": six_run / "nets" / f"{arm}-r{r}" / f"{one}.bin",
            **{m: out / "nets" / f"{m}.bin" for m in marks}}
    frozen = {"plan": plan, "marks": marks, "smoke": args.smoke, "kit": kit_manifest, "recipe": RECIPE,
              "input_sha256": {str(p.relative_to(p.parents[2])): digest(p) for p in
                               (*pack.values(), *decks.values(), pod, nets["start"], nets["six"], start / "ckpt.pt", start / "state.json")},
              "source_sha256": {p.name: digest(p) for p in (Path(__file__).resolve(), HERE / "opponents.py", HERE / "beat_deep.py",
                                HERE / "confirm_budget.py", HERE / "sixset.py", HERE.parent / "mechanics.json",
                                *sorted(HERE.parent.glob("*.py")))}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)

    import train_multi  # noqa: E402

    with gzip.open(pack[one]) as handle:
        table = train_multi.feature_table(json.load(handle), [], v2=plan["start"]["features"] == "v2")
    if not (work / "state.json").exists():  # the pool's paths are absolute: the start's snapshots stay where they are
        (work / "ckpt.pt").write_bytes((start / "ckpt.pt").read_bytes())
        write_json(work / "state.json", {**old, "seconds": 0})
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "six_updates": six_updates, "marks": {}, "reports": {}, "gain": {}}

    def save() -> None:
        pair = lambda n: json.loads((out / "evals" / f"{n}.json").read_text())["pair_scores"]  # noqa: E731
        summary["gain"] = {f"{a}-{b}": gain(pair(a), pair(b)) for a, b in GAINS if a in summary["reports"] and b in summary["reports"]}
        if len(summary["gain"]) == len(GAINS):
            summary["call"] = call(summary["gain"])
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    def match(tag: str, a: Path, b: str, seed: int) -> dict:
        report, pairs = out / "evals" / f"{tag}.json", plan["pairs"]
        if not report.exists():
            print(json.dumps({"state": "match", "tag": tag, "set": one, "pairs": pairs}), flush=True)
            subprocess.run([str(actor), "eval", "--pack", str(pack[one]), "--decks", str(pod), "--a", f"mlp:{a}", "--b", b,
                            "--knowledge", KNOWLEDGE, "--workers", str(args.workers), "--pairs", str(pairs), "--limit",
                            str(pairs), "--seed", str(seed), "--out", str(report.with_suffix(""))], check=True,
                           stdout=subprocess.DEVNULL, timeout=plan["eval_timeout_s"])
        got = json.loads(report.read_text())
        if not valid(got, plan["engine"], pairs, plan["max_faulted_games"]):
            raise SystemExit(f"Invalid report {report}")
        t = got["totals"]
        return {"score": got["score"], "paired_se": got["paired_se"], "pairs": pairs, "capped": t.get("capped", 0),
                "faulted": t.get("invalid", 0) + t.get("internal", 0)}

    for name, mark in marks.items():
        if name in summary["marks"]:
            continue
        print(json.dumps({"state": "training", "mark": name, "to": mark}), flush=True)
        cmd = [sys.executable, "-u", str(HERE.parent / "train_multi.py"), "--actor", str(actor), "--work", str(work),
               "--init", "unused", "--eval-decks", str(kit / POD), "--features", plan["start"]["features"], "--iters", str(mark),
               "--games", str(plan["games"]), "--seed", str(plan["seed"]), "--workers", str(plan["workers"]),
               "--threads", str(plan["threads"]), "--snapshot-every", str(plan["snapshot_every"]), "--gauntlet", plan["partner"],
               "--gauntlet-floor", "1", "--actor-timeout", str(plan["actor_timeout_s"]), "--parallel-sets",
               "--shares", ",".join(str(int(s == one)) for s in names), *RECIPE]
        for s in names:
            cmd += ["--set", f"{s}={pack[s]}:{decks[s]}"]
        with (out / "train.log").open("ab") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, "OMP_WAIT_POLICY": plan["omp_wait_policy"]})
        state = json.loads((work / "state.json").read_text())
        rows = [json.loads(x) for x in (work / "metrics.jsonl").read_text().splitlines()]
        if state["iteration"] != mark or any(set(x["per_set"]) != {one} for x in rows):
            raise SystemExit(f"training is at update {state['iteration']}, the mark is {mark}; or it played another set than {one}")
        fold(late([start / "pool", work / "pool"], mark, None if args.smoke else plan["snapshot_every"]), table, home, nets[name])
        summary["marks"][name] = {
            "mark": mark, "updates": len(rows), "hours": state["seconds"] / 3600, "decisions": sum(x["recorded"] for x in rows),
            "hung": sum(sum(x["hung"].values()) for x in rows), "invalid_updates": sum(bool(x["invalid"]) for x in rows),
            "alarms": sorted({a for x in rows for a in x["alarms"]})}
        prune(work / "pool", {Path(p).name for p in state["pool"]}, home)
        save()

    for n in NETS:
        summary["reports"][n] = match(n, nets[n], plan["deep"], plan["fresh"][0])
        save()
    summary["reports"]["equal-vs-six"] = match("equal-vs-six", nets["equal"], f"mlp:{nets['six']}", plan["track"][0])
    save()
    print(json.dumps({"state": "done", "call": summary["call"], "gain": summary["gain"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
