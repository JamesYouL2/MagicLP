"""Train the six-set net on from an earlier run to a set number of updates, then judge the stage against its start.

Goes on from the start's checkpoint, optimizer and snapshot pool with train_multi.py, one machine to itself, stopping
at each of the plan's marks for a match against the start. At the last mark the new net and the start play Deep v100
raw on the same fresh deals. Rerun to resume.

    python longer.py --plan plans/e52.json --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16] [--smoke]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from beat_deep import gain, wins  # noqa: E402
from confirm_budget import fold  # noqa: E402
from opponents import SETS, late, mean_gain, prune  # noqa: E402
from race import ACTOR, KNOWLEDGE, digest, write_json  # noqa: E402
from sixset import POD, RECIPE  # noqa: E402


def valid(report: dict, engine: str, pairs: int, max_faulted: int = 0) -> bool:
    """A complete match on this engine. The engine now and then refuses a move it offered (E51: about 1 in 35,000 HOB
    games) and the game counts as a draw; a plan may allow `max_faulted` such games in a match. Errors never pass."""
    t = report["totals"]
    return (report["engine"] == engine and report["pairs"] == pairs and t["games"] == 2 * pairs and not t.get("errors", 0)
            and t.get("invalid", 0) + t.get("internal", 0) <= max_faulted)


def call(plan: dict, g: dict) -> str:
    return "train on" if g["gain"] >= plan["min_gain"] else "stop"


def write_result(out: Path, plan: dict, summary: dict) -> None:
    cell = lambda r: f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else ""  # noqa: E731
    target, sets = plan["target_sets"], [*plan["target_sets"], *plan["guard_sets"]]
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "", "## Training", "",
             "| update | new updates | hours | decisions | games played again after a stall | updates with an invalid action | "
             "alarms | " + " | ".join(f"{s} vs start" for s in target) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(target)]
    for x in summary["marks"].values():
        lines.append(f"| {x['mark']:,} | {x['updates']:,} | {x['hours']:.1f} | {x['decisions']:,} | {x['hung']} | "
                     f"{x['invalid_updates']} | {', '.join(x['alarms'])} | " + " | ".join(cell(x["track"][s]) for s in target) + " |")
    lines += ["", f"## Raw against {plan['deep']} (fresh seed {plan['fresh'][0]:,})", "",
              "| net | " + " | ".join(sets) + " | mean of " + ", ".join(target) + " |", "|---|" + "---|" * (len(sets) + 1)]
    for a in ("start", "new"):
        lines.append(f"| {a} | " + " | ".join(cell(summary["reports"].get(f"{a}:{s}")) for s in sets) + " | "
                     + (f"{summary['score'][a]:.4f}" if a in summary.get("score", {}) else "") + " |")
    if "gain" in summary:
        lines.append("| new minus start | " + " | ".join(f"{g['gain']:+.3f} ± {g['paired_se']:.3f}" for g in
                     (summary["set_gain"][s] for s in sets)) + f" | {summary['gain']['gain']:+.4f} ± {summary['gain']['paired_se']:.4f} |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    if "call" in summary:
        won = [s for s in sets if wins(summary["reports"][f"new:{s}"])]
        lines += [f"**Call: {summary['call']}.**", "", f"Raw, the new net beats {plan['deep']} on: {', '.join(won) or 'no set'}."]
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--plan", "--kit", "--decklogic", "--runs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="two marks of 2 updates, a snapshot per update, 4-pair matches")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan, sets = json.loads(Path(args.plan).read_text()), json.loads(SETS.read_text())
    begin = plan["start"]["iteration"]
    if args.smoke:  # on the tracking deals: a trial must not touch the fresh ones
        plan = {**plan, "marks": [begin + 2, begin + 4], "snapshot_every": 1, "pairs": 4, "guard_pairs": 4, "track_pairs": 4,
                "fresh": plan["track"]}
    names, home = list(sets["train"]), plan["start"]["home"]
    actor = kit / ACTOR
    kit_manifest = json.loads((kit / "manifest.json").read_text())
    if kit_manifest["simulator"] != plan["simulator"]:
        raise SystemExit(f"the kit is for {kit_manifest['simulator'][:9]}, the plan for {plan['simulator'][:9]}")
    pack = {s: dl / f"etl/sim/sim_{s}.json.gz" for s in names}
    decks = {s: runs / sets["decks_dir"] / sets["train"][s]["file"] for s in names}
    pod = {s: runs / sets["decks_dir"] / sets["pods"][s]["file"] for s in names}
    for s in names:
        if digest(decks[s]) != sets["train"][s]["sha256"] or digest(pod[s]) != sets["pods"][s]["sha256"]:
            raise SystemExit(f"{s}: the decks are not the plan's")
    start = runs / plan["start"]["run"]
    old = json.loads((start / "state.json").read_text())
    if old["iteration"] != begin:
        raise SystemExit(f"{start} is at update {old['iteration']}")
    work = out / "train"
    for folder in ("nets", "evals", "train/pool"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    first = {s: runs / plan["start"]["nets"] / f"{s}.bin" for s in names}
    frozen = {"plan": plan, "smoke": args.smoke, "kit": kit_manifest, "recipe": RECIPE,
              "input_sha256": {str(p.relative_to(p.parents[2])): digest(p) for p in (*pack.values(), *decks.values(), *pod.values(),
                               *first.values(), start / "ckpt.pt", start / "state.json")},
              "source_sha256": {p.name: digest(p) for p in (Path(__file__).resolve(), HERE / "opponents.py", HERE / "beat_deep.py",
                                HERE / "confirm_budget.py", HERE / "sixset.py", HERE.parent / "mechanics.json",
                                *sorted(HERE.parent.glob("*.py")))}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)

    import train_multi  # noqa: E402

    tables = {}
    for s in names:
        with gzip.open(pack[s]) as handle:
            tables[s] = train_multi.feature_table(json.load(handle), [], v2=plan["start"]["features"] == "v2")
    if not (work / "state.json").exists():  # the pool's paths are absolute: the start's snapshots stay where they are
        (work / "ckpt.pt").write_bytes((start / "ckpt.pt").read_bytes())
        write_json(work / "state.json", {**old, "seconds": 0})

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"marks": {}, "reports": {}}

    def save() -> None:
        pair = lambda a, s: json.loads((out / "evals" / f"{a}-{s}.json").read_text())["pair_scores"]  # noqa: E731
        both = [s for s in (*plan["target_sets"], *plan["guard_sets"]) if all(f"{a}:{s}" in summary["reports"] for a in ("start", "new"))]
        summary["set_gain"] = {s: gain(pair("new", s), pair("start", s)) for s in both}
        if len(both) == len(plan["target_sets"]) + len(plan["guard_sets"]):
            target = plan["target_sets"]
            summary["score"] = {a: sum(summary["reports"][f"{a}:{s}"]["score"] for s in target) / len(target) for a in ("start", "new")}
            summary["gain"] = mean_gain([summary["set_gain"][s] for s in target])
            summary["call"] = call(plan, summary["gain"])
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
        if not valid(r, plan["engine"], pairs, plan.get("max_faulted_games", 0)):
            raise SystemExit(f"Invalid report {report}")
        return {"score": r["score"], "paired_se": r["paired_se"], "pairs": pairs, "capped": t.get("capped", 0),
                "faulted": t.get("invalid", 0) + t.get("internal", 0)}

    made: dict[str, Path] = {}
    for mark in plan["marks"]:
        folder = out / "nets" / f"u{mark}"
        made = {s: folder / f"{s}.bin" for s in names}
        if str(mark) in summary["marks"]:
            continue
        print(json.dumps({"state": "training", "to": mark}), flush=True)
        cmd = [sys.executable, "-u", str(HERE.parent / "train_multi.py"), "--actor", str(actor), "--work", str(work),
               "--init", "unused", "--eval-decks", str(kit / POD), "--features", plan["start"]["features"], "--iters", str(mark),
               "--games", str(plan["games"]), "--seed", str(plan["seed"]), "--workers", str(plan["workers_per_set"]),
               "--threads", str(plan["threads"]), "--snapshot-every", str(plan["snapshot_every"]), "--gauntlet", plan["partner"],
               "--gauntlet-floor", "1", "--actor-timeout", str(plan["actor_timeout_s"]), "--parallel-sets", *RECIPE]
        for s in names:
            cmd += ["--set", f"{s}={pack[s]}:{decks[s]}"]
        with (out / "train.log").open("ab") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, "OMP_WAIT_POLICY": plan["omp_wait_policy"]})
        state = json.loads((work / "state.json").read_text())
        if state["iteration"] != mark:
            raise SystemExit(f"training is at update {state['iteration']}, past the mark {mark}")
        folder.mkdir(exist_ok=True)
        snaps = late([start / "pool", work / "pool"], mark, None if args.smoke else plan["snapshot_every"])
        for s in names:
            fold(snaps, tables[s], home, made[s])
        rows = [json.loads(x) for x in (work / "metrics.jsonl").read_text().splitlines()]
        summary["marks"][str(mark)] = {
            "mark": mark, "updates": len(rows), "hours": state["seconds"] / 3600, "decisions": sum(x["recorded"] for x in rows),
            "act_s": sum(x["act_s"] for x in rows) / len(rows), "learn_s": sum(x["learn_s"] for x in rows) / len(rows),
            "hung": sum(sum(x["hung"].values()) for x in rows), "invalid_updates": sum(bool(x["invalid"]) for x in rows),
            "alarms": sorted({a for x in rows for a in x["alarms"]}),
            "track": {s: match(f"u{mark}-vs-start", s, made[s], f"mlp:{first[s]}", plan["track_pairs"], plan["track"][0])
                      for s in plan["target_sets"]}}
        prune(work / "pool", {Path(p).name for p in state["pool"]}, home)
        save()

    for s in (*plan["target_sets"], *plan["guard_sets"]):
        pairs = plan["pairs"] if s in plan["target_sets"] else plan["guard_pairs"]
        for a, nets in (("start", first), ("new", made)):
            summary["reports"][f"{a}:{s}"] = match(a, s, nets[s], plan["deep"], pairs, plan["fresh"][0])
            save()
    print(json.dumps({"state": "done", "call": summary["call"], "score": summary["score"], "gain": summary["gain"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
