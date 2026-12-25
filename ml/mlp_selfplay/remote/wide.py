"""Does training on every set we have cost the six-set net its strength? (E55)

One arm goes on from the plan's start (its net, optimizer and snapshot pool, refolded for the plan's packs) with
train_multi.py on all of the plan's sets at once, with no fixed partner. After every round the net plays the start on
the old sets, and the run stops if it has collapsed. At the end the start and the new net play Deep raw on the same
fresh deals. Rerun to resume.

    python wide.py --plan plans/e55.json --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16] [--smoke]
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

from beat_deep import gain, wins  # noqa: E402
from confirm_budget import fold  # noqa: E402
from opponents import late, mean_gain, prepare_start, prune, valid  # noqa: E402
from race import ACTOR, KNOWLEDGE, digest, write_json  # noqa: E402
from sixset import POD, RECIPE  # noqa: E402

KEEP, BACK = "keep every set", "go back to the old sets"


def regressions(plan: dict, gains: dict[str, dict]) -> list[str]:
    """Why the new net is weaker than the start against Deep on the old sets (empty: it is not)."""
    rule, out = plan["rule"], []
    mean = mean_gain([gains[s] for s in plan["old_sets"]])
    if mean["gain"] < -rule["mean_se"] * mean["paired_se"]:
        out.append(f"mean {mean['gain']:+.4f} ± {mean['paired_se']:.4f}")
    for s in plan["old_sets"]:
        g = gains[s]
        if g["gain"] < -rule["set_drop"] and g["gain"] < -rule["set_se"] * g["paired_se"]:
            out.append(f"{s} {g['gain']:+.4f} ± {g['paired_se']:.4f}")
    return out


def collapsed(plan: dict, track: dict[str, dict]) -> bool:
    """Below the floor against the start, on the mean of the old sets."""
    return sum(track[s]["score"] for s in plan["old_sets"]) / len(plan["old_sets"]) < plan["rule"]["collapse"]


def write_result(out: Path, plan: dict, summary: dict) -> None:
    cell = lambda r: f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else ""  # noqa: E731
    old, new = plan["old_sets"], [s for s in plan["train"] if s not in plan["old_sets"]]
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "", "## Training", "",
             "| round | updates | hours | decisions | calls played again after a stall | engine faults | alarms | "
             + " | ".join(f"{s} vs start" for s in old) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(old)]
    for x in summary["rounds"].values():
        lines.append(f"| {x['round']} | {x['updates']:,} | {x['hours']:.2f} | {x['decisions']:,} | {x['hung']} | {x['faults']} "
                     f"| {', '.join(x['alarms'])} | " + " | ".join(cell(x["track"].get(s)) for s in old) + " |")
    lines += ["", f"## Raw against {plan['deep']} (fresh seed {plan['fresh'][0]:,})", "",
              "| set | in the start's training | start | new net | new minus start |", "|---|---|---|---|---|"]
    for s in (*old, *new):
        g = summary["gain"].get(s)
        lines.append(f"| {s} | {'yes' if s in old else 'no'} | {cell(summary['reports'].get(f'start:{s}'))} | "
                     f"{cell(summary['reports'].get(f'wide:{s}'))} | "
                     + (f"{g['gain']:+.4f} ± {g['paired_se']:.4f}" if g else "") + " |")
    for name, m in summary["mean"].items():
        lines.append(f"| mean of the {name} sets | | {m['start']:.4f} | {m['wide']:.4f} | {m['gain']:+.4f} ± {m['paired_se']:.4f} |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    if "call" in summary:
        lines.append(f"**Call: {summary['call']}.**" + (f" Because of: {'; '.join(summary['why'])}." if summary["why"] else ""))
        won = [s for s in plan["train"] if f"wide:{s}" in summary["reports"] and wins(summary["reports"][f"wide:{s}"])]
        lines.append(f"The new net beats {plan['deep']} raw on: {', '.join(won) or 'none'}.")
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
    if not plan["simulator"]:
        raise SystemExit("the plan does not name its engine yet")
    if args.smoke:  # a trial must not touch the fresh deals
        plan = {**plan, "rounds": 2, "round_hours": 1 / 30, "snapshot_every": 1, "pairs": 4, "new_pairs": 4, "track_pairs": 4,
                "fresh": plan["track"], "rule": {**plan["rule"], "collapse": 0}}
    names, home = list(plan["train"]), plan["start"]["home"]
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
    start = runs / plan["start"]["run"]
    if json.loads((start / "state.json").read_text())["iteration"] != plan["start"]["iteration"]:
        raise SystemExit(f"{start} is not at update {plan['start']['iteration']}")
    init, work, pool = out / "init", out / "wide", out / "wide" / "pool"
    for folder in (out / "nets", out / "evals", init / "pool", work):
        folder.mkdir(parents=True, exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": kit_manifest, "recipe": RECIPE,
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
    prepare_start(plan, actor, start, init, names, pack, decks, tables)
    if not (work / "state.json").exists():
        (work / "ckpt.pt").write_bytes((init / "ckpt.pt").read_bytes())
        (work / "state.json").write_text((init / "state.json").read_text())

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"rounds": {}, "reports": {}}

    def save() -> None:
        pairs = lambda a, s: json.loads((out / "evals" / f"{a}-{s}.json").read_text())["pair_scores"]  # noqa: E731
        done = [s for s in names if all(f"{a}:{s}" in summary["reports"] for a in ("start", "wide"))]
        summary["gain"] = {s: gain(pairs("wide", s), pairs("start", s)) for s in done}
        summary["mean"] = {}
        for name, group in (("old", plan["old_sets"]), ("new", [s for s in names if s not in plan["old_sets"]])):
            if group and all(s in done for s in group):
                summary["mean"][name] = {**mean_gain([summary["gain"][s] for s in group]),
                                         **{a: sum(summary["reports"][f"{a}:{s}"]["score"] for s in group) / len(group)
                                            for a in ("start", "wide")}}
        if "old" in summary["mean"] and "call" not in summary:
            summary["why"] = regressions(plan, summary["gain"])
            summary["call"] = BACK if summary["why"] else KEEP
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

    def nets_of(tag: str, last: int) -> dict[str, Path]:
        folder = out / "nets" / tag
        folder.mkdir(exist_ok=True)
        # A trial snapshots every update, so its first ones do not follow on from the start's, 25 apart.
        snaps = late([init / "pool", pool], last, None if args.smoke else plan["snapshot_every"])
        return {s: fold(snaps, tables[s], home, folder / f"{s}.bin") for s in names}

    begun = plan["start"]["iteration"]
    first = nets_of("start", begun if args.smoke else begun - begun % plan["snapshot_every"])
    for r in range(1, plan["rounds"] + 1):
        if str(r) not in summary["rounds"]:
            print(json.dumps({"state": "training", "round": r}), flush=True)
            cmd = [sys.executable, "-u", str(HERE.parent / "train_multi.py"), "--actor", str(actor), "--work", str(work),
                   "--init", "unused", "--eval-decks", str(kit / POD), "--features", plan["start"]["features"],
                   "--iters", "1000000", "--max-seconds", str(r * plan["round_hours"] * 3600), "--games", str(plan["games"]),
                   "--seed", str(plan["seed"]), "--workers", str(plan["workers_per_set"]), "--threads", str(plan["threads"]),
                   "--snapshot-every", str(plan["snapshot_every"]), "--actor-timeout", str(plan["actor_timeout_s"]),
                   "--parallel-sets", *RECIPE]
            for s in names:
                cmd += ["--set", f"{s}={pack[s]}:{decks[s]}"]
            with (out / "wide.log").open("ab") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "OMP_WAIT_POLICY": plan["omp_wait_policy"]})
            rows = [json.loads(x) for x in (work / "metrics.jsonl").read_text().splitlines()]
            state = json.loads((work / "state.json").read_text())
            at = state["iteration"] - state["iteration"] % plan["snapshot_every"]
            made = nets_of(f"wide-r{r}", at)
            track = {s: match(f"wide-r{r}-vs-start", s, made[s], f"mlp:{first[s]}", plan["track_pairs"], plan["track"][0])
                     for s in plan["old_sets"]}
            summary["rounds"][str(r)] = {
                "round": r, "updates": len(rows), "hours": state["seconds"] / 3600, "net_update": at,
                "act_s": sum(x["act_s"] for x in rows) / len(rows), "learn_s": sum(x["learn_s"] for x in rows) / len(rows),
                "decisions": sum(x["recorded"] for x in rows), "hung": sum(sum(x["hung"].values()) for x in rows),
                "faults": sum(x["invalid"] for x in rows), "alarms": sorted({a for x in rows for a in x["alarms"]}),
                "track": track}
            prune(pool, {Path(p).name for p in state["pool"]}, home)
            if collapsed(plan, track):
                summary["call"], summary["why"] = BACK, [f"collapse against the start in round {r}"]
            save()
        if collapsed(plan, summary["rounds"][str(r)]["track"]):
            print(json.dumps({"state": "collapsed", "round": r}), flush=True)
            return 0

    nets = {"start": first, "wide": {s: out / "nets" / f"wide-r{plan['rounds']}" / f"{s}.bin" for s in names}}
    for s in (*plan["old_sets"], *(s for s in names if s not in plan["old_sets"])):
        for a in ("start", "wide"):
            pairs = plan["pairs"] if s in plan["old_sets"] else plan["new_pairs"]
            summary["reports"][f"{a}:{s}"] = match(a, s, nets[a][s], plan["deep"], pairs, plan["fresh"][0])
            save()
    print(json.dumps({"state": "done", "call": summary["call"], "why": summary["why"], "mean": summary["mean"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
