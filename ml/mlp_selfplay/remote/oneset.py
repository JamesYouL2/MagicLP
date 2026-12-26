"""Train the six-set net on with every game on one set, to tell a lack of practice from sets that compete (E54).

Goes on from the net an earlier wide.py run started from, with train_multi.py and all games on the plan's set. At the
equal mark it has played as many games of that set as the wide run did; it then trains on to the long mark. The start,
the wide run's last net and both marks play Deep v100 raw on the same fresh deals. Rerun to resume.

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
from opponents import late, prepare_start, prune, valid  # noqa: E402
from race import ACTOR, KNOWLEDGE, digest, write_json  # noqa: E402
from sixset import POD, RECIPE  # noqa: E402

NETS = ("start", "wide", "equal", "long")
GAINS = (("equal", "wide"), ("long", "start"), ("equal", "start"), ("wide", "start"))


def equal_updates(plan: dict, wide_updates: int) -> int:
    """Updates after which the one-set run has played the wide run's games of the set, to the nearest snapshot."""
    every = plan["snapshot_every"]
    n = round(wide_updates * plan["wide"]["games_per_set"] / plan["games"] / every) * every
    if not 0 < n < plan["long_updates"]:
        raise SystemExit(f"the equal mark, {n} updates, is not before the long mark, {plan['long_updates']}")
    return n


def call(gains: dict) -> str:
    """Two questions, answered apart: do the other sets' games cost the set, and does more practice of it help?"""
    beats = lambda g: g["gain"] > 2 * g["paired_se"]  # noqa: E731
    compete, practice = beats(gains["equal-wide"]), beats(gains["long-start"])
    return "both" if compete and practice else "compete" if compete else "practice" if practice else "stuck"


def write_result(out: Path, plan: dict, summary: dict) -> None:
    s, cell = plan["set"], lambda r: f"{r['score']:.4f} ± {r['paired_se']:.4f}"
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "", "## Training", "",
             f"| mark | new updates | {s} games | hours | decisions | games played again after a stall | "
             "updates with an invalid action | alarms |", "|---|---|---|---|---|---|---|---|"]
    for name, x in summary["marks"].items():
        lines.append(f"| {name} | {x['updates']:,} | {x['updates'] * plan['games']:,} | {x['hours']:.1f} | {x['decisions']:,} | "
                     f"{x['hung']} | {x['invalid_updates']} | {', '.join(x['alarms'])} |")
    lines += ["", f"The wide run ({plan['wide']['run']}) played {summary['wide_updates'] * plan['wide']['games_per_set']:,} {s} "
              f"games in {summary['wide_updates']:,} updates.", "",
              f"## Raw against {plan['deep']} on {s} (fresh seed {plan['fresh'][0]:,}, {plan['pairs']:,} pairs)", "",
              "| net | score |", "|---|---|"]
    lines += [f"| {n} | {cell(summary['reports'][n])} |" for n in NETS if n in summary["reports"]]
    lines += ["", "| difference | paired |", "|---|---|"]
    lines += [f"| {k.replace('-', ' minus ')} | {g['gain']:+.4f} ± {g['paired_se']:.4f} |" for k, g in summary["gain"].items()]
    if "equal-vs-wide" in summary["reports"]:
        lines += ["", f"Head to head, equal against wide: {cell(summary['reports']['equal-vs-wide'])}."]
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
    plan = json.loads(Path(args.plan).read_text())
    begin, home, one = plan["start"]["iteration"], plan["start"]["home"], plan["set"]
    names = list(plan["train"])  # the home set, whose tables the weight files are built on, and the plan's set
    if names[0] != home or one not in names:
        raise SystemExit(f"train needs {home} first, and {one}")
    wide_run, r = runs / plan["wide"]["run"], str(plan["wide"]["round"])
    wide_updates = json.loads((wide_run / "summary.json").read_text())["rounds"][r]["net_update"] - begin
    marks = {"equal": begin + equal_updates(plan, wide_updates), "long": begin + plan["long_updates"]}
    if args.smoke:  # on the tracking deals: a trial must not touch the fresh ones
        plan = {**plan, "snapshot_every": 1, "pairs": 4, "fresh": plan["track"]}
        marks = {"equal": begin + 2, "long": begin + 4}
    actor = kit / ACTOR
    kit_manifest = json.loads((kit / "manifest.json").read_text())
    if kit_manifest["simulator"] != plan["simulator"]:
        raise SystemExit(f"the kit is for {kit_manifest['simulator'][:9]}, the plan for {plan['simulator'][:9]}")
    pack = {s: dl / f"etl/sim/sim_{s}.json.gz" for s in names}
    decks = {s: runs / plan["train"][s]["pool"] for s in names}
    pod = runs / plan["train"][one]["pod"]
    if any(digest(decks[s]) != plan["train"][s]["pool_sha256"] for s in names) or digest(pod) != plan["train"][one]["pod_sha256"]:
        raise SystemExit("the decks are not the plan's")
    start, init, work = runs / plan["start"]["run"], out / "init", out / "train"
    if (at := json.loads((start / "state.json").read_text())["iteration"]) != begin:
        raise SystemExit(f"{start} is at update {at}")
    for folder in ("nets", "evals", "init/pool", "train/pool"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    nets = {"start": wide_run / "nets" / "start" / f"{one}.bin", "wide": wide_run / "nets" / f"wide-r{r}" / f"{one}.bin",
            **{m: out / "nets" / f"{m}.bin" for m in marks}}
    frozen = {"plan": plan, "marks": marks, "smoke": args.smoke, "kit": kit_manifest, "recipe": RECIPE,
              "input_sha256": {str(p.relative_to(p.parents[2])): digest(p) for p in
                               (*pack.values(), *decks.values(), pod, nets["start"], nets["wide"], start / "ckpt.pt", start / "state.json")},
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
    prepare_start(plan, actor, start, init, names, pack, decks, tables)
    if not (work / "state.json").exists():
        (work / "ckpt.pt").write_bytes((init / "ckpt.pt").read_bytes())
        (work / "state.json").write_text((init / "state.json").read_text())
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "wide_updates": wide_updates, "marks": {}, "reports": {}, "gain": {}}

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
               "--threads", str(plan["threads"]), "--snapshot-every", str(plan["snapshot_every"]),
               "--actor-timeout", str(plan["actor_timeout_s"]), "--parallel-sets",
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
        fold(late([init / "pool", work / "pool"], mark, None if args.smoke else plan["snapshot_every"]), tables[one], home, nets[name])
        summary["marks"][name] = {
            "mark": mark, "updates": len(rows), "hours": state["seconds"] / 3600, "decisions": sum(x["recorded"] for x in rows),
            "hung": sum(sum(x["hung"].values()) for x in rows), "invalid_updates": sum(bool(x["invalid"]) for x in rows),
            "alarms": sorted({a for x in rows for a in x["alarms"]})}
        prune(work / "pool", {Path(p).name for p in state["pool"]}, home)
        save()

    for n in NETS:
        summary["reports"][n] = match(n, nets[n], plan["deep"], plan["fresh"][0])
        save()
    summary["reports"]["equal-vs-wide"] = match("equal-vs-wide", nets["equal"], f"mlp:{nets['wide']}", plan["track"][0])
    save()
    print(json.dumps({"state": "done", "call": summary["call"], "gain": summary["gain"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
