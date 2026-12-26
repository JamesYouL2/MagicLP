"""Which training opponent makes the six-set net strongest in the same number of hours? (E50, E53)

Every arm goes on from the plan's start (its net, optimizer and snapshot pool, refolded for the plan's packs) with
train_multi.py, and differs only in the fixed partner of 30% of the games: a version of Deep, or none. The arms train
at the same time, each held to its own logical CPUs, so a slow spell on the machine hits all of them. Then every arm
and the start play Deep v100 raw. Rerun to resume.

    python opponents.py --plan plans/e53.json --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16] [--smoke]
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
from race import ACTOR, KNOWLEDGE, digest, write_json  # noqa: E402
from sixset import POD, RECIPE  # noqa: E402

SETS = HERE / "plans" / "e46.json"
LATE = 4


def cpus(plan: dict, r: int) -> dict[str, list[int]]:
    """Each arm's logical CPUs in round r. The blocks move one arm on every round, as they are not all alike (two of
    them share a core with a neighbour)."""
    n, arms = plan["cpus_per_arm"], list(plan["arms"])
    return {a: list(range((k + r) % len(arms) * n, (k + r) % len(arms) * n + n)) for k, a in enumerate(arms)}


def valid(report: dict, engine: str, pairs: int, max_faulted: int = 0) -> bool:
    """A complete match on this engine. The engine now and then refuses a move it offered (E51: about 1 in 35,000 HOB
    games) and the game counts as a draw; a plan may allow `max_faulted` such games in a match. Errors never pass."""
    t = report["totals"]
    return (report["engine"] == engine and report["pairs"] == pairs and t["games"] == 2 * pairs and not t.get("errors", 0)
            and t.get("invalid", 0) + t.get("internal", 0) <= max_faulted)


def mean_gain(per_set: list[dict]) -> dict:
    """The mean of independent per-set gains."""
    n = len(per_set)
    return {"gain": sum(g["gain"] for g in per_set) / n, "paired_se": sum(g["paired_se"] ** 2 for g in per_set) ** 0.5 / n}


def call(plan: dict, scores: dict, gains: dict) -> str:
    """The arm to train with from now on: `scores` per arm, `gains` of each other arm over the baseline."""
    better = [a for a, g in gains.items() if g["gain"] > 2 * g["paired_se"]]
    return max(better, key=lambda a: scores[a]) if better else plan["baseline"]


def retable(state: dict, table) -> dict:
    """A net's state with the plan's packs' card features in place of the old ones."""
    if state["emb.table"].shape[1] != table.shape[1]:
        raise SystemExit("the card features changed since the start was trained")
    return {**state, "emb.table": table}


def prepare_start(plan: dict, actor: Path, start: Path, init: Path, names: list[str], pack: dict, decks: dict,
                  tables: dict) -> None:
    """The start run's checkpoint and snapshot pool, with the card tables of `names`' packs, as a run folder in `init`.
    The sets need not be the ones the start was trained on: the net keeps nothing per card."""
    import torch

    if (init / "state.json").exists():
        return
    home, old_state = plan["start"]["home"], json.loads((start / "state.json").read_text())
    subprocess.run([str(actor), "encoder", "--pack", str(pack[home]), "--decks", str(decks[home]), "--workers", "1",
                    "--out", str(init / "encoder")], check=True, stdout=subprocess.DEVNULL)
    report = json.loads((init / "encoder.json").read_text())
    if report["engine"] != plan["engine"]:
        raise SystemExit(f"the kit reports {report['engine']}, the plan wants {plan['engine']}")
    table = torch.as_tensor(np.concatenate([tables[s] for s in names]).astype(np.float32))
    ckpt = torch.load(start / "ckpt.pt", map_location="cpu")
    torch.save({**ckpt, "net": retable(ckpt["net"], table), "ref": retable(ckpt["ref"], table),
                "encoder": {**report["encoder"], "vocab": len(table)}}, init / "ckpt.pt")
    pool, lo, rows = [], 0, []
    for snap in map(Path, old_state["pool"]):
        for s in names:
            fold([start / "pool" / snap.name], tables[s], home, init / "pool" / f"{snap.name}-{s}.bin")
        (init / "pool" / f"{snap.name}-w.npz").write_bytes((start / "pool" / f"{snap.name}-w.npz").read_bytes())
        pool.append(str(init / "pool" / snap.name))
    for s in names:
        rows.append({"name": s, "pack": str(pack[s]), "decks": str(decks[s]), "lo": lo, "hi": lo + len(tables[s])})
        lo += len(tables[s])
    write_json(init / "state.json", {**old_state, "pool": pool, "sets": rows, "seconds": 0})


def late(pools: list[Path], last: int, every: int | None) -> list[Path]:
    """The LATE newest snapshots up to update `last`, `every` updates apart (None: any). The start's pool stands in
    until an arm has enough of its own, and may be given twice."""
    found = {int(p.name[5:11]): p.with_name(p.name[:11]) for pool in pools for p in pool.glob("snap-*-w.npz")}
    at = sorted(i for i in found if i <= last)[-LATE:]
    if len(at) < LATE or every and at != [last - k * every for k in reversed(range(LATE))]:
        raise SystemExit(f"no {LATE} snapshots in a row up to update {last}: {at}")
    return [found[i] for i in at]


def prune(pool: Path, keep: set[str], home: str) -> None:
    """Drop the per-set files of snapshots no longer in the pool; their W and home net can refold any of them."""
    for path in pool.glob("snap-*.bin"):
        snap, name = path.stem.rsplit("-", 1)
        if snap not in keep and name != home:
            path.unlink()


def write_result(out: Path, plan: dict, summary: dict) -> None:
    cell = lambda r: f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else ""  # noqa: E731
    arms, sets = list(plan["arms"]), [*plan["target_sets"], *plan["guard_sets"]]
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "",
             "## Training", "", "| round | arm | updates | hours | decisions | games played again after a stall | "
             "updates with an invalid action | alarms | " + " | ".join(f"{s} vs start" for s in plan["target_sets"]) + " |",
             "|---|---|---|---|---|---|---|---|" + "---|" * len(plan["target_sets"])]
    for x in summary["rounds"].values():
        lines.append(f"| {x['round']} | {x['arm']} | {x['updates']:,} | {x['hours']:.2f} | {x['decisions']:,} | {x['hung']} | "
                     f"{x['invalid_updates']} | {', '.join(x['alarms'])} | "
                     + " | ".join(cell(x["track"].get(s)) for s in plan["target_sets"]) + " |")
    lines += ["", f"## Raw against {plan['deep']} (fresh seed {plan['fresh'][0]:,})", "", "| arm | " + " | ".join(sets) +
              " | mean of " + ", ".join(plan["target_sets"]) + f" | minus {plan['baseline']} |",
              "|---|" + "---|" * (len(sets) + 2)]
    for a in ("start", *arms):
        g = summary["gain"].get(a)
        lines.append(f"| {a} | " + " | ".join(cell(summary["reports"].get(f"{a}:{s}")) for s in sets) + " | "
                     + (f"{summary['score'][a]:.4f}" if a in summary["score"] else "") + " | "
                     + (f"{g['gain']:+.4f} ± {g['paired_se']:.4f}" if g else "") + " |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    if "call" in summary:
        lines.append(f"**Call: {summary['call']}.**")
        lost = [s for s in plan["guard_sets"] if not wins(summary["reports"][f"{summary['call']}:{s}"])]
        if lost:
            lines.append(f"It no longer beats {plan['deep']} on {', '.join(lost)}.")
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
    if args.smoke:
        plan = {**plan, "rounds": 2, "round_hours": 1 / 30, "snapshot_every": 1, "pairs": 4, "guard_pairs": 4, "track_pairs": 4,
                "fresh": plan["track"]}  # a trial must not touch the fresh deals
    sets = json.loads(SETS.read_text())
    names, home, arms = list(sets["train"]), plan["start"]["home"], list(plan["arms"])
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
    old_state = json.loads((start / "state.json").read_text())
    if old_state["iteration"] != plan["start"]["iteration"]:
        raise SystemExit(f"{start} is at update {old_state['iteration']}")
    for sub in ("nets", "evals", "init/pool"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": kit_manifest, "recipe": RECIPE,
              "input_sha256": {p.name: digest(p) for p in (*pack.values(), *decks.values(), *pod.values(), start / "ckpt.pt",
                                                           start / "state.json")},
              "source_sha256": {p.name: digest(p) for p in (Path(__file__).resolve(), HERE / "beat_deep.py",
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

    # The start every arm shares: its checkpoint and pool with the card tables of the plan's packs.
    init = out / "init"
    prepare_start(plan, actor, start, init, names, pack, decks, tables)

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"rounds": {}, "reports": {}}

    def save() -> None:
        pair = lambda a, s: json.loads((out / "evals" / f"{a}-{s}.json").read_text())["pair_scores"]  # noqa: E731
        done = [a for a in ("start", *arms) if all(f"{a}:{s}" in summary["reports"] for s in plan["target_sets"])]
        summary["score"] = {a: sum(summary["reports"][f"{a}:{s}"]["score"] for s in plan["target_sets"])
                            / len(plan["target_sets"]) for a in done}
        base = plan["baseline"]
        summary["gain"] = {a: mean_gain([gain(pair(a, s), pair(base, s)) for s in plan["target_sets"]])
                           for a in done if a != base and base in done}
        if all(a in done for a in arms) and all(f"{a}:{s}" in summary["reports"] for a in arms for s in plan["guard_sets"]):
            summary["call"] = call(plan, summary["score"], {a: summary["gain"][a] for a in arms if a != base})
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

    def nets_of(tag: str, pool: Path, last: int) -> dict[str, Path]:
        folder = out / "nets" / tag
        folder.mkdir(exist_ok=True)
        # A trial snapshots every update, so its first ones do not follow on from the start's, 25 apart.
        snaps = late([init / "pool", pool], last, None if args.smoke else plan["snapshot_every"])
        return {s: fold(snaps, tables[s], home, folder / f"{s}.bin") for s in names}

    first = nets_of("start", init / "pool", plan["start"]["iteration"])
    def command(arm: str, r: int, mine: list[int]) -> list[str]:
        cmd = ["taskset", "-c", ",".join(map(str, mine)), sys.executable, "-u", str(HERE.parent / "train_multi.py"),
               "--actor", str(actor), "--work", str(out / arm), "--init", "unused", "--eval-decks", str(kit / POD),
               "--features", plan["start"]["features"], "--iters", "1000000", "--max-seconds",
               str(r * plan["round_hours"] * 3600), "--games", str(plan["games"]), "--seed", str(plan["seed"]),
               "--workers", str(plan["workers_per_set"]), "--threads", str(len(mine)), "--snapshot-every",
               str(plan["snapshot_every"]), "--gauntlet", plan["arms"][arm], "--gauntlet-floor", "1",
               "--actor-timeout", str(plan["actor_timeout_s"]), "--parallel-sets", *RECIPE]
        for s in names:
            cmd += ["--set", f"{s}={pack[s]}:{decks[s]}"]
        return cmd

    for arm in arms:
        if not (out / arm / "state.json").exists():
            (out / arm).mkdir(exist_ok=True)
            (out / arm / "ckpt.pt").write_bytes((init / "ckpt.pt").read_bytes())
            (out / arm / "state.json").write_text((init / "state.json").read_text())
    for r in range(1, plan["rounds"] + 1):
        left = [a for a in arms if f"{r}:{a}" not in summary["rounds"]]
        if left:
            print(json.dumps({"state": "training", "round": r, "arms": left}), flush=True)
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
            last = state["iteration"] - state["iteration"] % plan["snapshot_every"]
            made = nets_of(f"{arm}-r{r}", work / "pool", last)
            track = {s: match(f"{arm}-r{r}-vs-start", s, made[s], f"mlp:{first[s]}", plan["track_pairs"], plan["track"][0])
                     for s in plan["target_sets"]}
            summary["rounds"][f"{r}:{arm}"] = {
                "round": r, "arm": arm, "updates": len(rows), "hours": state["seconds"] / 3600, "net_update": last,
                "act_s": sum(x["act_s"] for x in rows) / len(rows), "learn_s": sum(x["learn_s"] for x in rows) / len(rows),
                "decisions": sum(x["recorded"] for x in rows), "hung": sum(sum(x["hung"].values()) for x in rows),
                "invalid_updates": sum(bool(x["invalid"]) for x in rows),
                "alarms": sorted({a for x in rows for a in x["alarms"]}), "track": track}
            prune(work / "pool", {Path(p).name for p in state["pool"]}, home)
            save()
    nets = {a: {s: out / "nets" / f"{a}-r{plan['rounds']}" / f"{s}.bin" for s in names} for a in arms}

    for s in plan["target_sets"]:
        for a in ("start", *arms):
            summary["reports"][f"{a}:{s}"] = match(a, s, (first if a == "start" else nets[a])[s], plan["deep"],
                                                   plan["pairs"], plan["fresh"][0])
            save()
    for s in plan["guard_sets"]:
        for a in arms:
            summary["reports"][f"{a}:{s}"] = match(a, s, nets[a][s], plan["deep"], plan["guard_pairs"], plan["fresh"][0])
            save()
    print(json.dumps({"state": "done", "call": summary["call"], "score": summary["score"], "gain": summary["gain"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
