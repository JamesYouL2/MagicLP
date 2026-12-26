"""Do several short runs, averaged and started again from the average, beat one long run? (E57)

Two arms go on from the same net with train_multi.py on all of the plan's sets, for the same hours of the whole machine:

  soup  three runs at once with different seeds, each on its own CPUs. After every round their nets are averaged, and all
        three start the next round from the average.
  long  one run on the whole machine, as E55 trained.

A run's net is the mean of its last four snapshots; the soup's is the mean of its three runs' nets. At the end both arms
play Deep raw on every set. `e56_soup` is the match that comes first: the average of E56's three last nets against Deep on
the deals its arms played. The better of that average and the arm E56's rule chose is where E57 starts. Rerun to resume.

    python soup.py --plan plans/e57.json --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--smoke]
    python soup.py --e56-soup ... --out RUNS/e56-soup-deep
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

import average  # noqa: E402
from beat_deep import gain  # noqa: E402
from confirm_budget import fold  # noqa: E402
from mix import total  # noqa: E402
from opponents import call, late, mean_gain, valid  # noqa: E402
from race import ACTOR, KNOWLEDGE, digest, write_json  # noqa: E402
from sixset import LATE, POD, RECIPE  # noqa: E402


def mean_net(snaps: list[Path], home: str, net: dict) -> dict:
    """`net`'s tensors, each the mean over the snapshots. Card rows are not kept in a net: W is, and `emb.table` stays."""
    import torch

    w = np.mean([np.load(f"{s}-w.npz")["w"] for s in snaps], axis=0)
    tensors = {n: torch.as_tensor(a) for n, a in average.average([f"{s}-{home}.bin" for s in snaps])[1] if n != "emb.weight"}
    out = {**tensors, "emb.proj.weight": torch.as_tensor(w.T.astype(np.float32).copy()), "emb.table": net["emb.table"]}
    if set(out) != set(net) or any(out[n].shape != net[n].shape for n in net):
        raise SystemExit("the snapshots and the checkpoint are not the same network")
    return {n: out[n] for n in net}


def mean_optimizer(opts: list[dict]) -> dict:
    """Adam's state averaged over the runs, entry by entry."""
    first = opts[0]
    state = {k: {n: sum(o["state"][k][n] for o in opts) / len(opts) for n in v} for k, v in first["state"].items()}
    groups = [{**g, "lr": sum(o["param_groups"][i]["lr"] for o in opts) / len(opts)} for i, g in enumerate(first["param_groups"])]
    return {"state": state, "param_groups": groups}


def newest(pools: list[list[str]], most: int) -> list[str]:
    """The newest `most` snapshots of all the runs' opponent pools, each once, oldest first."""
    at = lambda p: int(Path(p).name.split("-")[1])  # noqa: E731
    return sorted(dict.fromkeys(p for pool in pools for p in pool), key=at)[-most:]


def last_snaps(run: Path, every: int, smoke: bool) -> list[Path]:
    """The run's last LATE snapshots: the net it is scored with."""
    it = json.loads((run / "state.json").read_text())["iteration"]
    snaps = [Path(p) for p in json.loads((run / "state.json").read_text())["pool"]]  # a start's pool may lie elsewhere
    return late(list(dict.fromkeys(p.parent for p in snaps[-LATE:])), it - it % every, None if smoke else every)


def merge(runs: list[Path], out: Path, home: str, every: int, pool_max: int, smoke: bool = False) -> None:
    """The average of `runs`' nets as a run folder in `out` that train_multi.py goes on from. Its KL reference is the
    average itself, its opponents the runs' newest snapshots, its update number past all of theirs."""
    import torch

    if (out / "state.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    ckpts = [torch.load(r / "ckpt.pt", map_location="cpu") for r in runs]
    states = [json.loads((r / "state.json").read_text()) for r in runs]
    if any(s["sets"] != states[0]["sets"] for s in states):
        raise SystemExit("the runs were not trained on the same sets")
    net = mean_net([s for r in runs for s in last_snaps(r, every, smoke)], home, ckpts[0]["net"])
    torch.save({**ckpts[0], "net": net, "ref": net, "opt": mean_optimizer([c["opt"] for c in ckpts])}, out / "ckpt.pt")
    last = max(s["iteration"] for s in states)
    write_json(out / "state.json", {**states[0], "iteration": -(-last // every) * every, "seconds": 0,
                                    "pool": newest([s["pool"] for s in states], pool_max)})


def begin(start: Path, run: Path) -> None:
    if not (run / "state.json").exists():
        (run / "pool").mkdir(parents=True, exist_ok=True)
        (run / "ckpt.pt").write_bytes((start / "ckpt.pt").read_bytes())
        (run / "state.json").write_text((start / "state.json").read_text())


def prune(pools: list[Path], keep: set[str], home: str) -> None:
    """Drop the per-set files of snapshots not in `keep` (full paths: the runs' snapshot numbers coincide)."""
    for pool in pools:
        for path in pool.glob("snap-*.bin"):
            snap, name = path.stem.rsplit("-", 1)
            if str(pool / snap) not in keep and name != home:
                path.unlink()


def write_result(out: Path, plan: dict, summary: dict) -> None:
    names = list(plan["train"])
    head, line = " | ".join(names), "---|" * len(names)
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "", f"Start: {summary['start']}.", "",
             "## Training", "", "| round | run | updates | hours | decisions | calls played again after a stall | engine faults | alarms |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {k.replace(':', ' | ')} | {x['updates']:,} | {x['hours']:.2f} | {x['decisions']:,} | {x['hung']} | {x['faults']} | "
              f"{', '.join(x['alarms'])} |" for k, x in summary["runs"].items()]
    lines += ["", f"## Against the start ({plan['track_pairs']:,} pairs a set, tracking seed)", "",
              "long12 is the long run averaged over its last twelve snapshots, as many as the soup holds.", "",
              f"| round | net | {head} | mean |", "|---|---|" + line + "---|"]
    for k, t in summary["track"].items():
        if len(t) == len(names):
            m = total(t)
            lines.append(f"| {k.replace(':', ' | ')} | " + " | ".join(f"{t[s]['score']:.3f}" for s in names)
                         + f" | {m['score']:.4f} ± {m['paired_se']:.4f} |")
    lines += ["", f"## Raw against {plan['deep']} (fresh seed {plan['fresh'][0]:,}, {plan['pairs']:,} pairs a set)", "",
              "| set | " + " | ".join(plan["arms"]) + " |", "|---|" + "---|" * len(plan["arms"])]
    cell = lambda r: f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else ""  # noqa: E731
    lines += [f"| {s} | " + " | ".join(cell(summary["reports"].get(f"{a}:{s}")) for a in plan["arms"]) + " |" for s in names]
    if "call" in summary:
        t = summary["total"]
        lines += ["| **mean of all sets** | " + " | ".join(f"{t[a]['score']:.4f} ± {t[a]['paired_se']:.4f}" for a in plan["arms"]) + " |", ""]
        lines += [f"- {a} minus {plan['baseline']}: {g['gain']:+.4f} ± {g['paired_se']:.4f}" for a, g in summary["gain"].items()]
        lines.append(f"- Beats {plan['deep']} on the mean of all sets: " + (", ".join(a for a in t if t[a]["goal"]) or "none") + ".")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    if "call" in summary:
        lines.append(f"**Call: {summary['call']}.**")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


class Games:
    """The kit's match program on the plan's packs and held-out decks. Finished reports are kept."""

    def __init__(self, plan: dict, actor: Path, pack: dict, pod: dict, out: Path, workers: int):
        self.plan, self.actor, self.pack, self.pod, self.out, self.workers = plan, actor, pack, pod, out, workers
        (out / "evals").mkdir(parents=True, exist_ok=True)

    def path(self, tag: str, s: str) -> Path:
        return self.out / "evals" / f"{tag}-{s}.json"

    def play(self, tag: str, s: str, a: Path, b: str, pairs: int, seed: int) -> dict:
        report = self.path(tag, s)
        if not report.exists():
            print(json.dumps({"state": "match", "tag": tag, "set": s, "pairs": pairs}), flush=True)
            subprocess.run([str(self.actor), "eval", "--pack", str(self.pack[s]), "--decks", str(self.pod[s]), "--a", f"mlp:{a}",
                            "--b", b, "--knowledge", KNOWLEDGE, "--workers", str(self.workers), "--pairs", str(pairs), "--limit",
                            str(pairs), "--seed", str(seed), "--out", str(report.with_suffix(""))], check=True,
                           stdout=subprocess.DEVNULL, timeout=self.plan["eval_timeout_s"])
        r = json.loads(report.read_text())
        if not valid(r, self.plan["engine"], pairs, self.plan["max_faulted_games"]):
            raise SystemExit(f"Invalid report {report}")
        t = r["totals"]
        return {"score": r["score"], "paired_se": r["paired_se"], "pairs": pairs, "capped": t.get("capped", 0),
                "faulted": t.get("invalid", 0) + t.get("internal", 0)}


def scores(path: Path) -> list[float]:
    return json.loads(path.read_text())["pair_scores"]


def e56_soup(plan: dict, e56: Path, out: Path, games: Games) -> None:
    """The average of E56's three last nets against Deep, on the deals each of them played."""
    names, before = list(plan["train"]), json.loads((e56 / "summary.json").read_text())
    arms, chosen = plan["start"]["runs"], before["call"]
    summary = {"reports": {}, "chosen_by_e56": chosen}
    (out / "nets").mkdir(parents=True, exist_ok=True)
    for s in names:
        net = out / "nets" / f"{s}.bin"
        # A set's file is W . its cards and the shared rest, so averaging the files averages the nets.
        average.write_weights(net, *average.average([e56 / "nets" / f"{a}-r{plan['start']['round']}" / f"{s}.bin" for a in arms]))
        summary["reports"][s] = games.play("soup", s, net, plan["deep"], plan["start"]["pairs"], plan["start"]["seed"])
        write_json(out / "summary.json", summary)
    summary["total"] = {"soup": total(summary["reports"]), **before["total"]}
    summary["gain"] = {a: mean_gain([gain(scores(games.path("soup", s)), scores(e56 / "evals" / f"{a}-{s}.json")) for s in names])
                       for a in arms}
    summary["better"] = "soup" if summary["gain"][chosen]["gain"] > 0 else chosen
    write_json(out / "summary.json", summary)
    print(json.dumps({"state": "done", **{k: summary[k] for k in ("better", "total", "gain")}}), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--plan", "--kit", "--decklogic", "--runs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--e56-soup", action="store_true", help="only the average of E56's nets against Deep")
    parser.add_argument("--smoke", action="store_true", help="two two-minute rounds, a snapshot per update, 4-pair matches")
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    if args.smoke:
        plan = {**plan, "rounds": 2, "round_hours": 1 / 30, "snapshot_every": 1, "pairs": 4, "track_pairs": 4, "fresh": plan["track"]}
    kit, decklogic, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    names, home, every = list(plan["train"]), plan["start"]["home"], plan["snapshot_every"]
    actor = kit / ACTOR
    pack = {s: decklogic / f"etl/sim/sim_{s}.json.gz" for s in names}
    decks, pod = ({s: runs / plan["train"][s][k] for s in names} for k in ("pool", "pod"))
    for s in names:
        if digest(decks[s]) != plan["train"][s]["pool_sha256"] or digest(pod[s]) != plan["train"][s]["pod_sha256"]:
            raise SystemExit(f"{s}: the decks are not the plan's")
    out.mkdir(parents=True, exist_ok=True)
    games = Games(plan, actor, pack, pod, out, args.workers)
    e56 = runs / plan["start"]["run"]
    if args.e56_soup:
        e56_soup(plan, e56, out, games)
        return 0

    # The start: the average of E56's nets if it did better against Deep than the one E56's rule chose, else that one.
    if args.smoke:
        better, first = "E56's start (trial)", [e56 / "init"]
    else:
        better = json.loads((runs / plan["start"]["match"] / "summary.json").read_text())["better"]
        first = [e56 / a for a in (plan["start"]["runs"] if better == "soup" else [better])]
    frozen = {"plan": plan, "smoke": args.smoke, "start": [str(f) for f in first], "kit": json.loads((kit / "manifest.json").read_text()),
              "recipe": RECIPE, "input_sha256": {str(p): digest(p) for p in (*pack.values(), *decks.values(), *pod.values())},
              "source_sha256": {p.name: digest(p) for p in (*(HERE / f for f in ("soup.py", "mix.py", "opponents.py", "confirm_budget.py",
                                "beat_deep.py", "sixset.py")), HERE.parent / "mechanics.json", *sorted(HERE.parent.glob("*.py")))}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)

    import train_multi

    tables = {}
    for s in names:
        with gzip.open(pack[s]) as handle:
            tables[s] = train_multi.feature_table(json.load(handle), [], v2=plan["start"]["features"] == "v2")

    def nets_of(tag: str, snaps: list[Path]) -> dict[str, Path]:
        folder = out / "nets" / tag
        folder.mkdir(parents=True, exist_ok=True)
        return {s: fold(snaps, tables[s], home, folder / f"{s}.bin") for s in names}

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "start": better, "runs": {}, "track": {}, "reports": {}, "total": {}, "gain": {}}

    def save() -> None:
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    start_snaps = [s for f in first for s in last_snaps(f, plan["start"]["snapshot_every"], False)]
    start_net = nets_of("start", start_snaps)
    start = out / "merged-r0"
    merge(first, start, home, plan["start"]["snapshot_every"], plan["pool_max"])
    copies, long = plan["arms"]["soup"]["copies"], out / "long"
    begin(start, long)

    def command(work: Path, seconds: float, seed: int, mine: range, threads: int) -> list[str]:
        cmd = ["taskset", "-c", ",".join(map(str, mine)), sys.executable, "-u", str(HERE.parent / "train_multi.py"),
               "--actor", str(actor), "--work", str(work), "--init", "unused", "--eval-decks", str(kit / POD),
               "--features", plan["start"]["features"], "--iters", "1000000", "--max-seconds", str(seconds), "--games", str(plan["games"]),
               "--seed", str(seed), "--workers", str(plan["workers_per_set"]), "--threads", str(threads), "--snapshot-every", str(every),
               "--pool-max", str(plan["pool_max"]), "--actor-timeout", str(plan["actor_timeout_s"]), "--parallel-sets", *RECIPE]
        for s in names:
            cmd += ["--set", f"{s}={pack[s]}:{decks[s]}"]
        return cmd

    def train(jobs: list[tuple[str, list[str]]], wait: str) -> None:
        running = []
        for name, cmd in jobs:
            with (out / f"{name}.log").open("ab") as log:
                running.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "OMP_WAIT_POLICY": wait}))
        failed = [name for (name, _), p in zip(jobs, running) if p.wait()]
        if failed:
            raise SystemExit(f"{', '.join(failed)} stopped; see its log")

    def record(key: str, work: Path) -> None:
        rows = [json.loads(x) for x in (work / "metrics.jsonl").read_text().splitlines()]
        summary["runs"][key] = {
            "updates": len(rows), "hours": json.loads((work / "state.json").read_text())["seconds"] / 3600,
            "decisions": sum(x["recorded"] for x in rows), "hung": sum(sum(x["hung"].values()) for x in rows),
            "faults": sum(x["invalid"] for x in rows), "alarms": sorted({a for x in rows for a in x["alarms"]})}

    def track(key: str, snaps: list[Path]) -> None:
        tag = key.replace(":", "-")
        made = nets_of(tag, snaps)
        summary["track"][key] = {s: games.play(f"r{tag}-vs-start", s, made[s], f"mlp:{start_net[s]}", plan["track_pairs"],
                                               plan["track"][0]) for s in names}
        save()

    save()
    hour, n = plan["round_hours"] * 3600, plan["arms"]["soup"]["cpus_each"]
    for r in range(1, plan["rounds"] + 1):
        if (out / f"merged-r{r}" / "state.json").exists() and f"{r}:long12" in summary["track"]:
            continue
        print(json.dumps({"state": "training", "round": r}), flush=True)
        three = [out / f"soup-r{r}-{i + 1}" for i in range(copies)]
        for work in three:
            begin(out / f"merged-r{r - 1}", work)
        train([(f"soup-{i + 1}", command(work, hour, plan["seeds"][i], range((i + r) % copies * n, (i + r) % copies * n + n), n))
               for i, work in enumerate(three)], "PASSIVE")
        train([("long", command(long, r * hour, plan["seeds"][0], range(plan["arms"]["long"]["cpus"]), plan["arms"]["long"]["threads"]))],
              "ACTIVE")
        for i, work in enumerate(three):
            record(f"{r}:soup-{i + 1}", work)
        record(f"{r}:long", long)
        each = [last_snaps(work, every, args.smoke) for work in three]
        track(f"{r}:soup", [s for snaps in each for s in snaps])
        if r == plan["rounds"]:
            for i, snaps in enumerate(each):
                track(f"{r}:soup-{i + 1}", snaps)
        own = json.loads((long / "state.json").read_text())["pool"]
        track(f"{r}:long", last_snaps(long, every, args.smoke))
        track(f"{r}:long12", [Path(p) for p in own[-copies * LATE:]])
        merge(three, out / f"merged-r{r}", home, every, plan["pool_max"], args.smoke)
        keep = {*own, *json.loads((out / f"merged-r{r}" / "state.json").read_text())["pool"]}
        prune([long / "pool", *(p / "pool" for p in out.glob("soup-r*"))], keep, home)

    for s in names:
        for a in plan["arms"]:
            net = out / "nets" / f"{plan['rounds']}-{a}" / f"{s}.bin"
            summary["reports"][f"{a}:{s}"] = games.play(f"{a}-vs-deep", s, net, plan["deep"], plan["pairs"], plan["fresh"][0])
            save()
    base = plan["baseline"]
    summary["total"] = {a: total({s: summary["reports"][f"{a}:{s}"] for s in names}) for a in plan["arms"]}
    summary["gain"] = {a: mean_gain([gain(scores(games.path(f"{a}-vs-deep", s)), scores(games.path(f"{base}-vs-deep", s))) for s in names])
                       for a in plan["arms"] if a != base}
    summary["call"] = call(plan, {a: t["score"] for a, t in summary["total"].items()}, summary["gain"])
    save()
    print(json.dumps({"state": "done", "call": summary["call"], "total": summary["total"], "gain": summary["gain"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
