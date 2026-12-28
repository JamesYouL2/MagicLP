"""Which learning rate (E59), and which weight on a zero-avoiding term (E60), should training go on with?

The rate in use comes from an adaptive rule that aims for a KL of 0.01 per update, but the net only moves about 0.003, so
the rule always pushes up and the rate has sat at its cap, 1e-4. Here only the rate changes. Every arm goes on from E58's
start, for E58's hours of the whole machine, in the format E58 chose (three runs averaged after every round, or one long
run), with E58's seeds and decks:

  low    3e-5 all the way
  decay  1e-4 in the first round, down to 1e-5 in the last

`base`, 1e-4, is E58's winning arm, already trained and scored on the deals the arms play here. The arms take turns by
the round. Whatever the rule says, the average of the last nets of base, low and decay then plays Deep on the same deals.

E60 (plans/e60.json) keeps all of this and the learning rate E59 chose, whose arm is its base. Its arms add
`uniform_coef` x KL(uniform || pi) to the loss, which grows as the net gives any legal move a chance near zero.
Rerun to resume.

    python rates.py --plan plans/e59.json --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--smoke]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
from beat_deep import gain  # noqa: E402
from confirm_budget import fold  # noqa: E402
from mix import total  # noqa: E402
from opponents import call, mean_gain  # noqa: E402
from race import ACTOR, KNOWLEDGE, digest, write_json  # noqa: E402
from sixset import POD, RECIPE  # noqa: E402
from soup import Games, begin, last_snaps, merge, prune  # noqa: E402

BASE = "base"


def cap(arm: dict, r: int) -> float:
    """The arm's highest learning rate in round r. The rule holds the rate there unless the net moves far enough."""
    return arm["lr_max"][min(r, len(arm["lr_max"])) - 1]


def baseline(plan: dict, runs: Path, smoke: bool) -> dict:
    """The arm the new ones are measured against: E58's winner, or with `rates_run`, the winner of that run of E59.
    Both drivers lay out nets/, evals/ and summary.json alike, so `run` and `arm` find its nets, matches and scores."""
    def called(run: Path) -> tuple[dict, str | None]:
        summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() or not smoke else {}
        if "call" not in summary and not smoke:
            raise SystemExit(f"{run.name} has not finished: its winner is the baseline")
        return summary, summary.get("call")

    run = runs / plan["base_run"]
    summary, won = called(run)
    won = won or "soup"
    out = {"format": won, "run": run, "arm": won, "summary": summary, "lr_max": [1e-4], "name": f"E58's {won} arm at 1e-4"}
    if "rates_run" in plan:
        run = runs / plan["rates_run"]
        summary, rate = called(run)
        if rate and rate != BASE:
            lr_max = json.loads((run / "manifest.json").read_text())["plan"]["arms"][rate]["lr_max"]
            out |= {"run": run, "arm": rate, "summary": summary, "lr_max": lr_max, "name": f"E59's {rate} arm"}
    return out


def hold(run: Path, most: float) -> None:
    """Bring the run's learning rate down to `most` before it trains; the trainer itself only does so after an update."""
    import torch

    ckpt = torch.load(run / "ckpt.pt", map_location="cpu")
    if any(g["lr"] > most for g in ckpt["opt"]["param_groups"]):
        for g in ckpt["opt"]["param_groups"]:
            g["lr"] = min(g["lr"], most)
        torch.save(ckpt, run / "ckpt.pt.tmp")
        (run / "ckpt.pt.tmp").replace(run / "ckpt.pt")


def join(parts: list[dict | None], decks: list[tuple[int, int]]) -> dict:
    """One report from a report per pair. A pair that could not be played (None) is left out of the score."""
    done = [(k, p) for k, p in enumerate(parts) if p is not None]
    first = done[0][1]
    if any(p[key] != first[key] for _, p in done for key in ("engine", "pack_checksum", "a", "b", "encoder")):
        raise SystemExit("the pairs were not all played by the same nets and engine")
    scores = [p["pair_scores"][0] if p else None for p in parts]
    played = [x for x in scores if x is not None]
    mean = sum(played) / len(played)
    totals = {k: sum(p["totals"][k] for _, p in done) for k in ("games", "capped", "invalid", "errors", "internal")}
    return {**{k: first[k] for k in ("engine", "pack_checksum", "a", "b", "encoder")}, "pairs": len(parts), "score": mean,
            "paired_se": (sum((x - mean) ** 2 for x in played) / max(len(played) - 1, 1) / len(played)) ** 0.5,
            "pair_scores": scores, "unplayed": [k for k, p in enumerate(parts) if p is None], "totals": totals,
            "pair_games": [{**p["pair_games"][0], "decks": list(d)} if p else {"decks": list(d)} for p, d in zip(parts, decks)]}


def deep_match(games: Games, tag: str, s: str, net: Path, pairs: int, seed: int) -> dict:
    """soup.py's match against Deep on the same deals, each pair in a process of its own. On FDN a pair of triggers can
    set each other off for ever, and Deep's look-ahead then takes all the memory: that must cost one pair, not the match."""
    path, plan = games.path(tag, s), games.plan
    if not path.exists():
        print(json.dumps({"state": "match", "tag": tag, "set": s, "pairs": pairs}), flush=True)
        pod = json.loads(games.pod[s].read_text())
        pod = pod if isinstance(pod, list) else pod["decks"]
        every = [(i, h) for i in range(len(pod)) for h in range(i + 1, len(pod))]
        deals = [every[k * len(every) // pairs] for k in range(pairs)]  # a short match spreads its pairs over all deck pairs
        work = path.with_suffix("")
        work.mkdir(exist_ok=True)

        def one(k: int) -> dict | None:
            out, (i, h) = work / str(k), deals[k]
            report, decks, failed = (out.with_suffix(x) for x in (".json", ".decks", ".failed"))
            if failed.exists():
                return None
            if not report.exists():
                decks.write_text(json.dumps([pod[i], pod[h], *(d for q, d in enumerate(pod) if q not in (i, h))]))
                try:
                    # A match of n pairs deals its pair k with seed + k * the number of deck pairs.
                    subprocess.run([str(games.actor), "eval", "--pack", str(games.pack[s]), "--decks", str(decks), "--a", f"mlp:{net}",
                                    "--b", plan["deep"], "--knowledge", KNOWLEDGE, "--workers", "1", "--pairs", "1", "--limit", "1",
                                    "--seed", str(seed + k * len(every)), "--out", str(out)], check=True, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=plan["pair_timeout_s"],
                                   preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (plan["pair_memory"],) * 2))
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                    failed.write_text(str(e))
                    return None
                finally:
                    decks.unlink()
            return json.loads(report.read_text())

        with ThreadPoolExecutor(games.workers) as pool:
            parts = list(pool.map(one, range(pairs)))
        lost = sum(p is None for p in parts)
        if lost > plan["max_unplayed_pairs"]:
            raise SystemExit(f"{tag} {s}: {lost} pairs could not be played; see {work}")
        write_json(path, join(parts, deals))
        for p in work.iterdir():
            if p.suffix != ".failed":
                p.unlink()
    r = json.loads(path.read_text())
    faulted = r["totals"]["invalid"] + r["totals"]["internal"]
    if r["engine"] != plan["engine"] or r["pairs"] != pairs or r["totals"]["errors"] or faulted > plan["max_faulted_games"]:
        raise SystemExit(f"Invalid report {path}")
    return {"score": r["score"], "paired_se": r["paired_se"], "pairs": pairs, "capped": r["totals"]["capped"], "faulted": faulted,
            "unplayed": len(r["unplayed"])}


def average_nets(nets: list[Path], out: Path) -> Path:
    """One set's file is W . its cards and the shared rest, so averaging the files averages the nets."""
    out.parent.mkdir(parents=True, exist_ok=True)
    average.write_weights(out, *average.average(nets))
    return out


def played(path: Path) -> list[float | None]:
    """A match's score per pair, None where the pair was not played."""
    r = json.loads(path.read_text())
    out = set(r.get("unplayed", []))
    return [None if k in out else x for k, x in enumerate(r["pair_scores"])]


def same_deals(a: Path, b: Path) -> None:
    """Two matches can be compared pair by pair only if each pair had the same decks in both."""
    x, y = ([tuple(g["decks"]) for g in json.loads(p.read_text())["pair_games"]] for p in (a, b))
    if x != y:
        raise SystemExit(f"{a.name} and {b.name} were not played with the same decks")


def common_gain(a: list, b: list) -> dict:
    """a minus b over the pairs both matches played."""
    if len(a) != len(b):
        raise SystemExit("the two matches have different deals")
    both = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    return gain([x for x, _ in both], [y for _, y in both])


def write_result(out: Path, plan: dict, summary: dict) -> None:
    names, arms = list(plan["train"]), [BASE, *plan["arms"]]
    head, line = " | ".join(names), "---|" * len(names)
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "",
             f"Format: {summary['format']}. {BASE} is {summary['base']}.", "", "## Training", "",
             "| round | run | updates | hours | learning rate, first to last | mean rate | median KL | entropy | "
             "KL from uniform | calls played again after a stall | engine faults | alarms |",
             "|" + "---|" * 12]
    lines += [f"| {k.replace(':', ' | ')} | {x['updates']:,} | {x['hours']:.2f} | {x['lr'][0]:.1e} to {x['lr'][1]:.1e} | "
              f"{x['lr_mean']:.1e} | {x['kl']:.4f} | {x['entropy']:.3f} | {x['kl_uniform']:.2f} | {x['hung']} | "
              f"{x['faults']} | {', '.join(x['alarms'])} |"
              for k, x in summary["runs"].items()]
    lines += ["", f"## Against the start ({plan['track_pairs']:,} pairs a set, tracking seed)", "", f"| round | net | {head} | mean |",
              "|---|---|" + line + "---|"]
    for k, t in sorted(summary["track"].items(), key=lambda kt: (int(kt[0].split(":")[0]), arms.index(kt[0].split(":")[1]))):
        m = total(t)
        lines.append(f"| {k.replace(':', ' | ')} | " + " | ".join(f"{t[s]['score']:.3f}" for s in names)
                     + f" | {m['score']:.4f} ± {m['paired_se']:.4f} |")
    lines += ["", f"## Raw against {plan['deep']} (seed {plan['match_seed']:,}, {plan['pairs']:,} pairs a set)", "",
              "| set | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    cell = lambda r: f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else ""  # noqa: E731
    lines += [f"| {s} | " + " | ".join(cell(summary["reports"].get(f"{a}:{s}")) for a in arms) + " |" for s in names]
    if "call" in summary:
        t = summary["total"]
        lines += ["| **mean of all sets** | " + " | ".join(f"{t[a]['score']:.4f} ± {t[a]['paired_se']:.4f}" for a in arms) + " |", ""]
        lines += [f"- {a} minus {BASE}: {g['gain']:+.4f} ± {g['paired_se']:.4f}" for a, g in summary["gain"].items()]
    if "average" in summary:
        v = summary["average"]
        lines += ["", f"## The average of {', '.join(arms[:-1])} and {arms[-1]}, whatever the rule says", "",
                  "| set | average |", "|---|---|"]
        lines += [f"| {s} | {cell(v['reports'][s])} |" for s in names if s in v["reports"]]
        if "total" in v:
            lines += [f"| **mean of all sets** | {v['total']['score']:.4f} ± {v['total']['paired_se']:.4f} |", ""]
            lines += [f"- average minus {a}: {g['gain']:+.4f} ± {g['paired_se']:.4f}" for a, g in v["gain"].items()]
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
    plan = json.loads(Path(args.plan).read_text())
    if args.smoke:
        plan = {**plan, "rounds": 2, "round_hours": 1 / 30, "track_every": 1, "snapshot_every": 1, "pairs": 4, "track_pairs": 4}
    kit, decklogic, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    names, home, every = list(plan["train"]), plan["home"], plan["snapshot_every"]
    actor, e58 = kit / ACTOR, runs / plan["base_run"]
    pack = {s: decklogic / f"etl/sim/sim_{s}.json.gz" for s in names}
    decks, pod = ({s: runs / plan["train"][s][k] for s in names} for k in ("pool", "pod"))
    for s in names:
        if digest(decks[s]) != plan["train"][s]["pool_sha256"] or digest(pod[s]) != plan["train"][s]["pod_sha256"]:
            raise SystemExit(f"{s}: the decks are not the plan's")
    ref = baseline(plan, runs, args.smoke)
    before, base_arm, form = ref["summary"], ref["arm"], plan["formats"][ref["format"]]
    arms = {a: {"lr_max": ref["lr_max"], **spec} for a, spec in plan["arms"].items()}
    out.mkdir(parents=True, exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "base": ref["name"], "recipe": RECIPE,
              "kit": json.loads((kit / "manifest.json").read_text()),
              "input_sha256": {str(p): digest(p) for p in (*pack.values(), *decks.values(), *pod.values(), e58 / "merged-r0/ckpt.pt")},
              "source_sha256": {p.name: digest(p) for p in (*(HERE / f for f in ("rates.py", "soup.py", "mix.py", "opponents.py",
                                "confirm_budget.py", "beat_deep.py", "sixset.py")), HERE.parent / "mechanics.json",
                                *sorted(HERE.parent.glob("*.py")))}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)

    import train_multi

    tables = {}
    for s in names:
        with gzip.open(pack[s]) as handle:
            tables[s] = train_multi.feature_table(json.load(handle), [], v2=plan["features"] == "v2")
    games = Games(plan, actor, pack, pod, out, args.workers)
    start, copies, n, threads = e58 / "merged-r0", form["copies"], form["cpus_each"], form["threads"]
    start_net = {s: e58 / "nets/start" / f"{s}.bin" for s in names}

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "format": f"{copies} runs averaged after every round" if copies > 1 else "one long run", "base": ref["name"],
        "done": [], "runs": {}, "reports": {}, "total": {}, "gain": {},
        "track": {f"{r}:{BASE}": t for r in range(1, plan["rounds"] + 1) if r % plan["track_every"] == 0
                  for t in [before.get("track", {}).get(f"{r}:{base_arm}")] if t and len(t) == len(names)}}

    def save() -> None:
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    def command(work: Path, seconds: float, seed: int, mine: range, spec: dict, r: int) -> list[str]:
        cmd = ["taskset", "-c", ",".join(map(str, mine)), sys.executable, "-u", str(HERE.parent / "train_multi.py"),
               "--actor", str(actor), "--work", str(work), "--init", "unused", "--eval-decks", str(kit / POD),
               "--features", plan["features"], "--iters", "1000000", "--max-seconds", str(seconds), "--games", str(plan["games"]),
               "--seed", str(seed), "--workers", str(plan["workers_per_set"]), "--threads", str(threads), "--snapshot-every", str(every),
               "--pool-max", str(plan["pool_max"]), "--actor-timeout", str(plan["actor_timeout_s"]), "--parallel-sets", *RECIPE,
               "--lr-max", str(cap(spec, r)),  # after RECIPE's own cap, so this one counts
               "--uniform-coef", str(spec.get("uniform_coef", 0.0))]
        for s in names:
            cmd += ["--set", f"{s}={pack[s]}:{decks[s]}"]
        return cmd

    def nets_of(tag: str, snaps: list[Path]) -> dict[str, Path]:
        folder = out / "nets" / tag
        folder.mkdir(parents=True, exist_ok=True)
        return {s: fold(snaps, tables[s], home, folder / f"{s}.bin") for s in names}

    save()
    hour = plan["round_hours"] * 3600
    for r in range(1, plan["rounds"] + 1):
        for arm, spec in arms.items():
            if f"{r}:{arm}" in summary["done"]:
                continue
            print(json.dumps({"state": "training", "round": r, "arm": arm}), flush=True)
            works = [out / (f"{arm}-r{r}-{i + 1}" if copies > 1 else arm) for i in range(copies)]
            running = []
            for i, work in enumerate(works):
                begin(start if r == 1 or copies == 1 else out / f"{arm}-merged-r{r - 1}", work)
                hold(work, cap(spec, r))
                slot = (i + r) % copies * n
                cmd = command(work, hour if copies > 1 else r * hour, plan["seeds"][i], range(slot, slot + n), spec, r)
                with (out / f"{arm}-{i + 1}.log").open("ab") as log:
                    running.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                    env={**os.environ, "OMP_WAIT_POLICY": "PASSIVE" if copies > 1 else "ACTIVE"}))
            if any([p.wait() for p in running]):
                raise SystemExit(f"{arm} stopped in round {r}; see its logs")
            for i, work in enumerate(works):
                rows = [json.loads(x) for x in (work / "metrics.jsonl").read_text().splitlines()]
                summary["runs"][f"{r}:{arm}-{i + 1}"] = {
                    "updates": len(rows), "hours": json.loads((work / "state.json").read_text())["seconds"] / 3600,
                    "decisions": sum(x["recorded"] for x in rows), "lr": [rows[0]["lr"], rows[-1]["lr"]],
                    "lr_mean": statistics.mean(x["lr"] for x in rows), "kl": statistics.median(x["kl"] for x in rows),
                    "entropy": statistics.mean(x["entropy"] for x in rows), "kl_uniform": statistics.mean(x["kl_uniform"] for x in rows),
                    "hung": sum(sum(x["hung"].values()) for x in rows), "faults": sum(x["invalid"] for x in rows),
                    "alarms": sorted({a for x in rows for a in x["alarms"]})}
            snaps = [p for work in works for p in last_snaps(work, every, args.smoke)]
            if r % plan["track_every"] == 0:
                made = nets_of(f"{r}-{arm}", snaps)
                summary["track"][f"{r}:{arm}"] = {s: games.play(f"r{r}-{arm}-vs-start", s, made[s], f"mlp:{start_net[s]}",
                                                               plan["track_pairs"], plan["track"][0]) for s in names}
            if copies > 1:
                merge(works, out / f"{arm}-merged-r{r}", home, every, plan["pool_max"], args.smoke)
            kept = (out / f"{arm}-merged-r{r}" if copies > 1 else works[0]) / "state.json"
            prune([p / "pool" for p in (out.glob(f"{arm}-r*") if copies > 1 else works)], set(json.loads(kept.read_text())["pool"]), home)
            summary["done"].append(f"{r}:{arm}")
            save()

    for s in names:
        if not args.smoke:
            summary["reports"][f"{BASE}:{s}"] = before["reports"][f"{base_arm}:{s}"]
        for arm in plan["arms"]:
            net = out / "nets" / f"{plan['rounds']}-{arm}" / f"{s}.bin"
            summary["reports"][f"{arm}:{s}"] = deep_match(games, f"{arm}-vs-deep", s, net, plan["pairs"], plan["match_seed"])
            save()
    if not args.smoke:
        for s in names:
            for a in plan["arms"]:
                same_deals(games.path(f"{a}-vs-deep", s), ref["run"] / "evals" / f"{base_arm}-vs-deep-{s}.json")
        base = {s: played(ref["run"] / "evals" / f"{base_arm}-vs-deep-{s}.json") for s in names}
        theirs = {BASE: base, **{a: {s: played(games.path(f"{a}-vs-deep", s)) for s in names} for a in plan["arms"]}}
        summary["total"] = {a: total({s: summary["reports"][f"{a}:{s}"] for s in names}) for a in theirs}
        summary["gain"] = {a: mean_gain([common_gain(theirs[a][s], base[s]) for s in names]) for a in plan["arms"]}
        summary["call"] = call(plan, {a: t["score"] for a, t in summary["total"].items()}, summary["gain"])
        save()
        print(json.dumps({"state": "called", "call": summary["call"], "total": summary["total"], "gain": summary["gain"]}), flush=True)

    # The average of the arms' nets, base included, whatever was called (asked 2026-12-27). The rule does not look at it.
    mean = summary.setdefault("average", {"reports": {}})
    for s in names:
        nets = [out / "nets" / f"{plan['rounds']}-{a}" / f"{s}.bin" for a in plan["arms"]]
        nets.append(start_net[s] if args.smoke else ref["run"] / "nets" / f"{plan['rounds']}-{base_arm}" / f"{s}.bin")
        net = average_nets(nets, out / "nets/average" / f"{s}.bin")
        mean["reports"][s] = deep_match(games, "average-vs-deep", s, net, plan["pairs"], plan["match_seed"])
        save()
    if args.smoke:
        print(json.dumps({"state": "done", "call": "trial"}), flush=True)
        return 0
    mine = {s: played(games.path("average-vs-deep", s)) for s in names}
    mean["total"] = total(mean["reports"])
    mean["gain"] = {a: mean_gain([common_gain(mine[s], t[s]) for s in names]) for a, t in theirs.items()}
    save()
    print(json.dumps({"state": "done", "call": summary["call"], "average": mean["total"], "over": mean["gain"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
