"""E60: a long training run from MagicLP-9, with and without a zero-avoiding term in the loss.

Three arms go on from MagicLP-9 on equal terms, an hour each in turn: `base` with today's loss, and `z001` and `z003`, which
add `uniform_coef` x KL(uniform || pi). That term grows as the net gives any legal move a chance near zero. Each arm is three
runs averaged after every hour (E58), and the average is kept as a checkpoint. At the end each arm plays Deep on the same
deals, and so does the average of the three arms' nets.

E63 uses it too, from E60's average, with arms that change how the net learns from a batch: an arm may set any of `KNOBS`.
Its plan has a `gate`: the arms are judged by their matches with an older net (MagicLP-9), not with Deep, and only their
average plays Deep, if it beats that net first.

E64 uses it from E63's average, with arms that retrain the win predictor on fresh games every so often (refresh.py). Its plan
has an `adopt`: every arm trains with the settings of the arm E63's rule chose.

E65 uses it from E63's average too, widened to mlp-enc-v4: its start names a file of weights for the new action arguments
(`columns`), and its control arm hides them (`hide_blocks`). E66 does the same with mlp-enc-v5's mana columns (`hide_mana`),
and has E65's as a third arm.

Made to run in the background for days:
- it uses only 3 x `cpus_each` logical CPUs. Write another number (1 to 5) to OUT/cpus_each to change that from the next hour.
- it stops before an hour of training if the disk has less than `min_free_gb` left, and drops what each finished hour leaves
  behind except the averages, the opponents still in use and the logs.
- rerun to resume. An hour cut off by a crash goes on from its last update, or starts again if that was half written.

    python zero.py --plan plans/e60.json --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--smoke]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
from compatibility import GROWS, widen_start  # noqa: E402
from confirm_budget import fold  # noqa: E402
from mix import total  # noqa: E402
from opponents import call, mean_gain, retable  # noqa: E402
from race import ACTOR, digest  # noqa: E402
from rates import average_nets, common_gain, deep_match, hold, played, same_deals  # noqa: E402
from sixset import POD, RECIPE  # noqa: E402
from soup import Games, begin, last_snaps, mean_optimizer, merge  # noqa: E402
from widen import widen_v5  # noqa: E402


KNOBS = ("uniform_coef", "epochs", "lr_max", "value_coef", "refresh_every", "refresh_games", "hide_blocks",
         "hide_mana")  # what an arm may change in the trainer


def knobs(plan: dict, arm: str) -> dict:
    """The arm's own settings, over those an earlier run chose (`adopt`), over the plan's learning-rate cap."""
    own = plan["arms"][arm]
    if set(own) - set(KNOBS):
        raise SystemExit(f"{arm}: an arm can only set {', '.join(KNOBS)}")
    return {"lr_max": plan["lr_max"], **plan.get("adopted", {}), **own}


def adopt(plan: dict, runs: Path) -> dict:
    """The plan with the settings of the arm an earlier run's rule chose, for every arm of this one."""
    if "adopt" not in plan:
        return plan
    earlier = json.loads((runs / plan["adopt"]["run"] / "summary.json").read_text())
    if "call" not in earlier:
        raise SystemExit(f"{plan['adopt']['run']} has not made its call yet")
    return {**plan, "adopted": plan["adopt"]["arms"][earlier["call"]]}


def beats(t: dict) -> bool:
    """Whether a net's mean over the sets is above one half by more than 2 SE."""
    return t["score"] - 0.5 > 2 * t["paired_se"]


def write_json(path: Path, value) -> None:
    """Whole or not at all: the machine may go down at any time."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def room(plan: dict, out: Path) -> int:
    """Logical CPUs for each of the three runs now, and this process (so its matches too) held to three times as many."""
    f = out / "cpus_each"
    n = int(f.read_text()) if f.exists() else plan["cpus_each"]
    if not 1 <= n <= 5:
        raise SystemExit(f"{f} must hold 1 to 5, not {n}")
    os.sched_setaffinity(0, range(3 * n))
    return n


def check_disk(out: Path, least: float) -> None:
    free = shutil.disk_usage(out).free / 2**30
    if free < least:
        raise SystemExit(f"only {free:.1f} GB free, and the plan keeps {least}: stopped before training. Free some, then rerun")


def prepare_start(plan: dict, runs: Path, start: Path, table, packs: dict, encoder: dict | None = None) -> None:
    """MagicLP-9 as a run folder: the mean of the three averages it is made of, with the plan's packs' card features. The
    opponents are the newest of each, hard-linked here so that the old runs' folders can be cleared. If the actor's `encoder` has
    more inputs than the parts had, they get the weights in the plan's `columns` file."""
    import numpy as np
    import torch

    if (start / "state.json").exists():
        return
    parts = [runs / p for p in plan["start"]["parts"]]
    ckpts = [torch.load(p / "ckpt.pt", map_location="cpu") for p in parts]
    states = [json.loads((p / "state.json").read_text()) for p in parts]
    net = {k: v if k == "emb.table" else sum(c["net"][k] for c in ckpts) / len(ckpts) for k, v in ckpts[0]["net"].items()}
    home = plan["home"]
    for name, a in average.read_weights(runs / plan["start"]["nets"] / f"{home}.bin")[1]:
        if name != "emb.weight" and not np.allclose(net[name].numpy(), a, atol=1e-5):
            raise SystemExit(f"{name}: the parts do not average to {plan['start']['name']}")
    net = retable(net, torch.as_tensor(table))
    opt = mean_optimizer([c["opt"] for c in ckpts])
    for g in opt["param_groups"]:
        g["lr"] = plan["lr_max"]
    pool, share = [], -(-plan["pool_max"] // len(parts))
    for i, s in enumerate(states):
        (start / f"pool-{i}").mkdir(parents=True, exist_ok=True)
        for snap in map(Path, s["pool"][-share:]):
            for f in [snap.with_name(f"{snap.name}-w.npz"), *(snap.with_name(f"{snap.name}-{x}.bin") for x in plan["train"])]:
                to = start / f"pool-{i}" / f.name
                if not to.exists():
                    os.link(f, to)
            pool.append(str(start / f"pool-{i}" / snap.name))
    ckpt = {**ckpts[0], "net": net, "ref": net, "opt": opt}
    if "columns" in plan["start"]:
        columns = json.loads((HERE / plan["start"]["columns"]).read_text())["weights"]
        new = {layer: encoder[n] - ckpt["encoder"][n] for layer, (n, _) in GROWS.items()}
        ckpt = widen_start(ckpt, {**encoder, "vocab": len(table)}, columns)
        for snap in pool:  # an hour with few snapshots averages some of these with its own (soup.last_snaps), from the home files
            f = Path(f"{snap}-{home}.bin")
            header, tensors = average.read_weights(f)
            if header[5] < 5:
                tmp = f.with_name(f.name + ".tmp")
                average.write_weights(tmp, *widen_v5(header, tensors, new))
                tmp.replace(f)  # a new file: the older run's own, which was linked here, stays as it is
    torch.save(ckpt, start / "ckpt.pt")
    pool = sorted(pool, key=lambda p: int(Path(p).name.split("-")[1]))[-plan["pool_max"]:]
    sets = [{**x, "pack": str(packs[x["name"]])} for x in states[0]["sets"]]
    write_json(start / "state.json", {**states[0], "sets": sets, "iteration": max(s["iteration"] for s in states), "seconds": 0, "pool": pool})


def recover(start: Path, work: Path) -> None:
    """Begin the hour from `start`, or go on with it. A checkpoint the machine went down on is dropped, and the hour with it."""
    import torch

    try:
        if (work / "state.json").exists():
            json.loads((work / "state.json").read_text())
            torch.load(work / "ckpt.pt", map_location="cpu")
    except Exception as e:  # noqa: BLE001 - any unreadable file means the same thing here
        print(json.dumps({"state": "restarting the hour", "run": work.name, "why": repr(e)[:200]}), flush=True)
        shutil.rmtree(work)
    begin(start, work)


def tidy(works: list[Path], keep: set[str]) -> None:
    """Of finished hours, keep the logs and the opponents still in use (`keep`, full paths without the set)."""
    for work in works:
        for f in [work / "ckpt.pt", *work.glob("latest-*.bin"), *work.glob("shard-*"), *work.glob("probe-*")]:
            f.unlink(missing_ok=True)
        for f in (work / "pool").glob("snap-*"):
            if str(f.with_name(f.name[:11])) not in keep:
                f.unlink()


def write_result(out: Path, plan: dict, summary: dict) -> None:
    names, arms = list(plan["train"]), list(plan["arms"])
    head, line = " | ".join(names), "---|" * len(names)
    cell = lambda r: f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else ""  # noqa: E731
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "",
             f"Every arm starts from {plan['start']['name']} and is three runs averaged after every hour.", "", "## Training", "",
             "| hour | run | updates | hours | median KL | entropy | KL from uniform | calls played again after a stall | "
             "engine faults | alarms |", "|" + "---|" * 10]
    lines += [f"| {k.replace(':', ' | ')} | {x['updates']:,} | {x['hours']:.2f} | {x['kl']:.4f} | {x['entropy']:.3f} | "
              f"{x['kl_uniform']:.2f} | {x['hung']} | {x['faults']} | {', '.join(x['alarms'])} |" for k, x in summary["runs"].items()]
    if any(x.get("refreshes") for x in summary["runs"].values()):
        mean = lambda xs: f"{statistics.mean(xs):.4f}" if xs else ""  # noqa: E731
        lines += ["", "## The win predictor", "", "Mean squared error between the predicted chance to win and the result. On the updates' own "
                  "games, played by the net before it learns from them, and on the held-out games of the refreshes.", "",
                  "| hour | arm | updates' games | refreshes | before a refresh | after it |", "|" + "---|" * 6]
        for k in summary["done"]:
            xs = [summary["runs"][f"{k}-{i}"] for i in (1, 2, 3)]
            ref = [x["value_error"] for x in xs if x["value_error"]]
            lines.append(f"| {k.replace(':', ' | ')} | {mean([x['brier'] for x in xs])} | {sum(x['refreshes'] for x in xs)} | "
                         f"{mean([v[0] for v in ref])} | {mean([v[1] for v in ref])} |")
    lines += ["", f"## Against {plan['start']['name']} ({plan['track_pairs']:,} pairs a set, tracking seed)", "",
              f"| hour | net | {head} | mean |", "|---|---|" + line + "---|"]
    for k, t in sorted(summary["track"].items(), key=lambda kt: (int(kt[0].split(":")[0]), arms.index(kt[0].split(":")[1]))):
        m = total(t)
        lines.append(f"| {k.replace(':', ' | ')} | " + " | ".join(f"{t[s]['score']:.3f}" for s in names)
                     + f" | {m['score']:.4f} ± {m['paired_se']:.4f} |")
    cols, gate = [*arms, "average"], plan.get("gate")
    if gate:
        lines += ["", f"## Against {gate['name']} (seed {gate['seed']:,}, {gate['pairs']:,} pairs a set)", "",
                  "| net | " + head + " | mean |", "|---|" + line + "---|"]
        for a in cols:
            t = {s: summary.get("gate", {}).get(f"{a}:{s}") for s in names}
            if all(t.values()):
                m = total(t)
                lines.append(f"| {a} | " + " | ".join(f"{t[s]['score']:.3f}" for s in names) + f" | {m['score']:.4f} ± {m['paired_se']:.4f} |")
        if "goes_on" in summary:
            lines += [""] + [f"- {k}: {g['gain']:+.4f} ± {g['paired_se']:.4f}" for k, g in summary["gate_gain"].items()]
            lines += ["", f"The average {'beats' if summary['goes_on'] else 'does not beat'} {gate['name']} by more than 2 SE, so it "
                      f"{'plays' if summary['goes_on'] else 'does not play'} Deep."]
        cols = ["average"]
    lines += ["", f"## Raw against {plan['deep']} (seed {plan['match_seed']:,}, {plan['pairs']:,} pairs a set)", "",
              "average is the mean of the three arms' last nets, and is not part of the rule.", "",
              "| set | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    lines += [f"| {s} | " + " | ".join(cell(summary["reports"].get(f"{a}:{s}")) for a in cols) + " |" for s in names]
    if summary["total"]:
        t = summary["total"]
        lines += ["| **mean of all sets** | " + " | ".join(f"{t[a]['score']:.4f} ± {t[a]['paired_se']:.4f}" if a in t else "" for a in cols)
                  + " |", ""]
        lines += [f"- {k}: {g['gain']:+.4f} ± {g['paired_se']:.4f}" for k, g in summary["gain"].items()]
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    if "call" in summary:
        lines.append(f"**Call: {summary['call']}.**")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--plan", "--kit", "--decklogic", "--runs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--smoke", action="store_true", help="two one-minute rounds, a snapshot per update, 4-pair matches")
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    kit, decklogic, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = adopt(plan, runs)
    if args.smoke:
        small = {a: {**own, **({"refresh_every": 2, "refresh_games": 280} if "refresh_every" in own else {})} for a, own in plan["arms"].items()}
        plan = {**plan, "rounds": 2, "round_hours": 1 / 60, "track_every": 2, "snapshot_every": 1, "pairs": 4, "track_pairs": 4, "arms": small}
    names, arms, home, every = list(plan["train"]), plan["arms"], plan["home"], plan["snapshot_every"]
    actor = kit / ACTOR
    pack = {s: decklogic / f"etl/sim/sim_{s}.json.gz" for s in names}
    decks, pod = ({s: runs / plan["train"][s][k] for s in names} for k in ("pool", "pod"))
    for s in names:
        if digest(decks[s]) != plan["train"][s]["pool_sha256"] or digest(pod[s]) != plan["train"][s]["pod_sha256"]:
            raise SystemExit(f"{s}: the decks are not the plan's")
    start_net = {s: runs / plan["start"]["nets"] / f"{s}.bin" for s in names}
    out.mkdir(parents=True, exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "recipe": RECIPE, "kit": json.loads((kit / "manifest.json").read_text()),
              "input_sha256": {str(p): digest(p) for p in (*pack.values(), *decks.values(), *pod.values(), *start_net.values(),
                                                         *([HERE / plan["start"]["columns"]] if "columns" in plan["start"] else []))},
              "source_sha256": {p.name: digest(p) for p in (*(HERE / f for f in ("zero.py", "rates.py", "soup.py", "mix.py", "opponents.py",
                                "confirm_budget.py", "beat_deep.py", "sixset.py")), HERE.parent / "mechanics.json",
                                *sorted(HERE.parent.glob("*.py")))}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    for a in arms:
        knobs(plan, a)

    import numpy as np
    import train_multi

    tables = {}
    for s in names:
        with gzip.open(pack[s]) as handle:
            tables[s] = train_multi.feature_table(json.load(handle), [], v2=plan["features"] == "v2")
    order = [x["name"] for x in json.loads((runs / plan["start"]["parts"][0] / "state.json").read_text())["sets"]]
    if order != names:
        raise SystemExit("the plan's sets are not in the order the start was trained with")
    encoder = None
    if "columns" in plan["start"]:
        subprocess.run([actor, "encoder", "--pack", pack[home], "--decks", decks[home], "--out", out / "encoder"], check=True,
                       stdout=subprocess.DEVNULL)
        encoder = json.loads((out / "encoder.json").read_text())["encoder"]
    prepare_start(plan, runs, out / "start", np.concatenate([tables[s] for s in names]).astype(np.float32), pack, encoder)
    games = Games(plan, actor, pack, pod, out, 3 * room(plan, out))

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "done": [], "runs": {}, "track": {}, "reports": {}, "total": {}, "gain": {}}

    def save() -> None:
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    def command(work: Path, seed: int, mine: range, own: dict) -> list[str]:
        cmd = ["taskset", "-c", ",".join(map(str, mine)), sys.executable, "-u", str(HERE.parent / "train_multi.py"),
               "--actor", str(actor), "--work", str(work), "--init", "unused", "--eval-decks", str(kit / POD),
               "--features", plan["features"], "--iters", "1000000", "--max-seconds", str(plan["round_hours"] * 3600),
               "--games", str(plan["games"]), "--seed", str(seed), "--workers", str(plan["workers_per_set"]),
               "--threads", str(len(mine)), "--snapshot-every", str(every), "--pool-max", str(plan["pool_max"]),
               "--actor-timeout", str(plan["actor_timeout_s"]), "--parallel-sets", *RECIPE]
        for k, v in own.items():
            cmd += [f"--{k.replace('_', '-')}", str(v)]
        for s in names:
            cmd += ["--set", f"{s}={pack[s]}:{decks[s]}"]
        return cmd

    def merged(arm: str, r: int) -> Path:
        return out / f"{arm}-r{r}" if r else out / "start"

    save()
    for r in range(1, plan["rounds"] + 1):
        turn = (r - 1) % len(arms)
        for arm in [*arms][turn:] + [*arms][:turn]:
            if f"{r}:{arm}" in summary["done"]:
                continue
            check_disk(out, plan["min_free_gb"])
            n = room(plan, out)
            games.workers = 3 * n
            print(json.dumps({"state": "training", "hour": r, "arm": arm, "cpus": 3 * n}), flush=True)
            works, running = [out / f"{arm}-r{r}-{i + 1}" for i in range(3)], []
            for i, work in enumerate(works):
                recover(merged(arm, r - 1), work)
                hold(work, knobs(plan, arm)["lr_max"])
                slot = (i + r) % 3 * n
                with (out / f"{arm}-{i + 1}.log").open("ab") as log:
                    running.append(subprocess.Popen(command(work, plan["seeds"][i], range(slot, slot + n), knobs(plan, arm)),
                                                    stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "OMP_WAIT_POLICY": "PASSIVE"}))
            if any([p.wait() for p in running]):
                raise SystemExit(f"{arm} stopped in hour {r}; see its logs")
            for i, work in enumerate(works):
                rows = [json.loads(x) for x in (work / "metrics.jsonl").read_text().splitlines()]
                summary["runs"][f"{r}:{arm}-{i + 1}"] = {
                    "updates": len(rows), "hours": json.loads((work / "state.json").read_text())["seconds"] / 3600, "cpus": n,
                    "decisions": sum(x["recorded"] for x in rows), "kl": statistics.median(x["kl"] for x in rows),
                    "entropy": statistics.mean(x["entropy"] for x in rows), "kl_uniform": statistics.mean(x["kl_uniform"] for x in rows),
                    "refreshes": sum("refresh" in x for x in rows),
                    "value_error": [round(statistics.mean(x["refresh"][k] for x in rows if "refresh" in x), 5) for k in
                                    ("error_before", "error_after")] if any("refresh" in x for x in rows) else [],
                    "brier": statistics.mean(x["brier"] for x in rows),
                    "hung": sum(sum(x["hung"].values()) for x in rows), "faults": sum(x["invalid"] for x in rows),
                    "alarms": sorted({a for x in rows for a in x["alarms"]})}
            if r % plan["track_every"] == 0:
                snaps = [p for work in works for p in last_snaps(work, every, args.smoke)]
                (out / "nets" / f"{r}-{arm}").mkdir(parents=True, exist_ok=True)
                made = {s: fold(snaps, tables[s], home, out / "nets" / f"{r}-{arm}" / f"{s}.bin") for s in names}
                summary["track"][f"{r}:{arm}"] = {s: games.play(f"r{r}-{arm}-vs-start", s, made[s], f"mlp:{start_net[s]}",
                                                               plan["track_pairs"], plan["track"][0]) for s in names}
            merge(works, merged(arm, r), home, every, plan["pool_max"], args.smoke)
            summary["done"].append(f"{r}:{arm}")
            save()
            keep = {p for a in arms for k in [sum(d.endswith(f":{a}") for d in summary["done"])]
                    for p in json.loads((merged(a, k) / "state.json").read_text())["pool"]}
            tidy([out / f"{a}-r{q}-{i + 1}" for q, a in (d.split(":") for d in summary["done"]) for i in range(3)], keep)

    last, nets = plan["rounds"], {}
    for s in names:
        nets[s] = {a: out / "nets" / f"{last}-{a}" / f"{s}.bin" for a in arms}
        nets[s]["average"] = average_nets(list(nets[s].values()), out / "nets/average" / f"{s}.bin")
    base, scores, final, gate = plan["baseline"], {}, [*arms, "average"], plan.get("gate")
    over = lambda a, b: mean_gain([common_gain(scores[a][s], scores[b][s]) for s in names])  # noqa: E731
    if gate:
        pairs, summary["gate"] = 4 if args.smoke else gate["pairs"], summary.get("gate", {})
        for a in final:
            for s in names:
                games.workers = 3 * room(plan, out)
                summary["gate"][f"{a}:{s}"] = games.play(f"{a}-vs-gate", s, nets[s][a], f"mlp:{runs / gate['nets'] / f'{s}.bin'}",
                                                         pairs, gate["seed"])
            scores[a] = {s: played(games.path(f"{a}-vs-gate", s)) for s in names}
            save()
        marks = {a: total({s: summary["gate"][f"{a}:{s}"] for s in names}) for a in final}
        gains = {a: over(a, base) for a in arms if a != base}
        others = list(gains)
        summary["gate_gain"] = {**{f"{a} minus {base}": g for a, g in gains.items()},
                                **{f"{b} minus {a}": over(b, a) for i, a in enumerate(others) for b in others[i + 1:]},
                                **{f"average minus {a}": over("average", a) for a in arms}}
        summary["call"] = call(plan, {a: marks[a]["score"] for a in arms}, gains) if not args.smoke else "trial"
        summary["goes_on"] = beats(marks["average"]) or args.smoke
        final, scores = ["average"] if summary["goes_on"] else [], {}
        save()
        print(json.dumps({"state": "judged", "call": summary["call"], "goes_on": summary["goes_on"], "marks": marks}), flush=True)
    for a in final:
        for s in names:
            games.workers = 3 * room(plan, out)
            summary["reports"][f"{a}:{s}"] = deep_match(games, f"{a}-vs-deep", s, nets[s][a], plan["pairs"], plan["match_seed"])
            save()
    for a in final:
        for s in names:
            same_deals(games.path(f"{a}-vs-deep", s), games.path(f"{final[0]}-vs-deep", s))
        scores[a] = {s: played(games.path(f"{a}-vs-deep", s)) for s in names}
        summary["total"][a] = total({s: summary["reports"][f"{a}:{s}"] for s in names})
    if not gate:
        gains = {a: over(a, base) for a in arms if a != base}
        summary["gain"] = {**{f"{a} minus {base}": g for a, g in gains.items()}, **{f"average minus {a}": over("average", a) for a in arms}}
        summary["call"] = call(plan, {a: summary["total"][a]["score"] for a in arms}, gains) if not args.smoke else "trial"
    if final and plan["start"].get("match") and not args.smoke:  # the start's own match on these deals
        was = {s: runs / plan["start"]["match"] / f"{plan['start']['match_tag']}-{s}.json" for s in names}
        for s in names:
            same_deals(games.path(f"{final[0]}-vs-deep", s), was[s])
        scores["start"] = {s: played(was[s]) for s in names}
        summary["gain"].update({f"{a} minus the start": over(a, "start") for a in final})
    save()
    print(json.dumps({"state": "done", "call": summary["call"], "total": summary["total"], "gain": summary["gain"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
