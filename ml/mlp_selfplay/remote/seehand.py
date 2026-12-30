"""E62: how much is knowing the opponent's hand worth to a net that plays without search?

One arm, `hand`, goes on from MagicLP-9 exactly as E60's `base` arm did (same start, recipe, hours, CPUs, seeds and decks),
except that every net seat in training is also shown the opponent's hand. The hand is an object group of its own, read
through new weights that start at zero, so the first net plays exactly as MagicLP-9 does. It is cheating, so the net is of no
use by itself: it says how much a net could gain at most by remembering what the opponent has shown.

E60's `base` is the control, already trained and scored on the deals `hand` plays here. After every third hour the net also
plays MagicLP-9 twice on the same deals, once with the hand and once `blind`, with the hand's weights set to zero. If being
blinded costs nothing, the net has not learned to use the hand, and a small gain says nothing. Rerun to resume.

    python seehand.py --plan plans/e62.json --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--smoke]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
from confirm_budget import fold  # noqa: E402
from mix import total  # noqa: E402
from opponents import mean_gain  # noqa: E402
from race import ACTOR, digest  # noqa: E402
from rates import common_gain, deep_match, hold, played, same_deals  # noqa: E402
from sixset import POD, RECIPE  # noqa: E402
from soup import Games, last_snaps, merge  # noqa: E402
from zero import check_disk, recover, room, tidy, write_json  # noqa: E402

ARM, LAYER = "hand", "tr1.weight"


def new_columns(n_in: int, obj: int, f_global: int) -> slice:
    """The first trunk layer's columns for the hand: its pooled group comes after the others and before the globals."""
    return slice(n_in - f_global - 2 * obj, n_in - f_global)


def widen(ckpt: dict) -> dict:
    """The same net with one more object group whose weights are zero, and Adam's state with nothing seen there yet."""
    import torch

    obj, enc = ckpt["sizes"]["obj"], ckpt["encoder"]
    at = enc["n_groups"] * 2 * obj
    if ckpt["net"][LAYER].shape[1] != at + enc["f_global"]:
        raise SystemExit("the start's first trunk layer is not laid out as expected")
    if ckpt["sizes"]["attn"]:
        raise SystemExit("attention would mix the hand into every object, so the net would not start as it was")
    grow = lambda w: torch.cat([w[:, :at], w.new_zeros(w.shape[0], 2 * obj), w[:, at:]], dim=1)  # noqa: E731
    learned = [n for n in ckpt["net"] if n != "emb.table"]
    state = ckpt["opt"]["state"]
    order = [k for g in ckpt["opt"]["param_groups"] for k in g["params"]]
    if [state[k]["exp_avg"].shape for k in order] != [ckpt["net"][n].shape for n in learned]:
        raise SystemExit("the optimizer's state does not match the net")
    k = order[learned.index(LAYER)]
    state = {**state, k: {n: grow(v) if n.startswith("exp_avg") else v for n, v in state[k].items()}}
    net = {**ckpt["net"], LAYER: grow(ckpt["net"][LAYER])}
    return {**ckpt, "net": net, "ref": net, "opt": {**ckpt["opt"], "state": state},
            "encoder": {**enc, "n_groups": enc["n_groups"] + 1}}


def prepare_start(control: Path, start: Path) -> None:
    """The control arm's own start, widened. Its opponents are used where they lie."""
    import torch

    if (start / "state.json").exists():
        return
    start.mkdir(parents=True, exist_ok=True)
    torch.save(widen(torch.load(control / "start/ckpt.pt", map_location="cpu")), start / "ckpt.pt")
    write_json(start / "state.json", json.loads((control / "start/state.json").read_text()))


def blind(net: Path, out: Path) -> Path:
    """The same net with the hand's weights at zero: it plays as if it were not shown."""
    header, tensors = average.read_weights(net)
    shape = {n: a.shape for n, a in tensors}
    f_global = shape[LAYER][1] % (2 * shape["obj2.weight"][0])
    hand = new_columns(shape[LAYER][1], shape["obj2.weight"][0], f_global)
    done = []
    for n, a in tensors:
        if n == LAYER:
            a = a.copy()
            a[:, hand] = 0
        done.append((n, a))
    out.parent.mkdir(parents=True, exist_ok=True)
    average.write_weights(out, header, done)
    return out


def beats(t: dict) -> bool:
    """Whether a net's mean over the sets is above one half by more than 2 SE."""
    return t["score"] - 0.5 > 2 * t["paired_se"]


def verdict(plan: dict, gain: dict, used: dict) -> str:
    """`gain`: hand minus base against Deep (against the start if hand did not earn a match with Deep). `used`: hand minus blind against the start."""
    if gain["gain"] >= plan["worth"] and gain["gain"] > 2 * gain["paired_se"]:
        return "worth it: try giving the net a memory"
    if used["gain"] > 2 * used["paired_se"] and used["gain"] >= plan["uses"]:
        return "not worth it: drop memory"
    return "unclear: the net has not learned to use the hand"


def check_control(plan: dict, control: Path) -> dict:
    """E60's plan must be this one except for the arms, and its base arm must be scored."""
    summary, was = (json.loads((control / f).read_text()) for f in ("summary.json", "manifest.json"))
    if any(plan[k] != was["plan"][k] for k in plan["as_control"]) or was["recipe"] != RECIPE:
        raise SystemExit("the control was not run as this plan is")
    if plan["baseline"] not in summary["total"]:
        raise SystemExit("the control has not been scored against Deep yet")
    return summary


def write_result(out: Path, plan: dict, summary: dict, control: dict) -> None:
    names, base = list(plan["train"]), plan["baseline"]
    cell = lambda r: f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else ""  # noqa: E731
    lines = [f"# {plan['name']}: {plan['title']} ({plan['engine']})", "",
             "`hand` is shown the opponent's hand; `base` is E60's control arm. Both are three runs averaged after every hour.", "",
             "## Training", "", "| hour | run | updates | median KL | entropy | explained variance | calls played again after a stall | "
             "engine faults | alarms |", "|" + "---|" * 9]
    lines += [f"| {k.replace(':', ' | ')} | {x['updates']:,} | {x['kl']:.4f} | {x['entropy']:.3f} | {x['ev']:.3f} | {x['hung']} | "
              f"{x['faults']} | {', '.join(x['alarms'])} |" for k, x in summary["runs"].items()]
    lines += ["", f"## Against {plan['start']['name']} ({plan['track_pairs']:,} pairs a set, tracking seed)", "",
              "| hour | net | " + " | ".join(names) + " | mean |", "|" + "---|" * (len(names) + 3)]
    for r in range(plan["track_every"], plan["rounds"] + 1, plan["track_every"]):
        for net, t in (("base", control["track"].get(f"{r}:{base}")), ("hand", summary["track"].get(f"{r}:hand")),
                       ("hand, blind", summary["track"].get(f"{r}:blind"))):
            if t and f"{r}:hand" in summary["track"]:
                m = total(t)
                lines.append(f"| {r} | {net} | " + " | ".join(f"{t[s]['score']:.3f}" for s in names)
                             + f" | {m['score']:.4f} ± {m['paired_se']:.4f} |")
    lines += ["", f"## Raw against {plan['deep']} (seed {plan['match_seed']:,}, {plan['pairs']:,} pairs a set)", "",
              "| set | base | hand |", "|---|---|---|"]
    lines += [f"| {s} | {cell(control['reports'].get(f'{base}:{s}'))} | {cell(summary['reports'].get(s))} |" for s in names]
    if "no_deep" in summary:
        lines += ["", summary["no_deep"] + ".", ""]
        lines += [f"- {k}: {g['gain']:+.4f} ± {g['paired_se']:.4f}" for k, g in summary["gain"].items()]
    elif "call" in summary:
        lines += ["| **mean of all sets** | " + " | ".join(f"{t['score']:.4f} ± {t['paired_se']:.4f}" for t in (
                  control["total"][base], summary["total"])) + " |", ""]
        lines += [f"- {k}: {g['gain']:+.4f} ± {g['paired_se']:.4f}" for k, g in summary["gain"].items()]
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    if "call" in summary:
        lines.append(f"**Call: {summary['call']}.**")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--plan", "--kit", "--decklogic", "--runs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--smoke", action="store_true", help="two one-minute hours, a snapshot per update, 4-pair matches, no control")
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    kit, decklogic, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    control_dir = runs / plan["control"]
    if args.smoke:
        plan = {**plan, "rounds": 2, "round_hours": 1 / 60, "track_every": 2, "snapshot_every": 1, "pairs": 4, "track_pairs": 4}
        control = {"track": {}, "reports": {}}
    else:
        control = check_control(plan, control_dir)
    names, home, every, last = list(plan["train"]), plan["home"], plan["snapshot_every"], plan["rounds"]
    actor = kit / ACTOR
    pack = {s: decklogic / f"etl/sim/sim_{s}.json.gz" for s in names}
    decks, pod = ({s: runs / plan["train"][s][k] for s in names} for k in ("pool", "pod"))
    for s in names:
        if digest(decks[s]) != plan["train"][s]["pool_sha256"] or digest(pod[s]) != plan["train"][s]["pod_sha256"]:
            raise SystemExit(f"{s}: the decks are not the plan's")
    start_net = {s: runs / plan["start"]["nets"] / f"{s}.bin" for s in names}
    out.mkdir(parents=True, exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "recipe": RECIPE, "kit": json.loads((kit / "manifest.json").read_text()),
              "input_sha256": {str(p): digest(p) for p in (*pack.values(), *decks.values(), *pod.values(), *start_net.values())},
              "source_sha256": {p.name: digest(p) for p in (*sorted(HERE.glob("*.py")), HERE.parent / "mechanics.json",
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
    prepare_start(control_dir, out / "start")
    games = Games(plan, actor, pack, pod, out, 3 * room(plan, out))
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"done": [], "runs": {}, "track": {}, "reports": {}}

    def save() -> None:
        write_json(summary_path, summary)
        write_result(out, plan, summary, control)

    def command(work: Path, seed: int, mine: range) -> list[str]:
        cmd = ["taskset", "-c", ",".join(map(str, mine)), sys.executable, "-u", str(HERE.parent / "train_multi.py"),
               "--actor", str(actor), "--work", str(work), "--init", "unused", "--eval-decks", str(kit / POD),
               "--features", plan["features"], "--iters", "1000000", "--max-seconds", str(plan["round_hours"] * 3600),
               "--games", str(plan["games"]), "--seed", str(seed), "--workers", str(plan["workers_per_set"]),
               "--threads", str(len(mine)), "--snapshot-every", str(every), "--pool-max", str(plan["pool_max"]),
               "--actor-timeout", str(plan["actor_timeout_s"]), "--parallel-sets", "--see-hand", *RECIPE,
               "--lr-max", str(plan["lr_max"])]
        for s in names:
            cmd += ["--set", f"{s}={pack[s]}:{decks[s]}"]
        return cmd

    merged = lambda r: out / f"{ARM}-r{r}" if r else out / "start"  # noqa: E731
    folders = lambda r: [out / f"{ARM}-r{r}-{i + 1}" for i in range(3)]  # noqa: E731
    save()
    for r in range(1, last + 1):
        if r in summary["done"]:
            continue
        check_disk(out, plan["min_free_gb"])
        n = room(plan, out)
        games.workers = 3 * n
        print(json.dumps({"state": "training", "hour": r, "cpus": 3 * n}), flush=True)
        works, running = folders(r), []
        for i, work in enumerate(works):
            recover(merged(r - 1), work)
            hold(work, plan["lr_max"])
            slot = (i + r) % 3 * n
            with (out / f"{ARM}-{i + 1}.log").open("ab") as log:
                running.append(subprocess.Popen(command(work, plan["seeds"][i], range(slot, slot + n)), stdout=log,
                                                stderr=subprocess.STDOUT, env={**os.environ, "OMP_WAIT_POLICY": "PASSIVE"}))
        if any([p.wait() for p in running]):
            raise SystemExit(f"training stopped in hour {r}; see the logs")
        for i, work in enumerate(works):
            rows = [json.loads(x) for x in (work / "metrics.jsonl").read_text().splitlines()]
            summary["runs"][f"{r}:{ARM}-{i + 1}"] = {
                "updates": len(rows), "cpus": n, "kl": statistics.median(x["kl"] for x in rows),
                "entropy": statistics.mean(x["entropy"] for x in rows), "ev": statistics.mean(x["explained_variance"] for x in rows),
                "hung": sum(sum(x["hung"].values()) for x in rows), "faults": sum(x["invalid"] for x in rows),
                "alarms": sorted({a for x in rows for a in x["alarms"]})}
        if r % plan["track_every"] == 0:
            snaps = [p for work in works for p in last_snaps(work, every, args.smoke)]
            where = {k: out / "nets" / f"{r}-{k}" for k in (ARM, "blind")}
            where[ARM].mkdir(parents=True, exist_ok=True)
            nets = {ARM: {s: fold(snaps, tables[s], home, where[ARM] / f"{s}.bin") for s in names}}
            nets["blind"] = {s: blind(nets[ARM][s], where["blind"] / f"{s}.bin") for s in names}
            for k in nets:
                summary["track"][f"{r}:{k}"] = {s: games.play(f"r{r}-{k}-vs-start", s, nets[k][s], f"mlp:{start_net[s]}",
                                                             plan["track_pairs"], plan["track"][0]) for s in names}
        merge(works, merged(r), home, every, plan["pool_max"], args.smoke)
        summary["done"].append(r)
        save()
        tidy([w for q in summary["done"] for w in folders(q)], set(json.loads((merged(r) / "state.json").read_text())["pool"]))

    of = lambda tag: {s: played(games.path(tag, s)) for s in names}  # noqa: E731
    over = lambda a, b: mean_gain([common_gain(a[s], b[s]) for s in names])  # noqa: E731
    used = over(of(f"r{last}-{ARM}-vs-start"), of(f"r{last}-blind-vs-start"))
    summary["gain"] = {"hand minus blind, against the start": used}
    if not args.smoke and not beats(total(summary["track"][f"{last}:{ARM}"])):
        theirs = {s: played(control_dir / "evals" / f"r{last}-{plan['baseline']}-vs-start-{s}.json") for s in names}
        gain = over(of(f"r{last}-{ARM}-vs-start"), theirs)
        summary["gain"]["hand minus base, against the start"] = gain
        summary["no_deep"] = f"hand does not beat {plan['start']['name']} by more than 2 SE, so it does not play Deep"
        summary["call"] = verdict(plan, gain, used)
        save()
        print(json.dumps({"state": "done", **{k: summary[k] for k in ("call", "gain", "no_deep")}}), flush=True)
        return 0
    for s in names:
        games.workers = 3 * room(plan, out)
        summary["reports"][s] = deep_match(games, "hand-vs-deep", s, out / "nets" / f"{last}-{ARM}" / f"{s}.bin", plan["pairs"],
                                           plan["match_seed"])
        save()
    summary["total"] = total(summary["reports"])
    if args.smoke:
        summary["call"] = "trial"
        write_json(summary_path, summary)
    else:
        theirs = {s: control_dir / "evals" / f"{plan['baseline']}-vs-deep-{s}.json" for s in names}
        for s in names:
            same_deals(games.path("hand-vs-deep", s), theirs[s])
        gain = over(of("hand-vs-deep"), {s: played(p) for s, p in theirs.items()})
        summary["gain"]["hand minus base, against Deep"] = gain
        summary["call"] = verdict(plan, gain, used)
        save()
    print(json.dumps({"state": "done", **{k: summary[k] for k in ("call", "total", "gain")}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
