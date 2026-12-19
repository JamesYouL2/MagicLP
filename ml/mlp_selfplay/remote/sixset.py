"""E44 driver: one net trained on six sets and human trophy decks; does its card knowledge reach unseen sets?

E38 trained a feature-only card embedding (train_multi.py) on three sets and found that it helps on a held-out
set but carries only 17% of the card knowledge it has on FRA. E44 is the wider test E38 left open: six sets
(the plan's `train`), every one on human trophy decks, and a set never played (the plan's `heldout`).

One arm, `six`, continues MagicLP-7 with its embedding refit as W . card features. Every mark (plan's
mark_updates updates) the SWA of its last four snapshots is folded for each set and tracked on the tracking
seed. After the last mark, the verdict matches of plans/e44.json run on its fresh seeds and its rule is applied.
Rerun to resume.

    python sixset.py --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import average  # noqa: E402
import train_multi  # noqa: E402
from train_v21 import unhealthy  # noqa: E402

PLAN = HERE / "plans" / "e44.json"
ACTOR = "target/release/examples/mlp_actor.exe"
POD = "docs/research/bot-fast-loop-2026-10-27/bot174-expired-pump/evidence/fra-curated10.json"
ARM = "six"
RECIPE = ["--lam", "0.9", "--lr-max", "0.0001", "--eta", "0.1", "--kl-target", "0.01", "--kl-stop", "0",
          "--ref-refresh", "25"]
LATE, SHUFFLE_SEED = 4, 37
INVALID_SHARE = 0.1  # of a mark's updates; above this the run stops


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def sets_of(plan: dict) -> list[str]:
    """Every set a net is folded for: the training sets (home first), then the held-out ones."""
    return [*plan["train"], *plan["heldout"]]


def track_matches(plan: dict) -> list[dict]:
    seed = plan["track"][0]
    home = next(iter(plan["train"]))
    rows = [{"pod": p, "a": ARM, "b": f"{ARM}:blank", "seed": seed} for p in (home, *plan["heldout"])]
    rows.append({"pod": home, "a": ARM, "b": plan["incumbent"]["name"], "seed": seed})
    rows.append({"pod": "HOB", "a": ARM, "b": plan["deep"], "seed": seed})
    return rows


def verdict_matches(plan: dict) -> list[dict]:
    """The plan's verdict matches. A pod's seed is the first fresh seed if its set is held out, else the second."""
    held_seed, trained_seed = plan["fresh"]
    held = [p for p, x in plan["pods"].items() if x["set"] in plan["heldout"]]
    trained = [p for p, x in plan["pods"].items() if x["set"] not in plan["heldout"]]
    seed = lambda pod: held_seed if pod in held else trained_seed  # noqa: E731
    refs = {name: [p for p, x in plan["pods"].items() if x["set"] == ref["set"]] for name, ref in plan["references"].items()}
    home = next(iter(plan["train"]))
    refs[plan["incumbent"]["name"]] = [home]
    rows = []
    for pod in held:
        rows += [{"pod": pod, "a": ARM, "b": f"{ARM}:blank", "pairs": 2000},
                 {"pod": pod, "a": ARM, "b": f"{ARM}:shuffle", "pairs": 2000}]
    for pod in trained:
        rows.append({"pod": pod, "a": ARM, "b": f"{ARM}:blank", "pairs": 2000})
    for name, pods in refs.items():
        rows += [{"pod": pod, "a": ARM, "b": name, "pairs": 2000} for pod in pods]
    for pod in plan["pods"]:
        rows.append({"pod": pod, "a": ARM, "b": plan["deep"], "pairs": 1000})
    for name, pods in refs.items():
        # an old net against Deep on one pod of its set: the recipe pod for a held-out set (E38's), else the pod
        pod = next((p for p in pods if p != plan["pods"][p]["set"]), pods[0])
        rows.append({"pod": pod, "a": name, "b": plan["deep"], "pairs": 1000})
    for pod in plan["pods"]:
        rows.append({"pod": pod, "a": ARM, "b": plan["shipped_deep"], "pairs": 1000})
    rows.append({"pod": home, "a": plan["incumbent"]["name"], "b": plan["shipped_deep"], "pairs": 1000})
    return [{**m, "seed": seed(m["pod"])} for m in rows]


def rule_needs(plan: dict, m: dict) -> bool:
    """Whether the plan's rule reads this verdict match: the arm against its blank or shuffle, or against the
    net it is compared with. Every other verdict match only describes the nets."""
    return m["a"] == ARM and (m["b"] in (f"{ARM}:blank", f"{ARM}:shuffle") or m["b"] == plan.get("compare"))


def rule(plan: dict, rep: dict) -> dict:
    """E38's ratio on every pod, and the plan's call. `rep` maps "pod:a:b" to a report."""
    def get(pod, b):
        return rep.get(f"{pod}:{ARM}:{b}")
    home = next(iter(plan["train"]))
    base = get(home, f"{ARM}:blank")
    if base is None:
        return {}
    v, v_se = base["score"] - 0.5, base["paired_se"]
    out: dict = {"value": {}, "ratio": {}}
    for pod, x in plan["pods"].items():
        blank = get(pod, f"{ARM}:blank")
        if blank is None:
            continue
        g = blank["score"] - 0.5
        out["value"][pod] = g
        if x["set"] in plan["heldout"] and v > 0:
            r = g / v
            row = {"ratio": r, "se": math.sqrt(blank["paired_se"] ** 2 + (r * v_se) ** 2) / v}
            shuffle = get(pod, f"{ARM}:shuffle")
            if shuffle is not None:
                row["beats_shuffle"] = shuffle["score"] - 0.5 > 2 * shuffle["paired_se"]
            out["ratio"][pod] = row
    trained = [out["value"][p] for p, x in plan["pods"].items() if x["set"] not in plan["heldout"] and p in out["value"]]
    if len(trained) == len(plan["train"]):
        out["trained_mean"] = sum(trained) / len(trained)
    compare = plan.get("compare")
    if compare:  # E46: "better" is a direct match against the net the plan names, on each held-out set's pod
        out["vs_compare"] = {}
        for pod in plan["heldout"]:
            r = get(pod, compare)
            if r is not None:
                out["vs_compare"][pod] = {"score": r["score"], "se": r["paired_se"],
                                          "beats": r["score"] - 0.5 > 2 * r["paired_se"]}
        if all(p in out["ratio"] and "beats_shuffle" in out["ratio"][p] and p in out["vs_compare"]
               for p in plan["heldout"]):
            works = all(out["ratio"][p]["ratio"] >= 0.5 and out["ratio"][p]["beats_shuffle"] for p in plan["heldout"])
            better = all(out["vs_compare"][p]["beats"] for p in plan["heldout"])
            out["call"] = "works" if works else "better, not enough" if better else "no"
        return out
    e38 = plan["e38_ratio"]
    if all(p in out["ratio"] and "beats_shuffle" in out["ratio"][p] for p in (*plan["heldout"], e38["pod"])):
        works = all(out["ratio"][p]["ratio"] >= 0.5 and out["ratio"][p]["beats_shuffle"] for p in plan["heldout"])
        mine = out["ratio"][e38["pod"]]
        better = mine["ratio"] - e38["ratio"] > 2 * math.sqrt(mine["se"] ** 2 + e38["se"] ** 2)
        out["call"] = "works" if works else "better, not enough" if better else "no"
    return out


def stop_reason(rows: list[dict], iters: int, mark_updates: int) -> str | None:
    """Why training cannot go on after this mark, or None. An update with an invalid action (a game the engine
    or a gauntlet bot broke, ended as a draw) is an alarm, as in E38; many of them in one mark is a stop."""
    if len(rows) < iters:
        return "short"
    if unhealthy({**rows[-1], "invalid": 0}):
        return "unhealthy"
    if sum(bool(r["invalid"]) for r in rows[-mark_updates:]) > INVALID_SHARE * mark_updates:
        return "invalid"
    return None


def mark_stats(rows: list[dict], iters: int, mark_updates: int) -> dict:
    """A mark's training numbers, from the updates up to that mark only. On a resumed run the metrics file
    already holds later updates, which are not the mark's (E46's marks 1-3 were first reported that way)."""
    rows = rows[:iters]
    steady = rows[-mark_updates:]
    return {"decisions": sum(r["recorded"] for r in rows),
            "update_s": sum(r["wall_s"] for r in steady) / len(steady),
            "alarms": sorted({a for r in steady for a in r["alarms"]}),
            "invalid_updates": sum(bool(r["invalid"]) for r in steady),
            "hung_calls": sum(sum(r.get("hung", {}).values()) for r in steady),
            "gauntlet": {p.split("@")[0]: g["score"] for p, g in steady[-1]["gauntlet"].items()}}


def shuffled(table: np.ndarray, cards: int) -> np.ndarray:
    """`table` with its card rows permuted among themselves and its token rows among themselves (row 0 stays)."""
    rng = np.random.default_rng(SHUFFLE_SEED)
    order = np.arange(table.shape[0])
    order[1:cards + 1] = 1 + rng.permutation(cards)
    order[cards + 1:] = cards + 1 + rng.permutation(table.shape[0] - cards - 1)
    return table[order]


def blanked(table: np.ndarray, row: np.ndarray) -> np.ndarray:
    out = np.repeat(row[None], table.shape[0], axis=0)
    out[0] = table[0]
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--decklogic", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="tiny budget: 2 updates a mark, 2 marks, 4-pair matches")
    parser.add_argument("--plan", default=str(PLAN), help="the plan (default E44's; E46 is the same run on features v2)")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = json.loads(Path(args.plan).read_text())
    features = plan.get("features", "v1")
    actor = kit / ACTOR
    kit_manifest = json.loads((kit / "manifest.json").read_text())
    if kit_manifest["simulator"] != plan["simulator"]:
        raise SystemExit(f"the kit is for {kit_manifest['simulator'][:9]}, the plan for {plan['simulator'][:9]}")
    names = sets_of(plan)
    home = names[0]
    packs = {s: dl / f"etl/sim/sim_{s}.json.gz" for s in names}
    decks = runs / plan["decks_dir"]
    train_decks = {s: decks / x["file"] for s, x in plan["train"].items()}
    pods = {p: decks / x["file"] for p, x in plan["pods"].items()}
    for path, want in [*((train_decks[s], x) for s, x in plan["train"].items()), *((pods[p], x) for p, x in plan["pods"].items())]:
        if digest(path) != want["sha256"]:
            raise SystemExit(f"{path} is not the plan's file")
    old = {plan["incumbent"]["name"]: plan["incumbent"], **plan["references"]}
    for name, ref in old.items():
        # a reference made after the plan was written (E46's E44 net) has no sha256 there: it is frozen below
        if ref["sha256"] is not None and digest(runs / ref["path"]) != ref["sha256"]:
            raise SystemExit(f"{runs / ref['path']} is not the plan's {name}")
    magiclp = runs / plan["incumbent"]["path"]
    marks, mark_updates, every = plan["marks"], plan["mark_updates"], plan["snapshot_every"]
    track_pairs, games = plan["track_pairs"], plan["games"]
    if args.smoke:
        marks, mark_updates, every, track_pairs, games = 2, 2, 1, 4, 4 * len(plan["train"])
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("nets", "evals"):
        (out / sub).mkdir(exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": kit_manifest,
              "pack_sha256": {s: digest(p) for s, p in packs.items()},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE.parent / "train_multi.py",
                                                            HERE.parent / "card_features.py", HERE.parent / "learn.py",
                                                            HERE.parent / "train.py"]}}
    if features == "v2":
        frozen["source_sha256"].update({p.name: digest(p) for p in [HERE.parent / "mechanics.py",
                                                                    HERE.parent / "mechanics.json"]})
    if any(ref["sha256"] is None for ref in old.values()):
        frozen["reference_sha256"] = {name: digest(runs / ref["path"]) for name, ref in old.items()}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"marks": {}, "reports": {}}

    import torch  # noqa: E402

    def init_checkpoint() -> Path:
        path = out / "init.pt"
        if not path.exists():
            subprocess.run([str(actor), "encoder", "--pack", str(packs[home]), "--decks", str(train_decks[home]),
                            "--workers", "1", "--out", str(out / "encoder")], check=True, stdout=subprocess.DEVNULL)
            enc = json.loads((out / "encoder.json").read_text())["encoder"]
            header, tensors = average.read_weights(magiclp)
            shape = {n: a.shape for n, a in tensors}
            blocks, heads = int.from_bytes(header[9:13], "little"), int.from_bytes(header[13:17], "little")
            sizes = {"emb": shape["emb.weight"][1], "obj": shape["obj2.weight"][0], "trunk": shape["tr2.weight"][0],
                     "head": shape["v1.weight"][0],
                     "depth": 2 + sum(n.startswith("tr") and n.endswith(".weight") and int(n[2:-7]) > 2 for n in shape),
                     "attn": blocks, "heads": heads or 4}
            torch.save({"net": {n: torch.from_numpy(a.copy()) for n, a in tensors}, "sizes": sizes, "encoder": enc}, path)
        return path

    def train(iters: int) -> list[dict]:
        work = out / ARM / "train"
        work.mkdir(parents=True, exist_ok=True)
        metrics = work / "metrics.jsonl"
        rows = [json.loads(x) for x in metrics.read_text().splitlines()] if metrics.exists() else []
        if len(rows) < iters:
            cmd = [sys.executable, "-u", str(HERE.parent / "train_multi.py"), "--actor", str(actor), "--work", str(work),
                   "--init", str(init_checkpoint()), "--eval-decks", str(kit / POD), "--features", features,
                   "--iters", str(iters), "--games", str(games), "--seed", str(plan["seed"]),
                   "--workers", str(args.workers), "--threads", str(args.workers), "--snapshot-every", str(every),
                   "--gauntlet", f"{plan['deep']}@format-pool-v1", "--actor-timeout", str(plan["actor_timeout_s"]),
                   "--parallel-sets", *RECIPE]
            for s in plan["train"]:
                cmd += ["--set", f"{s}={packs[s]}:{train_decks[s]}"]
            with (out / ARM / "train.log").open("ab") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            rows = [json.loads(x) for x in metrics.read_text().splitlines()]
        return rows[:iters]

    def build_nets(mark: int, iters: int) -> dict[str, dict[str, Path]]:
        """The SWA of the last LATE snapshots, folded for every set, with each set's blank and the held-out
        sets' shuffles. Blank rows are the mean card row of the training sets."""
        folder = out / "nets" / f"{ARM}-k{mark:02d}"
        done = folder / "nets.json"
        if done.exists():
            return {s: {k: Path(v) for k, v in d.items()} for s, d in json.loads(done.read_text()).items()}
        folder.mkdir(parents=True, exist_ok=True)
        pool = out / ARM / "train" / "pool"
        snaps = [pool / f"snap-{iters - k * every:06d}" for k in range(LATE) if iters - k * every > 0]
        w = np.mean([np.load(f"{s}-w.npz")["w"] for s in snaps], axis=0)
        tables, cards = {}, {}
        for s in names:
            with gzip.open(packs[s]) as handle:
                pack = json.load(handle)
            tables[s], cards[s] = train_multi.feature_table(pack, [], v2=features == "v2") @ w, len(pack["cards"])
        blank_row = np.concatenate([tables[s][1:] for s in plan["train"]]).mean(0)
        header, tensors = average.average([f"{s}-{home}.bin" for s in snaps])
        trunk = [(n, a) for n, a in tensors if n != "emb.weight"]

        def write(name: str, table: np.ndarray) -> Path:
            path = folder / f"{name}.bin"
            average.write_weights(path, header, [("emb.weight", table.astype(np.float32)), *trunk])
            return path

        nets = {}
        for s in names:
            nets[s] = {"feat": write(f"{s}-feat", tables[s]), "blank": write(f"{s}-blank", blanked(tables[s], blank_row))}
            if s in plan["heldout"]:
                nets[s]["shuffle"] = write(f"{s}-shuffle", shuffled(tables[s], cards[s]))
        write_json(done, {s: {k: str(v) for k, v in d.items()} for s, d in nets.items()})
        return nets

    def match(m: dict, nets: dict, tag: str, pairs: int) -> dict:
        which = plan["pods"][m["pod"]]["set"]

        def side(who: str) -> str:
            if who in old:
                return f"mlp:{runs / old[who]['path']}"
            arm, _, kind = who.partition(":")
            if arm == ARM:
                return f"mlp:{nets[which][kind or 'feat']}"
            return who
        name = f"{tag}-{m['pod']}-{m['a']}-vs-{m['b']}-s{m['seed']}".replace(":", "_")
        report = out / "evals" / f"{name}.json"
        if not report.exists():
            print(json.dumps({"state": "match", "tag": tag, **m, "pairs": pairs}), flush=True)
            subprocess.run([str(actor), "eval", "--pack", str(packs[which]), "--decks", str(pods[m["pod"]]),
                            "--a", side(m["a"]), "--b", side(m["b"]), "--knowledge", "format-pool-v1",
                            "--workers", str(args.workers), "--pairs", str(pairs), "--limit", str(pairs),
                            "--seed", str(m["seed"]), "--out", str(report.with_suffix(""))], check=True,
                           stdout=subprocess.DEVNULL, timeout=2 * pairs + 600)
        r = json.loads(report.read_text())
        t = r["totals"]
        if r["pairs"] != pairs or t.get("games") != 2 * pairs or any(t.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise SystemExit(f"Invalid report {report}")
        return {**m, "pairs": pairs, "score": r["score"], "paired_se": r["paired_se"], "capped": t.get("capped", 0)}

    def save() -> None:
        write_json(summary_path, summary)
        write_result(out, plan, summary)

    nets: dict = {}
    for mark in range(1, marks + 1):
        iters, key = mark * mark_updates, str(mark)
        print(json.dumps({"state": "training", "mark": mark}), flush=True)
        rows = train(iters)
        why = stop_reason(rows, iters, mark_updates)
        if why:
            summary["failed"] = {"mark": mark, "updates": len(rows), "why": why}
            save()
            raise SystemExit(f"training stopped at mark {mark}: {why}")
        nets = build_nets(mark, iters)
        row = summary["marks"].setdefault(key, {})
        row.update(mark_stats(rows, iters, mark_updates))
        for m in track_matches(plan):
            got = match(m, nets, f"k{mark:02d}", track_pairs)
            row[f"{m['pod']}_vs_{m['b']}"] = {"score": got["score"], "se": got["paired_se"]}
        save()
    for m in verdict_matches(plan):
        try:
            got = match(m, nets, "verdict", 4 if args.smoke else m["pairs"])
        except subprocess.TimeoutExpired:
            if rule_needs(plan, m):
                raise
            # A description match is not worth the run: E44 lost its last matches to one TLA game that stalled
            # inside the engine's mana planner (Great Divide Guide). Record it and go on.
            print(json.dumps({"state": "timed out", **m}), flush=True)
            summary.setdefault("timed_out", []).append(m)
            save()
            continue
        summary["reports"][f"{m['pod']}:{m['a']}:{m['b']}"] = got
        summary["rule"] = rule(plan, summary["reports"])
        save()
    print(json.dumps({"state": "done", "call": summary.get("rule", {}).get("call")}), flush=True)
    return 0


def write_result(out: Path, plan: dict, summary: dict) -> None:
    held = ", ".join(plan["heldout"])
    tracked = [f"{m['pod']}_vs_{m['b']}" for m in track_matches(plan)]
    lines = [f"# {plan['name']}: one net on six sets, {held} held out ({plan['engine']}, {plan['deep']}, "
             f"features {plan.get('features', 'v1')})", "",
             f"`six` continues MagicLP-7 with a feature-only card embedding (train_multi.py) on {', '.join(plan['train'])}, "
             f"human trophy decks for every set. {held} is never trained on. Nets at each mark are the SWA of the last "
             "four snapshots, folded for each set; blank has the mean trained card row for every card, shuffle has the "
             "held-out set's rows permuted.", "",
             "## Tracking (seed {:,})".format(plan["track"][0]), "",
             "| mark | decisions | s/update | " + " | ".join(t.replace("_vs_", " vs ").replace(f"{ARM}:", "") for t in tracked)
             + " | alarms | updates with an invalid action | self-play calls killed as hung |",
             "|---|---|---|" + "---|" * len(tracked) + "---|---|---|"]
    for mark, x in sorted(summary["marks"].items(), key=lambda kv: int(kv[0])):
        cells = [f"{x[k]['score']:.3f} ± {x[k]['se']:.3f}" if k in x else "" for k in tracked]
        lines.append(f"| {mark} | {x['decisions']:,} | {x['update_s']:.1f} | " + " | ".join(cells)
                     + f" | {', '.join(x['alarms'])} | {x['invalid_updates']} | {x['hung_calls']} |")
    if "failed" in summary:
        lines += ["", f"Training stopped: {summary['failed']}"]
    lines += ["", "## Verdict matches (fresh seeds {:,} held-out sets, {:,} trained sets)".format(*plan["fresh"]), "",
              "| pod | a | b | pairs | score of a | capped |", "|---|---|---|---|---|---|"]
    for r in summary["reports"].values():
        lines.append(f"| {r['pod']} | {r['a']} | {r['b']} | {r['pairs']} | {r['score']:.3f} ± {r['paired_se']:.3f} | {r['capped']} |")
    for r in summary.get("timed_out", []):
        lines.append(f"| {r['pod']} | {r['a']} | {r['b']} | {r['pairs']} | timed out, not scored | |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    rr = summary.get("rule", {})
    for pod, v in rr.get("value", {}).items():
        x = rr["ratio"].get(pod)
        lines.append(f"- {pod}: card value {v:+.3f}" + (f"; r = {x['ratio']:.2f} ± {x['se']:.2f}" if x else "")
                     + (f"; beats its shuffle {x['beats_shuffle']}" if x and "beats_shuffle" in x else "") + ".")
    for pod, x in rr.get("vs_compare", {}).items():
        lines.append(f"- {pod}: against {plan['compare']} {x['score']:.3f} ± {x['se']:.3f}; beats it {x['beats']}.")
    if "trained_mean" in rr:
        lines.append(f"- Mean card value over the six trained sets: {rr['trained_mean']:+.3f}.")
    if "call" in rr:
        lines += ["", f"**Call: {rr['call']}.**"]
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
