"""E49 driver: does one six-set net beat Deep v100 on all six sets, with decision-time search (v1) or without (v2)?

E46's net (features v2, mark 8) is folded for each training set on the plan's packs. On each set's held-out pod it
plays the plan's Deep twice on the same fresh deals: with search (`msearch`, the plan's setting) and raw. No training.
Rerun to resume.

    python beat_deep.py --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16] [--smoke]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from confirm_budget import fold  # noqa: E402
from race import ACTOR, KNOWLEDGE, digest, write_json  # noqa: E402

PLAN = HERE / "plans" / "e49.json"
MODES = ("search", "raw")


def wins(r: dict) -> bool:
    return r["score"] - 2 * r["paired_se"] > 0.5


def rule(plan: dict, reports: dict) -> dict:
    """Per mode, the sets won and, once every set has a score, whether the goal is met."""
    out = {}
    for mode in MODES:
        won = {s: wins(reports[f"{s}:{mode}"]) for s in plan["pods"] if f"{s}:{mode}" in reports}
        out[mode] = {"won": won}
        if len(won) == len(plan["pods"]):
            out[mode]["all_sets"] = all(won.values())
    return out


def gain(a: list[float], b: list[float]) -> dict:
    """a minus b, paired by deal."""
    if len(a) != len(b):
        raise SystemExit("the two matches have different deals")
    d = [x - y for x, y in zip(a, b)]
    mean = sum(d) / len(d)
    return {"gain": mean, "paired_se": (sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d)) ** 0.5}


def write_result(out: Path, plan: dict, summary: dict) -> None:
    cell = lambda r: f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else ""  # noqa: E731
    lines = [f"# {plan['name']}: one six-set net against {plan['deep']} on all six sets ({plan['engine']})", "",
             f"E46's net, folded for each set, {plan['pairs']:,} pairs a match on the set's 64 held-out decks, fresh seed "
             f"{plan['fresh'][0]:,}. Search is `{plan['search']}`; raw is the net alone on the same deals.", "",
             "| set | with search | raw | search minus raw | search seconds a game | capped games (search / raw) |",
             "|---|---|---|---|---|---|"]
    for s in plan["pods"]:
        a, b = summary["reports"].get(f"{s}:search"), summary["reports"].get(f"{s}:raw")
        g = summary["gain"].get(s)
        cells = [s, cell(a), cell(b), f"{g['gain']:+.3f} ± {g['paired_se']:.3f}" if g else "",
                 f"{a['search_s']:.1f}" if a else "", f"{a['capped'] if a else ''} / {b['capped'] if b else ''}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    for mode, label in (("search", "v1, with search"), ("raw", "v2, without search")):
        r = summary["rule"].get(mode, {})
        lost = [s for s, ok in r.get("won", {}).items() if not ok]
        if "all_sets" in r:
            lines.append(f"- {label}: beats {plan['deep']} on all six sets **{r['all_sets']}**"
                         + (f" (not on {', '.join(lost)})" if lost else "") + ".")
    if summary["timed_out"]:
        lines.append(f"- Timed out, not scored: {', '.join(summary['timed_out'])}.")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--kit", "--decklogic", "--runs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="4-pair matches")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = json.loads(PLAN.read_text())
    if args.smoke:
        plan = {**plan, "pairs": 4}
    actor = kit / ACTOR
    kit_manifest = json.loads((kit / "manifest.json").read_text())
    if kit_manifest["simulator"] != plan["simulator"]:
        raise SystemExit(f"the kit is for {kit_manifest['simulator'][:9]}, the plan for {plan['simulator'][:9]}")
    pack = {s: dl / f"etl/sim/sim_{s}.json.gz" for s in plan["pods"]}
    pod = {s: runs / plan["decks_dir"] / x["file"] for s, x in plan["pods"].items()}
    for s, x in plan["pods"].items():
        if digest(pod[s]) != x["sha256"]:
            raise SystemExit(f"{pod[s]} is not the plan's file")
    for sub in ("nets", "evals"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    import train_multi  # noqa: E402

    net = plan["net"]
    snaps = [runs / net["pool"] / f"snap-{i:06d}" for i in net["snapshots"]]
    nets = {}
    for s in plan["pods"]:
        with gzip.open(pack[s]) as handle:
            table = train_multi.feature_table(json.load(handle), [], v2=True)
        nets[s] = fold(snaps, table, net["home"], out / "nets" / f"{s}.bin")
        # A set whose pack did not change since E46 must fold to E46's own file.
        if s not in net["changed_packs"] and digest(nets[s]) != digest(runs / net["folded"] / f"{s}-feat.bin"):
            raise SystemExit(f"folding for {s} does not reproduce {net['folded']}/{s}-feat.bin")
    frozen = {"plan": plan, "smoke": args.smoke, "kit": kit_manifest,
              "input_sha256": {**{p.name: digest(p) for p in (*pack.values(), *pod.values())},
                               **{f"nets/{s}.bin": digest(p) for s, p in nets.items()}},
              "source_sha256": {p.name: digest(p) for p in (Path(__file__).resolve(), HERE / "confirm_budget.py",
                                HERE.parent / "train_multi.py", HERE.parent / "card_features.py",
                                HERE.parent / "mechanics.py", HERE.parent / "mechanics.json", HERE.parent / "average.py")}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    summary: dict = {"reports": {}, "gain": {}, "timed_out": [], "rule": {}}
    for mode in MODES:  # the goal's matches first
        for s in plan["pods"]:
            key, report = f"{s}:{mode}", out / "evals" / f"{s}-{mode}.json"
            side = f"{plan['search']}:{nets[s]}" if mode == "search" else f"mlp:{nets[s]}"
            if not report.exists():
                print(json.dumps({"state": "match", "set": s, "mode": mode, "pairs": plan["pairs"]}), flush=True)
                try:
                    subprocess.run([str(actor), "eval", "--pack", str(pack[s]), "--decks", str(pod[s]), "--a", side,
                                    "--b", plan["deep"], "--knowledge", KNOWLEDGE, "--workers", str(args.workers),
                                    "--pairs", str(plan["pairs"]), "--limit", str(plan["pairs"]), "--seed",
                                    str(plan["fresh"][0]), "--out", str(report.with_suffix(""))], check=True,
                                   stdout=subprocess.DEVNULL, timeout=plan["eval_timeout_s"])
                except subprocess.TimeoutExpired:
                    print(json.dumps({"state": "timed out", "set": s, "mode": mode}), flush=True)
                    summary["timed_out"].append(key)
                    continue
            r = json.loads(report.read_text())
            t = r["totals"]
            if (r["engine"] != plan["engine"] or r["pairs"] != plan["pairs"] or t["games"] != 2 * plan["pairs"]
                    or any(t.get(x, 0) for x in ("invalid", "errors", "internal"))):
                raise SystemExit(f"Invalid report {report}")
            summary["reports"][key] = {"score": r["score"], "paired_se": r["paired_se"], "capped": t.get("capped", 0),
                                       "search_s": t["search"]["ns"] / 1e9 / t["games"]}
            if mode == "raw" and f"{s}:search" in summary["reports"]:
                other = json.loads((out / "evals" / f"{s}-search.json").read_text())
                summary["gain"][s] = gain(other["pair_scores"], r["pair_scores"])
            summary["rule"] = rule(plan, summary["reports"])
            write_json(out / "summary.json", summary)
            write_result(out, plan, summary)
    write_json(out / "summary.json", summary)
    write_result(out, plan, summary)
    print(json.dumps({"state": "done", "rule": summary["rule"], "timed_out": summary["timed_out"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
