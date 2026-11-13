"""E15: MagicLP and E14's soups on a newer simulator pin, evaluation only.

DeckLogic 270627f1e adds deep-format-v21 (Deep chooses its land drop) and has bots decide
on a masked SeatGame. Before the pin moves on main, three questions, in order:

A. How far has the engine moved the baseline? E11-E14 ran on sim-engine-v211 with mlp-enc-v2;
   this pin is sim-engine-v213 with mlp-enc-v3, so every net here is the old one widened by
   `widen.py` (same weights, the four new object columns ignored). MagicLP against
   deep-format-v20 is replayed on E12's fresh seeds and compared deal for deal with E12's
   reports. The engine changed, so the scores need not be identical; "unchanged" means the
   mean paired difference is within two of its standard errors. B and C run either way:
   they compare nets with each other on one engine.
B. How do the nets stand against deep-format-v21? MagicLP and E14's three mark-10 soups
   against v20 and v21 on unused seeds, and v21 against v20 for scale.
C. Does E14's lrdown2 soup replace MagicLP? lrdown2 against MagicLP on the same unused
   seeds, by E13's rule: above 0.5 by more than two pooled standard errors and above 0.5
   on both seeds. control and both are reported the same way, as description.

    python new_engine.py --kit KIT --runs RUNS --root OUT [--workers 12]

KIT is a kit.py folder built from this commit; RUNS holds the e11, e12 and e14 folders of the
earlier experiments; OUT/nets holds the widened best.bin and {lrdown2,control,both}-k10.bin. Finished reports are reused, so rerunning the command resumes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

V20, V21 = "deep-format-v20", "deep-format-v21"
REPLAY = (790_000_000, 800_000_000)  # E12's fresh seeds for MagicLP against v20
UNUSED = (850_000_000, 860_000_000)  # after E14's 830M/840M
PAIRS = 1000
WIN_SE = 2.0
SOUPS = ("lrdown2", "control", "both")  # E14, mark 10
CANDIDATE = "lrdown2"


def plan() -> list[dict]:
    """Every report after the replay, as {a, b, seed}; nets by name, bots by label."""
    out = []
    for seed in UNUSED:
        for net in ("magiclp", *SOUPS):
            out += [{"a": net, "b": V20, "seed": seed}, {"a": net, "b": V21, "seed": seed}]
        out += [{"a": soup, "b": "magiclp", "seed": seed} for soup in SOUPS]
        out.append({"a": V21, "b": V20, "seed": seed})
    return out


def name(task: dict) -> str:
    return f"{task['seed']}-{task['a']}-vs-{task['b']}"


def pooled(rows: list[dict]) -> dict:
    """Mean and standard error of independent reports, and E13's win rule."""
    score = sum(r["score"] for r in rows) / len(rows)
    se = math.sqrt(sum(r["paired_se"] ** 2 for r in rows)) / len(rows)
    return {"score": score, "se": se, "seeds": [r["score"] for r in rows],
            "wins": score - WIN_SE * se > 0.5 and all(r["score"] > 0.5 for r in rows)}


def paired(old: list[float], new: list[float]) -> dict:
    """Mean and standard error of new - old over the same deals, and how many deals agree."""
    diffs = [b - a for a, b in zip(old, new, strict=True)]
    mean = sum(diffs) / len(diffs)
    var = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)
    return {"diff": mean, "se": math.sqrt(var / len(diffs)), "same_deals": sum(d == 0 for d in diffs), "deals": len(diffs)}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def cell(got: dict) -> str:
    return f"{got['score']:.3f} ± {got['se']:.3f}"


def write_result(root: Path, summary: dict) -> None:
    lines = ["# E15: MagicLP and E14's soups on the simulator at DeckLogic 270627f1e", ""]
    replay = summary.get("replay")
    if replay:
        lines += ["## A. Replay of E12's MagicLP against deep-format-v20", "",
                  "| seed | E12 (v211, enc v2) | here (v213, widened) | paired difference | deals with the same result |",
                  "|---|---|---|---|---|"]
        lines += [f"| {r['seed']} | {r['old']:.4f} | {r['new']:.4f} | {r['diff']:+.4f} ± {r['se']:.4f} | "
                  f"{r['same_deals']} of {r['deals']} |" for r in replay]
        both = summary.get("replay_pooled")
        if both:
            lines += ["", f"Both seeds: {both['diff']:+.4f} ± {both['se']:.4f}: "
                      + ("unchanged within two standard errors." if both["unchanged"] else "the baseline moved."), ""]
    table = summary.get("against")
    if table:
        lines += [f"## B. Against Deep, unused seeds {UNUSED[0]:,} / {UNUSED[1]:,}", "",
                  f"| net | vs {V20} | vs {V21} | change |", "|---|---|---|---|"]
        for net, row in table.items():
            lines.append(f"| {net} | {cell(row[V20])} | {cell(row[V21])} | {row[V21]['score'] - row[V20]['score']:+.3f} |")
        lines += ["", f"{V21} against {V20}: {cell(summary['v21_vs_v20'])}.", ""]
    promotion = summary.get("promotion")
    if promotion:
        lines += ["## C. E14 mark-10 soups against MagicLP, same seeds", "",
                  "| soup | vs MagicLP | seeds | wins |", "|---|---|---|---|"]
        for soup, got in promotion.items():
            lines.append(f"| {soup} | {cell(got)} | {' / '.join(f'{s:.3f}' for s in got['seeds'])} | "
                         f"{'yes' if got['wins'] else 'no'} |")
        lines += ["", f"The preregistered candidate is {CANDIDATE}; the other two are description.", ""]
    lines += [f"Heldout-64, {PAIRS:,} mirrored deals per report. The rule: above 0.5 by more than {WIN_SE:g} pooled "
              "standard errors and above 0.5 on both seeds.", ""]
    (root / "RESULT.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    kit, runs, root = Path(args.kit).resolve(), Path(args.runs).resolve(), Path(args.root).resolve()
    actor = kit / "target/release/examples/mlp_actor.exe"
    pack = kit / "etl/sim/sim_FRA.json.gz"
    heldout = runs / "e11/decks/heldout-64.json"
    nets = {"magiclp": root / "nets/best.bin", **{soup: root / f"nets/{soup}-k10.bin" for soup in SOUPS}}
    sources = {"magiclp": runs / "e11/nets/best.bin", **{soup: runs / f"e14/nets/{soup}-k10.bin" for soup in SOUPS}}
    for who, path in nets.items():  # each widened net must come from the net it is named for
        receipt = json.loads(Path(str(path) + ".json").read_text())
        if receipt["widened_from"]["sha256"] != digest(sources[who]) or receipt["output_sha256"] != digest(path):
            raise RuntimeError(f"{path} is not the widened {sources[who]}")
    old = {seed: runs / f"e12/evals/robust-{V20}-{seed}.json" for seed in REPLAY}
    (root / "evals").mkdir(parents=True, exist_ok=True)

    frozen = {"kit": json.loads((kit / "manifest.json").read_text()), "pairs": PAIRS, "win_se": WIN_SE,
              "replay": list(REPLAY), "unused": list(UNUSED), "candidate": CANDIDATE,
              "input_sha256": {str(p.relative_to(runs)): digest(p) for p in [heldout, *sources.values(), *old.values()]},
              "widened_sha256": {who: digest(path) for who, path in nets.items()}}
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Frozen configuration or inputs changed; use a new root")
    write_json(manifest, frozen)
    if frozen["input_sha256"]["e11/nets/best.bin"] != json.loads((runs / "e11/summary.json").read_text())["picked"]["sha256"]:
        raise RuntimeError("e11/nets/best.bin is not E11's picked soup")

    summary: dict = {"reports": {}}

    def side(who: str) -> str:
        return f"mlp:{nets[who]}" if who in nets else who

    def evaluate(task: dict) -> dict:
        out = root / "evals" / name(task)
        path = Path(str(out) + ".json")
        if not path.exists():
            started = time.time()
            subprocess.run([str(actor), "eval", "--pack", str(pack), "--decks", str(heldout), "--a", side(task["a"]),
                            "--b", side(task["b"]), "--knowledge", "format-pool-v1", "--workers", str(args.workers),
                            "--pairs", str(PAIRS), "--limit", str(PAIRS), "--seed", str(task["seed"]),
                            "--out", str(out)], check=True)
            report = json.loads(path.read_text())
            report["driver_wall_s"] = time.time() - started
            write_json(path, report)
        report = json.loads(path.read_text())
        totals = report["totals"]
        if report["pairs"] != PAIRS or totals.get("games") != 2 * PAIRS or any(
                totals.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise RuntimeError(f"Invalid report {path}")
        row = {**task, "score": report["score"], "paired_se": report["paired_se"],
               "capped": totals.get("capped", 0), "wall_s": report.get("driver_wall_s")}
        summary["reports"][name(task)] = row
        print(json.dumps(row), flush=True)
        return {**row, "pair_scores": report["pair_scores"]}

    def save() -> None:
        write_json(root / "summary.json", summary)
        write_result(root, summary)

    # A. the replay
    summary["replay"] = []
    for seed in REPLAY:
        before = json.loads(old[seed].read_text())
        got = evaluate({"a": "magiclp", "b": V20, "seed": seed})
        summary["replay"].append({"seed": seed, "old": before["score"], "new": got["score"],
                                  **paired(before["pair_scores"], got["pair_scores"])})
        save()
    diff = sum(r["diff"] for r in summary["replay"]) / len(REPLAY)
    se = math.sqrt(sum(r["se"] ** 2 for r in summary["replay"])) / len(REPLAY)
    summary["replay_pooled"] = {"diff": diff, "se": se, "unchanged": abs(diff) <= WIN_SE * se}
    save()

    # B and C
    rows = {name(task): evaluate(task) for task in plan()}

    def both_seeds(a: str, b: str) -> dict:
        return pooled([rows[name({"a": a, "b": b, "seed": seed})] for seed in UNUSED])

    summary["against"] = {net: {deep: both_seeds(net, deep) for deep in (V20, V21)} for net in nets}
    summary["v21_vs_v20"] = both_seeds(V21, V20)
    summary["promotion"] = {soup: both_seeds(soup, "magiclp") for soup in SOUPS}
    save()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
