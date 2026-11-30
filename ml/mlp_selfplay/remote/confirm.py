"""A confirmation match: nets from finished plans against each other on fresh seeds, no training.

    python3 confirm.py --plan plans/e28.json --kit KIT --runs RUNS --root OUT [--workers 14]

The plan names the nets (`incumbent`, `nets`, or `deep` for the plan's Deep), the fresh seeds, the deals
per seed (`pairs`), the `verdict` pairs judged by E13's rule (above 0.5 by more than two pooled standard
errors and above 0.5 on every seed) and the `describe` pairs reported only. Every net's sha256 is checked
before a game is played. Writes evals/, summary.json and RESULT.md under OUT; a rerun reuses finished evals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

DRIVER = "confirm"
ACTOR = "target/release/examples/mlp_actor.exe"
PACK = "etl/sim/sim_FRA.json.gz"
KNOWLEDGE = "format-pool-v1"
HELDOUT = "e11/decks/heldout-64.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pooled(rows: list[dict]) -> dict:
    """Equal-deal seeds: the mean score and the pooled standard error."""
    score = sum(r["score"] for r in rows) / len(rows)
    se = math.sqrt(sum(r["paired_se"] ** 2 for r in rows)) / len(rows)
    return {"score": score, "se": se}


def passes(rows: list[dict]) -> bool:
    p = pooled(rows)
    return p["score"] - 0.5 > 2 * p["se"] and all(r["score"] > 0.5 for r in rows)


def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text())
    if plan.get("driver") != DRIVER:
        raise ValueError(f"{path} is not a {DRIVER} plan")
    for key in ("name", "deep", "kit", "incumbent", "nets", "fresh", "pairs", "verdict"):
        if key not in plan:
            raise ValueError(f"{path} lacks {key}")
    names = {"incumbent", "deep", *plan["nets"]}
    for a, b in plan["verdict"] + plan.get("describe", []):
        if a not in names or b not in names:
            raise ValueError(f"{path}: unknown side in {a} vs {b}")
    return plan


def label(plan: dict, who: str) -> str:
    if who == "deep":
        return plan["deep"]
    return plan["incumbent"]["name"] if who == "incumbent" else plan["nets"][who]["name"]


def write_result(plan: dict, root: Path, summary: dict) -> None:
    seeds = " / ".join(f"{s:,}" for s in plan["fresh"])
    lines = [f"# {plan['name']}: {plan['title']}", "",
             f"Simulator {plan['simulator'][:9]} ({plan['engine']}), kit {plan['kit']}. "
             f"Seeds {seeds}, {plan['pairs']:,} mirrored deals each, on heldout-64.", ""]
    lines += [f"- {n}" for n in plan.get("notes", [])] + [""]
    lines += ["| match | " + " | ".join(f"seed {s:,}" for s in plan["fresh"]) + " | pooled | rule |",
              "|---|" + "---|" * (len(plan["fresh"]) + 2)]
    for kind in ("verdict", "describe"):
        for a, b in plan.get(kind, []):
            key = f"{a}-vs-{b}"
            rows = [summary["reports"].get(f"{s}-{key}") for s in plan["fresh"]]
            if not all(rows):
                continue
            p = pooled(rows)
            rule = ("**passes**" if passes(rows) else "fails") if kind == "verdict" else ""
            cells = " | ".join(f"{r['score']:.4f} ± {r['paired_se']:.4f}" for r in rows)
            lines.append(f"| {label(plan, a)} vs {label(plan, b)} | {cells} | {p['score']:.4f} ± {p['se']:.4f} | {rule} |")
    lines += ["", "The rule: above 0.5 by more than 2 pooled standard errors and above 0.5 on every seed.", ""]
    if "verdict" in summary:
        lines += [f"Verdict: {summary['verdict']}", ""]
    (root / "RESULT.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    plan = load_plan(args.plan)
    nets = {"incumbent": plan["incumbent"], **plan["nets"]}
    for who, net in nets.items():
        got = digest(args.runs / net["path"])
        if got != net["sha256"]:
            raise RuntimeError(f"{who}: {net['path']} has sha256 {got}, plan says {net['sha256']}")
    actor, pack, heldout = args.kit / ACTOR, args.kit / PACK, args.runs / HELDOUT
    root = args.root
    (root / "evals").mkdir(parents=True, exist_ok=True)
    manifest = {"plan": plan, "plan_sha256": digest(args.plan), "actor_sha256": digest(actor),
                "heldout_sha256": digest(heldout), "workers": args.workers}
    if (root / "manifest.json").exists() and json.loads((root / "manifest.json").read_text()) != manifest:
        raise RuntimeError("plan or inputs changed; use a new root")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))

    def side(who: str) -> str:
        return plan["deep"] if who == "deep" else f"mlp:{args.runs / nets[who]['path']}"

    summary: dict = {"reports": {}}
    for kind in ("verdict", "describe"):
        for a, b in plan.get(kind, []):
            for seed in plan["fresh"]:
                key = f"{seed}-{a}-vs-{b}"
                out = root / "evals" / key
                path = Path(str(out) + ".json")
                if not path.exists():
                    print(json.dumps({"state": "eval", "report": key}), flush=True)
                    subprocess.run([str(actor), "eval", "--pack", str(pack), "--decks", str(heldout),
                                    "--a", side(a), "--b", side(b), "--knowledge", KNOWLEDGE,
                                    "--workers", str(args.workers), "--pairs", str(plan["pairs"]),
                                    "--limit", str(plan["pairs"]), "--seed", str(seed), "--out", str(out)],
                                   check=True)
                got = json.loads(path.read_text())
                totals = got["totals"]
                if got["pairs"] != plan["pairs"] or totals.get("games") != 2 * plan["pairs"] or any(
                        totals.get(x, 0) for x in ("invalid", "errors", "internal")):
                    raise RuntimeError(f"invalid report {path}")
                summary["reports"][key] = {"a": a, "b": b, "seed": seed, "score": got["score"],
                                           "paired_se": got["paired_se"], "wall_s": got.get("wall_s")}
                (root / "summary.json").write_text(json.dumps(summary, indent=1))
                write_result(plan, root, summary)
    verdicts = []
    for a, b in plan["verdict"]:
        rows = [summary["reports"][f"{s}-{a}-vs-{b}"] for s in plan["fresh"]]
        verdicts.append(f"{label(plan, a)} {'beats' if passes(rows) else 'does not beat'} {label(plan, b)}")
    summary["verdict"] = "; ".join(verdicts)
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    write_result(plan, root, summary)
    print(json.dumps({"state": "done", "verdict": summary["verdict"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
