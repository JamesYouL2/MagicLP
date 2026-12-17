"""E47 driver: can a new set be trained for 1,000 updates instead of 1,500? Matches between E45's saved nets.

docs/GENERALIZATION-PLAN.md, section 1. E45 trained two starts on TRK and compared them at equal budgets. This plays
its nets at unequal budgets, with no new training:

    six-k04, m7-k04   1,000 updates from E44's six-set net, or from MagicLP-7
    m7-k06            1,500 updates from MagicLP-7: the full recipe

Every deck pair of the pod is played the same number of times (--pairs deals each, no --limit). The actor deals pair t
with seed + t, so a match uses seeds up to seed + 2,016 x deals and stays inside its block of the ledger (seeds.py).

    python budget.py --kit KIT --runs RUNS --decklogic CHECKOUT --out OUT [--workers 16] [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PLAN = HERE / "plans" / "e47.json"
ACTOR = "target/release/examples/mlp_actor.exe"
KNOWLEDGE = "format-pool-v1"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def deck_pairs(plan: dict) -> int:
    n = plan["eval_decks"]["decks"]
    return n * (n - 1) // 2


def matches(plan: dict) -> list[dict]:
    seed, full = plan["fresh"][0], plan["full"]
    six, m7 = plan["candidates"]["six"], plan["candidates"]["m7"]
    rows = [{"a": six, "b": full}, {"a": m7, "b": full}, {"a": six, "b": m7}]
    rows = [{**r, "seed": seed, "deals": plan["h2h_deals"]} for r in rows]
    return rows + [{"a": n, "b": plan["deep"], "seed": seed, "deals": plan["deep_deals"]} for n in (six, m7, full)]


def qualifies(plan: dict, r: dict | None) -> bool | None:
    return None if r is None else r["score"] - 2 * r["paired_se"] > plan["margin"]


def rule(plan: dict, reports: dict) -> dict:
    six, m7, full = plan["candidates"]["six"], plan["candidates"]["m7"], plan["full"]
    direct = reports.get(f"{six}:{m7}")
    out = {"six": qualifies(plan, reports.get(f"{six}:{full}")), "m7": qualifies(plan, reports.get(f"{m7}:{full}")),
           "six_beats_m7": None if direct is None else direct["score"] - 0.5 > 2 * direct["paired_se"]}
    if None in out.values():
        return out
    if out["six"] and out["m7"]:
        out["confirm"] = six if out["six_beats_m7"] else m7
    else:
        out["confirm"] = six if out["six"] else m7 if out["m7"] else None
    return out


def change_vs_deep(plan: dict, scores: dict[str, list[float]]) -> dict:
    """Each candidate's score against Deep minus the full recipe's, paired by deal."""
    full, out = scores.get(plan["full"]), {}
    for name in plan["candidates"].values():
        if full and scores.get(name):
            if len(full) != len(scores[name]):
                raise SystemExit("Deep matches have different deals")
            d = [x - y for x, y in zip(scores[name], full)]
            mean = sum(d) / len(d)
            var = sum((x - mean) ** 2 for x in d) / (len(d) - 1)
            out[name] = {"change": mean, "paired_se": (var / len(d)) ** 0.5}
    return out


def write_result(out: Path, plan: dict, summary: dict) -> None:
    lines = [f"# E47: 1,000 updates against 1,500 on {plan['set']} ({plan['engine']})", "",
             f"E45's saved nets on trk-heldout-64, no new training. `{plan['full']}` is the full recipe (1,500 updates "
             "from MagicLP-7). The candidates had 1,000 updates, from E44's six-set net (`six`) or MagicLP-7 (`m7`).", "",
             f"## Matches (fresh seed {plan['fresh'][0]:,})", "", "| a | b | pairs | score of a | capped games |",
             "|---|---|---|---|---|"]
    for r in summary["reports"].values():
        lines.append(f"| {r['a']} | {r['b']} | {r['pairs']:,} | {r['score']:.4f} ± {r['paired_se']:.4f} | {r['capped']} |")
    lines += ["", "## Rule", ""] + [n for n in plan["notes"] if n.startswith("Rule")] + [""]
    rr = summary.get("rule", {})
    for key, label in (("six", f"{plan['candidates']['six']} qualifies"), ("m7", f"{plan['candidates']['m7']} qualifies"),
                       ("six_beats_m7", "The six-set start beats the MagicLP-7 start at 1,000 updates")):
        if rr.get(key) is not None:
            lines.append(f"- {label}: **{rr[key]}**.")
    if "confirm" in rr:
        lines.append(f"- Candidate to confirm: **{rr['confirm'] or 'none; keep 1,500 updates'}**.")
    for name, x in summary.get("change_vs_deep", {}).items():
        lines.append(f"- Description: {name} against {plan['deep']}, minus {plan['full']} on the same deals: "
                     f"{x['change']:+.4f} ± {x['paired_se']:.4f}.")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--kit", "--decklogic", "--runs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="8-pair matches")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = json.loads(PLAN.read_text())
    actor, pack = kit / ACTOR, dl / f"etl/sim/sim_{plan['set']}.json.gz"
    pod = runs / plan["eval_decks"]["path"]
    nets = {name: runs / x["path"] for name, x in plan["nets"].items()}
    for path, want in [(pod, plan["eval_decks"]["sha256"]), *((nets[n], x["sha256"]) for n, x in plan["nets"].items())]:
        if digest(path) != want:
            raise SystemExit(f"{path} is not the plan's file")
    (out / "evals").mkdir(parents=True, exist_ok=True)
    frozen = {"plan": plan, "smoke": args.smoke, "kit": json.loads((kit / "manifest.json").read_text()),
              "input_sha256": {p.name: digest(p) for p in [pack, pod, *nets.values()]},
              "source_sha256": {Path(__file__).name: digest(Path(__file__))}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    write_json(manifest, frozen)
    summary: dict = {"reports": {}}
    deep_scores: dict[str, list[float]] = {}
    for m in matches(plan):
        rep = out / "evals" / f"{m['a']}-vs-{m['b']}-s{m['seed']}.json"
        want = 8 if args.smoke else deck_pairs(plan) * m["deals"]
        if not rep.exists():
            print(json.dumps({"state": "match", **m, "pairs": want}), flush=True)
            side = [f"mlp:{nets[x]}" if x in nets else x for x in (m["a"], m["b"])]
            subprocess.run([str(actor), "eval", "--pack", str(pack), "--decks", str(pod), "--a", side[0], "--b", side[1],
                            "--knowledge", KNOWLEDGE, "--workers", str(args.workers), "--pairs", str(m["deals"]),
                            "--limit", str(want), "--seed", str(m["seed"]), "--out", str(rep.with_suffix(""))],
                           check=True, stdout=subprocess.DEVNULL)
        r = json.loads(rep.read_text())
        t = r["totals"]
        if (r.get("engine"), r.get("deep")) != (plan["engine"], plan["shipped_deep"]):
            raise SystemExit(f"{rep}: {r.get('engine')} / {r.get('deep')} is not the plan's engine")
        if r["pairs"] != want or t.get("games") != 2 * want or any(t.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise SystemExit(f"Invalid report {rep}")
        summary["reports"][f"{m['a']}:{m['b']}"] = {**m, "pairs": want, "score": r["score"], "paired_se": r["paired_se"],
                                                    "capped": t.get("capped", 0)}
        if m["b"] == plan["deep"]:
            deep_scores[m["a"]] = r["pair_scores"]
        summary["rule"] = rule(plan, summary["reports"])
        summary["change_vs_deep"] = change_vs_deep(plan, deep_scores)
        write_json(out / "summary.json", summary)
        write_result(out, plan, summary)
    print(json.dumps({"state": "done", "rule": summary["rule"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
