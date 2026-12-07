"""E37 driver: does MagicLP-6 play sets it never saw if its card rows come from card features?

transfer.py writes three nets per pack from one trained net (feat, blank, shuffle). This driver builds them
for FRA (the training set) and three unseen sets, plays the matches below with mirrored deals and
format-pool-v1 knowledge, and applies the rule fixed in plans/e37.json. Rerun to resume: finished reports
are reused.

    python transfer_eval.py --kit KIT --decklogic CHECKOUT --runs RUNS --out OUT [--workers 16]

KIT is the kit.py folder for the plan's simulator; CHECKOUT is cargo's checkout of the same DeckLogic commit
(it has every set's pack and the target decks); RUNS holds e11/decks/heldout-64.json and the incumbent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

PLAN = HERE / "plans" / "e37.json"
ACTOR = "target/release/examples/mlp_actor.exe"
TARGET_DECKS = {
    "TRK": "bots/research/bot192/decks/trk-recipe-pod-v431.json",
    "HOB": "docs/research/bot94-hob-official-population-2026-09-06/population/hob-heldout-v1.decks.json",
    "FDN": "src-tauri/sim/cards/FDN/trophy.json",
}
NET_PAIRS, DEEP_PAIRS = 2000, 1000


def matches(plan: dict) -> list[dict]:
    """Net-against-net first (cheap and decisive), then the Deep description."""
    deep, seeds = plan["deep"], dict(zip(["FRA", *TARGET_DECKS], plan["fresh"]))
    rows = [{"set": "FRA", "a": "ident", "b": "blank", "pairs": NET_PAIRS},
            {"set": "FRA", "a": "ident", "b": "feat", "pairs": NET_PAIRS},
            {"set": "FRA", "a": "feat", "b": "shuffle", "pairs": NET_PAIRS}]
    for s in TARGET_DECKS:
        rows += [{"set": s, "a": "feat", "b": "blank", "pairs": NET_PAIRS},
                 {"set": s, "a": "feat", "b": "shuffle", "pairs": NET_PAIRS}]
    rows += [{"set": "FRA", "a": "ident", "b": deep, "pairs": DEEP_PAIRS},
             {"set": "FRA", "a": "blank", "b": deep, "pairs": DEEP_PAIRS}]
    for s in TARGET_DECKS:
        rows += [{"set": s, "a": "feat", "b": deep, "pairs": DEEP_PAIRS},
                 {"set": s, "a": "blank", "b": deep, "pairs": DEEP_PAIRS}]
    for row in rows:
        row["seed"] = seeds[row["set"]]
    return rows


def name(m: dict) -> str:
    return f"{m['set']}-{m['a']}-vs-{m['b']}-p{m['pairs']}-s{m['seed']}"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verdict(rep: dict) -> dict:
    """The plan's rule. r_T is the share of FRA's card-knowledge value (ident vs blank) that feat recovers
    over blank on set T; its standard error is by the delta method."""
    def get(s, a, b):
        return rep.get(f"{s}:{a}:{b}")
    v = get("FRA", "ident", "blank")
    out: dict = {"value_fra": v, "sets": {}}
    if v is None:
        return out
    value, value_se = v["score"] - 0.5, v["paired_se"]
    out["value_significant"] = value > 2 * value_se
    for s in TARGET_DECKS:
        fb, fs = get(s, "feat", "blank"), get(s, "feat", "shuffle")
        if fb is None or fs is None:
            continue
        gain = fb["score"] - 0.5
        r = gain / value if value > 0 else float("nan")
        r_se = math.sqrt(fb["paired_se"] ** 2 + (r * value_se) ** 2) / value if value > 0 else float("nan")
        beats_blank = gain > 2 * fb["paired_se"]
        beats_shuffle = fs["score"] - 0.5 > 2 * fs["paired_se"]
        holds = r >= 0.5 and beats_blank and beats_shuffle
        collapses = r < 0.2 or not beats_blank
        out["sets"][s] = {"ratio": r, "ratio_se": r_se, "beats_blank": beats_blank, "beats_shuffle": beats_shuffle,
                          "holds": holds, "collapses": collapses}
    if len(out["sets"]) == len(TARGET_DECKS) and out["value_significant"]:
        held = sum(x["holds"] for x in out["sets"].values())
        gone = sum(x["collapses"] for x in out["sets"].values())
        out["call"] = "holds" if held >= 2 else "collapses" if gone >= 2 else "partial"
    elif len(out["sets"]) == len(TARGET_DECKS):
        out["call"] = "uninformative (card knowledge is worth too little on FRA itself)"
    return out


def write_result(out: Path, plan: dict, summary: dict) -> None:
    rep, deep = summary["reports"], plan["deep"]
    lines = [f"# E37: card features across sets ({plan['engine']}, {deep})", "",
             "MagicLP-6's trunk and heads, unchanged; only the card embedding table differs. ident is MagicLP-6 itself "
             "(FRA only); feat rebuilds every row as W . card features (W fitted on FRA, deltas dropped); blank sets "
             "every card row to FRA's mean card row; shuffle permutes feat's rows among the set's cards. Mirrored "
             "deals, format-pool-v1 knowledge, one seed per set from the ledger.", "",
             "## Fit on FRA", ""]
    fra = summary["transfer"].get("FRA", {})
    if fra:
        lines += [f"- Embedding from features: in-sample R^2 {fra['r2_in_sample']:.3f}, 10-fold held-out {fra['r2_held_out']:.3f}.", ""]
    lines += ["| set | decks | cards | rows with unmapped ops | feature columns unseen on FRA |", "|---|---|---|---|---|"]
    for s, t in summary["transfer"].items():
        lines.append(f"| {s} | {summary['decks'].get(s, '')} | {t['target_cards']} | {t['target_rows_with_other']} of {t['target_rows']} | "
                     f"{len(t['target_columns_unseen_in_source'])} |")
    lines += ["", "## Matches", "", "| set | a | b | pairs | score of a |", "|---|---|---|---|---|"]
    for m in matches(plan):
        r = rep.get(f"{m['set']}:{m['a']}:{m['b']}")
        cell = f"{r['score']:.3f} ± {r['paired_se']:.3f}" if r else "pending"
        lines.append(f"| {m['set']} | {m['a']} | {m['b']} | {r['pairs'] if r else m['pairs']} | {cell} |")
    v = verdict(rep)
    lines += ["", "## Rule", ""]
    for note in plan["notes"]:
        if note.startswith("Rule"):
            lines += [note, ""]
    if v.get("value_fra"):
        lines.append(f"- Value of card knowledge on FRA (ident vs blank − 0.5): {v['value_fra']['score'] - 0.5:+.3f} ± {v['value_fra']['paired_se']:.3f}.")
    for s, x in v["sets"].items():
        lines.append(f"- {s}: r = {x['ratio']:.2f} ± {x['ratio_se']:.2f}; beats blank {x['beats_blank']}, beats shuffle "
                     f"{x['beats_shuffle']}; holds {x['holds']}, collapses {x['collapses']}.")
    if "call" in v:
        lines += ["", f"**Call: {v['call']}.**"]
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True)
    parser.add_argument("--decklogic", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--only", default="", help="comma-separated sets, for a smoke run")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply pair counts, for a smoke run")
    args = parser.parse_args()
    kit, dl, runs, out = (Path(p).resolve() for p in (args.kit, args.decklogic, args.runs, args.out))
    plan = json.loads(PLAN.read_text())
    net = runs / plan["incumbent"]["path"]
    if digest(net) != plan["incumbent"]["sha256"]:
        raise SystemExit(f"{net} is not the plan's incumbent")
    actor = kit / ACTOR
    packs = {s: dl / f"etl/sim/sim_{s}.json.gz" for s in ["FRA", *TARGET_DECKS]}
    decks = {"FRA": runs / "e11/decks/heldout-64.json", **{s: dl / p for s, p in TARGET_DECKS.items()}}
    only = set(args.only.split(",")) if args.only else None
    out.mkdir(parents=True, exist_ok=True)
    (out / "evals").mkdir(exist_ok=True)

    frozen = {"plan": json.loads(PLAN.read_text()), "kit": json.loads((kit / "manifest.json").read_text()),
              "scale": args.scale, "only": sorted(only) if only else None,
              "input_sha256": {s: {"pack": digest(packs[s]), "decks": digest(decks[s])} for s in packs},
              "source_sha256": {p.name: digest(p) for p in [Path(__file__).resolve(), HERE.parent / "transfer.py",
                                                            HERE.parent / "card_features.py"]}}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Frozen configuration, inputs or source changed; use a new --out")
    manifest.write_text(json.dumps(frozen, indent=2) + "\n")

    summary: dict = {"transfer": {}, "decks": {}, "reports": {}}
    nets: dict[str, dict[str, str]] = {}
    for s in packs:
        if only and s not in only and s != "FRA":
            continue
        folder = out / "nets" / s
        if not (folder / "report.json").exists():
            subprocess.run([sys.executable, str(HERE.parent / "transfer.py"), "--net", str(net), "--source", str(packs["FRA"]),
                            "--target", str(packs[s]), "--out", str(folder)], check=True, stdout=subprocess.DEVNULL)
        report = json.loads((folder / "report.json").read_text())
        summary["transfer"][s] = {k: v for k, v in report.items() if k != "nets"}
        body = json.loads(decks[s].read_text())
        summary["decks"][s] = len(body["decks"] if isinstance(body, dict) else body)
        nets[s] = {arm: str(folder / f"{arm}.bin") for arm in ("feat", "blank", "shuffle")}
        nets[s]["ident"] = str(net)

    for m in matches(plan):
        if only and m["set"] not in only:
            continue
        pairs = max(1, int(m["pairs"] * args.scale))
        side = {who: f"mlp:{nets[m['set']][who]}" if who in nets[m["set"]] else who for who in (m["a"], m["b"])}
        report_path = out / "evals" / f"{name(m)}.json"
        if not report_path.exists():
            print(json.dumps({"state": "match", **m, "pairs": pairs}), flush=True)
            subprocess.run([str(actor), "eval", "--pack", str(packs[m["set"]]), "--decks", str(decks[m["set"]]),
                            "--a", side[m["a"]], "--b", side[m["b"]], "--knowledge", "format-pool-v1",
                            "--workers", str(args.workers), "--pairs", str(pairs), "--limit", str(pairs),
                            "--seed", str(m["seed"]), "--out", str(report_path.with_suffix(""))], check=True,
                           stdout=subprocess.DEVNULL)
        r = json.loads(report_path.read_text())
        t = r["totals"]
        if r["pairs"] != pairs or t.get("games") != 2 * pairs or any(t.get(x, 0) for x in ("invalid", "errors", "internal")):
            raise SystemExit(f"Invalid report {report_path}")
        summary["reports"][f"{m['set']}:{m['a']}:{m['b']}"] = {**m, "pairs": pairs, "score": r["score"],
                                                               "paired_se": r["paired_se"], "capped": t.get("capped", 0)}
        summary["verdict"] = verdict(summary["reports"])
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        write_result(out, plan, summary)
    print(json.dumps({"state": "done", "call": summary.get("verdict", {}).get("call")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
