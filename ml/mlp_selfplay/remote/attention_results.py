"""E6 evaluation plan, report validation and descriptive error comparisons.

Uses mlp_actor's half-draw pair scores, not the bot22 production seating gate.
Training seeds stay separate; the old FRA panels are exploratory.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from ppo_stats import paired

PODS = {"curated10": (10, (730000000, 740000000)),
        "training32": (32, (750000000, 760000000))}
SEEDS = (24, 41)


def model_name(arm, seed):
    return f"{arm}-seed-{seed}"


def tasks():
    """No selection by CE. Direct narrow comparison first, then wide/anchors.

    All policies use the same strided actor schedule within a pod/seed.
    Historical r4 is w4/24; avoid replaying identical comparisons under aliases.
    Self-control repeats are for timing only, and never independent evidence.
    """
    matches = []
    for seed in SEEDS:
        matches += [(model_name("a1", seed), model_name("n64", seed), "strength"),
                    (model_name("a1", seed), model_name("w4", seed), "strength")]
    for seed in SEEDS:
        for arm in ("a1", "n64", "w4"):
            a = model_name(arm, seed)
            for b in ("deep-format-v18", "quick-blind-v10", model_name("w4", 24)):
                if a != b and (a, b, "strength") not in matches:
                    matches.append((a, b, "strength"))
    result = []
    for pod, (_, evaluations) in PODS.items():
        for evaluation in evaluations:
            # Bracket the strength panels with the same plain timing control.
            control = (model_name("w4", 24), model_name("w4", 24))
            for a, b, purpose in [(*control, "timing-before"), *matches, (*control, "timing-after")]:
                name = f"{pod}-{evaluation}-{a}-vs-{b}-{purpose}"
                result.append(dict(name=name, pod=pod, eval_seed=evaluation,
                                   a=a, b=b, purpose=purpose))
    return result


def deals(pod, seed, pairs=1000, limit=1000):
    """Exact main.rs eval task schedule: (deck-pair index, game seed)."""
    n = PODS[pod][0]
    total = n * (n - 1) // 2 * pairs
    return {(t * total // limit // pairs, seed + t * total // limit) for t in range(limit)}


def validate_report(report, expected, pairs=1000):
    for key in ("mode", "a", "b", "pack_checksum", "encoder"):
        if report.get(key) != expected[key]:
            raise ValueError(f"Report {key} disagrees with frozen inputs")
    scores = report["pair_scores"]
    if (report["pairs"] != pairs or len(scores) != pairs
            or any(type(x) not in (int, float) or x not in (0, .25, .5, .75, 1) for x in scores)):
        raise ValueError("Incomplete or invalid paired observations")
    totals = report["totals"]
    if totals["games"] != 2 * pairs or any(totals[k] != 0 for k in ("invalid", "errors", "internal")):
        raise ValueError("Incomplete games or correctness failure")
    if not 0 <= totals["capped"] <= totals["games"]:
        raise ValueError("Invalid capped count")
    stat = paired(scores)
    for key in ("score", "paired_se"):
        if not math.isclose(report[key], stat[key], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Reported {key} disagrees with observations")
    wall = report["wall_s"]
    if not math.isfinite(wall) or wall <= 0:
        raise ValueError("Invalid measured wall time")
    return {**stat, "capped_games": totals["capped"], "wall_s": wall,
            "games_per_second": totals["games"] / wall}


def diagnosis_comparison(candidate, control):
    """Compare the same recorded holdout decisions; no causal attribution."""
    a, b = candidate["holdout"], control["holdout"]
    if a["n"] != b["n"]:
        raise ValueError("Diagnosis holdout counts differ")
    if not all(math.isfinite(r[k]) for r in (a, b) for k in ("ce", "acc")):
        raise ValueError("Non-finite diagnosis metric")
    rows = []
    for field in ("by_kind", "by_nact"):
        left, right = ({r["name"]: r for r in part[field]} for part in (a, b))
        if left.keys() != right.keys():
            raise ValueError("Diagnosis buckets differ")
        for name, x in left.items():
            y = right[name]
            if x["n"] != y["n"] or x["n"] <= 0:
                raise ValueError("Diagnosis bucket counts differ")
            if not all(math.isfinite(r[k]) for r in (x, y) for k in ("ce", "acc")):
                raise ValueError("Non-finite diagnosis metric")
            rows.append(dict(breakdown=field, name=name, n=x["n"],
                             ce_delta=x["ce"] - y["ce"], acc_delta=x["acc"] - y["acc"],
                             candidate_ce=x["ce"], control_ce=y["ce"]))
    return {"n": a["n"], "ce_delta": a["ce"] - b["ce"],
            "acc_delta": a["acc"] - b["acc"], "buckets": rows}


def summarize(root: Path, plan, diagnoses):
    rows, observations, complete = [], {}, True
    for task in plan:
        receipt = root / "reports" / (task["name"] + ".done.json")
        if not receipt.exists():
            complete = False
            continue
        done = json.loads(receipt.read_text())
        rows.append({**task, **done["statistics"]})
        if task["purpose"] == "strength":
            observations[task["pod"], task["eval_seed"], task["a"], task["b"]] = json.loads(
                (root / done["report"]).read_text())["pair_scores"]
    differences = []
    for seed in SEEDS:
        a = model_name("a1", seed)
        for arm in ("n64", "w4"):
            b = model_name(arm, seed)
            differences.append(dict(a=a, b=b, **diagnosis_comparison(diagnoses[a], diagnoses[b])))
    anchor_gains = []
    for (pod, seed, a, opponent), scores in observations.items():
        if not a.startswith("a1-") or opponent not in ("deep-format-v18", "quick-blind-v10"):
            continue
        for arm in ("n64", "w4"):
            control = a.replace("a1-", arm + "-", 1)
            other = observations.get((pod, seed, control, opponent))
            if other is not None:
                anchor_gains.append(dict(pod=pod, eval_seed=seed, a=a, control=control, opponent=opponent,
                    **paired([x - y for x, y in zip(scores, other, strict=True)], null=0)))
    return {"complete": complete, "reports_completed": len(rows), "reports_expected": len(plan),
            "score_definition": "Mean paired half-draw score; draws/caps count half",
            "limitations": ["Exploratory historical FRA panels; confirmation seeds remain unused",
                            "training32 was seen in training; both pods are FRA",
                            "Intervals condition on fixed decks; training seeds are not pooled",
                            "Timing repeats replay deals and are not independent strength evidence",
                            "Chosen-action kinds do not isolate every targeting choice inside Cast",
                            "Frozen Deep v18; no latest-Deep v19 or production promotion claim"],
            "gameplay": rows, "matched_anchor_gains": anchor_gains, "holdout_differences": differences}


def markdown(report):
    lines = ["# E6 attention evaluation", "", f"Completed {report['reports_completed']}/{report['reports_expected']} reports.",
             "", "Scores are paired half-draw scores. Training seeds remain separate.", "",
             "| Pod | Eval seed | A | B | Purpose | Score | Paired 95% CI | Sign p | Games/s | Caps |",
             "|---|---:|---|---|---|---:|---|---:|---:|---:|"]
    for r in report["gameplay"]:
        low, high = r["ci95"]
        lines.append(f"| {r['pod']} | {r['eval_seed']} | {r['a']} | {r['b']} | {r['purpose']} | "
                     f"{r['score']:.4f} | {low:.4f}–{high:.4f} | {r['sign_p_one_sided']:.4g} | "
                     f"{r['games_per_second']:.2f} | {r['capped_games']} |")
    lines += ["", "## Matched-deal score gains against anchors", "",
              "Attention score minus control score on the same deals. Direct head-to-head remains the primary comparison.", "",
              "| Pod | Eval seed | A | Control | Opponent | Gain | Paired 95% CI |",
              "|---|---:|---|---|---|---:|---|"]
    for r in report["matched_anchor_gains"]:
        low, high = r["ci95"]
        lines.append(f"| {r['pod']} | {r['eval_seed']} | {r['a']} | {r['control']} | {r['opponent']} | "
                     f"{r['score']:+.4f} | {low:+.4f}–{high:+.4f} |")
    lines += ["", "## Held-out error changes", "", "Delta is attention minus control; negative CE is better.", "",
              "| A | B | Breakdown | Bucket | Decisions | CE delta | Accuracy delta |", "|---|---|---|---|---:|---:|---:|"]
    for diff in report["holdout_differences"]:
        for r in diff["buckets"]:
            lines.append(f"| {diff['a']} | {diff['b']} | {r['breakdown']} | {r['name']} | {r['n']} | "
                         f"{r['ce_delta']:+.5f} | {r['acc_delta']:+.5f} |")
    lines += ["", *[f"- {note}" for note in report["limitations"]], ""]
    return "\n".join(lines)
