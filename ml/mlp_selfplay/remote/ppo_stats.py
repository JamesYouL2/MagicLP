"""Paired, half-draw-score statistics for mlp_actor (not bot22 seating gates).

Average late snapshots within each deal before estimating block uncertainty.
Training seeds and evaluation seeds remain separate throughout.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import statistics


def paired(scores, null=0.5):
    if len(scores) < 2 or not all(math.isfinite(x) for x in scores):
        raise ValueError("Need at least two finite paired observations")
    mean = statistics.mean(scores)
    se = statistics.stdev(scores) / math.sqrt(len(scores))
    ahead = sum(x > null for x in scores)
    behind = sum(x < null for x in scores)
    n = ahead + behind
    sign_p = sum(math.comb(n, k) for k in range(ahead, n + 1)) / (2 ** n) if n else 1.0
    z = (mean - null) / se if se else None
    return {"score": mean, "paired_se": se, "ci95": [mean - 1.96 * se, mean + 1.96 * se],
            "z": z, "ahead": ahead, "behind": behind, "sign_p_one_sided": sign_p,
            "pairs": len(scores), "clears_descriptive_bar": mean - 1.96 * se > null and sign_p < 0.025}


def block_scores(snapshots):
    if len(snapshots) != 4:
        raise ValueError("Need exactly four late snapshots")
    return [statistics.mean(row) for row in zip(*snapshots, strict=True)]


def analyze(evidence):
    groups, individual = {}, []
    if set(evidence["training_manifests"]) != {"31", "47"}:
        raise ValueError("Need both training manifests")
    actor_hash = next(v for p, v in evidence["manifest"]["inputs"].items() if p.endswith("mlp_actor.exe"))
    for manifest in evidence["training_manifests"].values():
        if next(v for p, v in manifest["input_sha256"].items() if p.endswith("mlp_actor.exe")) != actor_hash:
            raise ValueError("Actor changed between training panel and validation")
        # The old and new panels must use the same frozen pack as well.
        for path, digest in evidence["manifest"]["inputs"].items():
            if path.endswith("sim_FRA.json.gz") and manifest["input_sha256"].get(path) != digest:
                raise ValueError("Pack changed between training panel and validation")
    for run in evidence["runs"]:
        report = run["report"]
        scores = report["pair_scores"]
        if set(scores) - {0, 0.25, 0.5, 0.75, 1}:
            raise ValueError("Invalid half-draw pair score")
        if len(scores) != 1000 or report["pairs"] != 1000 or report["totals"]["games"] != 2000:
            raise ValueError("Incomplete paired run")
        if any(report["totals"].get(k, 0) for k in ("invalid", "errors", "internal")):
            raise ValueError("Correctness failure")
        stat = paired(scores)
        if not math.isclose(stat["score"], report["score"], abs_tol=1e-12):
            raise ValueError("Reported mean disagrees with pair scores")
        if not math.isclose(stat["paired_se"], report["paired_se"], abs_tol=1e-12):
            raise ValueError("Reported standard error disagrees with pair scores")
        key = (run["pod"], run["training_seed"], run["eval_seed"], run["opponent"])
        policies = groups.setdefault(key, {})
        if run["policy"] in policies:
            raise ValueError("Duplicate policy report")
        policies[run["policy"]] = scores
        individual.append({**{k: v for k, v in run.items() if k != "report"}, **stat,
                           "capped_games": report["totals"]["capped"]})
    # Reconstruct the actor's exact limited-run task schedule, not seed adjacency.
    schedule = {}
    for pod, training_seed, eval_seed, opponent in groups:
        decks = {"fra-curated10": 10, "fra-training32": 32}[pod]
        total = decks * (decks - 1) // 2 * 1000
        schedule.setdefault(pod, {})[eval_seed] = {(t * total // 1000 // 1000, eval_seed + t * total // 1000)
                                                  for t in range(1000)}
    for pod, seeds in schedule.items():
        if len(seeds) != 2:
            raise ValueError(f"Need two evaluation seeds for {pod}")
        a, b = seeds.values()
        if a & b:
            raise ValueError(f"Overlapping evaluation deals: {pod}")
    expected = {(pod, training, evaluation, opponent)
                for pod, evals in {"fra-curated10": (730000000, 740000000),
                                   "fra-training32": (750000000, 760000000)}.items()
                for training in (31, 47) for evaluation in evals
                for opponent in ("deep-format-v18", "quick-blind-v10", "control")}
    if set(groups) != expected:
        raise ValueError("Incomplete two-pod/two-training-seed comparison")
    blocks = []
    for key, policies in sorted(groups.items()):
        snapshots = [scores for name, scores in policies.items() if name.startswith("ppo-")]
        if key[-1] != "control" and "control" not in policies:
            raise ValueError("Missing unchanged r4 panel control")
        scores = block_scores(snapshots)
        result = dict(zip(("pod", "training_seed", "eval_seed", "opponent"), key))
        result.update(paired(scores))
        if "control" in policies:
            result["gain_over_r4_panel"] = paired([a - b for a, b in zip(scores, policies["control"], strict=True)], null=0)
        blocks.append(result)
    return {"score_definition": "Half-draw pair score; not decided share or a bot22 promotion gate",
            "limitations": ["FRA only; HOB vocabulary incompatible", "Second pod was seen in training",
                            "Intervals conditional on fixed decks", "Snapshot averaging within deal; no independent-snapshot pooling"],
            "seed_overlap": "none within either pod",
            "all_deep_blocks_clear_descriptive_bar": all(b["clears_descriptive_bar"] for b in blocks if b["opponent"] == "deep-format-v18"),
            "all_r4_blocks_clear_descriptive_bar": all(b["clears_descriptive_bar"] for b in blocks if b["opponent"] == "control"),
            "promotion_gate_evaluated": False, "individual": individual, "blocks": blocks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.evidence, "rt", encoding="utf-8") as handle:
        result = analyze(json.load(handle))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
