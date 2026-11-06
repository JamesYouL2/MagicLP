"""Two sequential 5M-decision E5-r4 PPO runs; deploy beside ppo.py and source/."""
import hashlib
import json
from pathlib import Path

import ppo


def main():
    root = Path(__file__).resolve().parent
    plan = {"seeds": [31, 47], "decision_budget": 5_000_000,
            "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [*root.glob("*.py"), *(root / "source").glob("*.py")]}}
    plan_path = root / "comparison-plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise RuntimeError("Comparison source/plan changed; use a new run directory")
    plan_path.write_text(json.dumps(plan, indent=2))
    results = []
    for seed in (31, 47):
        print(f"START training seed {seed}, target 5,000,000 recorded decisions", flush=True)
        result = ppo.main(root / f"seed-{seed}", base=root.parent, source=root / "source",
                          seed=seed, decision_budget=5_000_000, iters=2000,
                          snapshot_every=25, eval_limit=1000, late_count=4,
                          eval_seeds=(730000000, 740000000))
        blocks = {}
        for opponent in ("deep-format-v18", "quick-blind-v10", "control"):
            for eval_seed in (730000000, 740000000):
                reports = [report for name, report in result["reports"].items()
                           if name.startswith("ppo-") and name.endswith(f"-vs-{opponent}-{eval_seed}")]
                if len(reports) != 4:
                    raise RuntimeError("Incomplete late-snapshot block")
                blocks[f"{opponent}-{eval_seed}"] = sum(r["score"] for r in reports) / 4
        result["late_block_mean_scores"] = blocks
        results.append(result)
        # Updated after each seed, so a completed first run remains reviewable.
        (root / "comparison.json").write_text(json.dumps({
            "note": "Four snapshots share evaluation deals; do not treat them as independent repeats. FRA only.",
            "seeds": results}, indent=2))
    print("PPO COMPARISON DONE; inspect both seeds and all four late snapshots", flush=True)


if __name__ == "__main__":
    main()
