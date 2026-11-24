"""The seed ledger: which evaluation seeds experiments have used, and the next unused ones.

Drivers before the engine cycle name their seeds in code (FRESH, TRACK, train_more.STAGES); the largest of
them is HISTORICAL_MAX, and test_seeds checks every one of those drivers against it. Engine-cycle
experiments name theirs in plans/*.json, which this module reads. A verdict seed must be new to every
earlier experiment, so allocation starts above everything used, one STEP apart.

The actor deals pair t of a report with seed + t for t < 2016 deck pairs x pairs, so seeds STEP apart keep
their deal ranges clear of each other up to MAX_PAIRS deals per seed.
"""
from __future__ import annotations

import json
from pathlib import Path

PLANS = Path(__file__).resolve().parent / "plans"
HISTORICAL_MAX = 1_020_000_000  # E23's second verdict seed
STEP = 10_000_000
DEAL_PAIRS = 64 * 63 // 2  # heldout-64's deck pairs
MAX_PAIRS = STEP // DEAL_PAIRS - 1


def plan_seeds(plan: dict) -> set[int]:
    return set(plan.get("track", [])) | set(plan.get("fresh", []))


def used(plans: Path = PLANS) -> set[int]:
    out = {HISTORICAL_MAX}
    for path in sorted(plans.glob("*.json")) if plans.exists() else []:
        out |= plan_seeds(json.loads(path.read_text()))
    return out


def allocate(n: int, plans: Path = PLANS) -> list[int]:
    top = max(used(plans))
    return [top + STEP * (k + 1) for k in range(n)]
