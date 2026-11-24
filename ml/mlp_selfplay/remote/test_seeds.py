"""The seed ledger: legacy drivers' seeds sit at or below HISTORICAL_MAX; allocation is new and spaced."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seeds  # noqa: E402

LEGACY = ("new_engine", "train_aux", "train_lam", "train_lam_lr", "train_long", "train_v21", "train_wide", "train_more")


def legacy_seeds() -> set[int]:
    out = set()
    for module in map(importlib.import_module, LEGACY):
        for constant in ("TRACK", "FRESH", "REPLAY", "UNUSED"):
            out |= set(getattr(module, constant, ()))
        for stage in getattr(module, "STAGES", {}).values():
            out |= set(stage.fresh)
    return out


class LedgerTest(unittest.TestCase):
    def test_legacy_drivers_are_covered(self):
        found = legacy_seeds()
        self.assertIn(seeds.HISTORICAL_MAX, found)  # E23's second verdict seed is the largest
        self.assertLessEqual(max(found), seeds.HISTORICAL_MAX)

    def test_allocation_is_above_everything_and_spaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            plans = Path(tmp)
            first = seeds.allocate(2, plans)
            self.assertEqual(first, [seeds.HISTORICAL_MAX + seeds.STEP, seeds.HISTORICAL_MAX + 2 * seeds.STEP])
            (plans / "e24.json").write_text(json.dumps({"track": [770_000_000, 780_000_000], "fresh": first}))
            second = seeds.allocate(2, plans)
            self.assertTrue(set(second).isdisjoint(seeds.used(plans)))
            self.assertEqual(second[0], first[1] + seeds.STEP)

    def test_committed_plans_do_not_reuse_verdict_seeds(self):
        fresh = [s for p in sorted(seeds.PLANS.glob("*.json")) for s in json.loads(p.read_text())["fresh"]]
        self.assertEqual(len(fresh), len(set(fresh)))
        self.assertTrue(set(fresh).isdisjoint(legacy_seeds()))

    def test_spacing_holds_the_largest_report(self):
        self.assertLess(seeds.DEAL_PAIRS * seeds.MAX_PAIRS, seeds.STEP)


if __name__ == "__main__":
    unittest.main()
