"""E45's plan, matches and rule (race.py)."""
from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import race  # noqa: E402
import seeds  # noqa: E402

PLAN = json.loads(race.PLAN.read_text())


def rep(score: float, se: float = 0.006) -> dict:
    return {"score": score, "paired_se": se}


class PlanTest(unittest.TestCase):
    def test_fresh_seed_is_new(self):
        others = set()
        for path in seeds.PLANS.glob("*.json"):
            if path.name < "e45.json":  # plans after E45 allocate above it
                others |= seeds.plan_seeds(json.loads(path.read_text()))
        # 1,461M: public-library checks; 1,451M: E43 (plans on main)
        self.assertGreater(PLAN["fresh"][0], max(others | {seeds.HISTORICAL_MAX, 1_461_000_000}))

    def test_verdict_matches(self):
        rows = race.verdict_matches(PLAN)
        self.assertEqual([(r["a"], r["b"], r["mark"]) for r in rows],
                         [("six", "m7", 1), ("six", "m7", 6), ("m7", PLAN["deep"], 6), ("six", PLAN["deep"], 6)])
        self.assertTrue(all(r["seed"] == PLAN["fresh"][0] and r["pairs"] <= seeds.MAX_PAIRS for r in rows))


class RuleTest(unittest.TestCase):
    def test_verdicts(self):
        cases = [((0.53, 0.52), "works"), ((0.53, 0.505), "head start only"), ((0.505, 0.53), "works"),
                 ((0.50, 0.50), "no"), ((0.47, 0.47), "no")]
        for (k1, k6), want in cases:
            got = race.rule(PLAN, {"six:m7:k01": rep(k1), "six:m7:k06": rep(k6)})
            self.assertEqual(got["verdict"], want, (k1, k6))

    def test_partial(self):
        self.assertEqual(race.rule(PLAN, {"six:m7:k01": rep(0.53)}), {"head_start": True})

    def test_catch_up(self):
        summary = {"start": {"six": {"score": 0.30}}, "marks": {
            "1": {"six": {"deep": {"score": 0.40}}, "m7": {"deep": {"score": 0.35}}},
            "6": {"six": {"deep": {"score": 0.50}}, "m7": {"deep": {"score": 0.42}}}}}
        self.assertEqual(race.catch_up(PLAN, summary), 6)
        summary["marks"]["6"]["m7"]["deep"]["score"] = 0.39
        self.assertEqual(race.catch_up(PLAN, summary), 1)
        summary["marks"]["6"]["m7"]["deep"]["score"] = 0.60
        self.assertIsNone(race.catch_up(PLAN, summary))


if __name__ == "__main__":
    unittest.main()
