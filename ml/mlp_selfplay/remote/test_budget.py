"""E47's plan, matches and rule (budget.py)."""
from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budget  # noqa: E402
import seeds  # noqa: E402

PLAN = json.loads(budget.PLAN.read_text())


def rep(score: float, se: float = 0.003) -> dict:
    return {"score": score, "paired_se": se}


class PlanTest(unittest.TestCase):
    def test_fresh_seed_is_new(self):
        others = {seeds.HISTORICAL_MAX, 1_511_000_000}  # 1,511M: E46's second verdict seed
        for path in seeds.PLANS.glob("*.json"):
            if path.name < "e47.json":
                others |= seeds.plan_seeds(json.loads(path.read_text()))
        self.assertGreater(PLAN["fresh"][0], max(others))

    def test_matches(self):
        rows = budget.matches(PLAN)
        self.assertEqual([(r["a"], r["b"]) for r in rows],
                         [("six-k04", "m7-k06"), ("m7-k04", "m7-k06"), ("six-k04", "m7-k04"),
                          ("six-k04", PLAN["deep"]), ("m7-k04", PLAN["deep"]), ("m7-k06", PLAN["deep"])])
        self.assertEqual(budget.deck_pairs(PLAN), 2016)
        self.assertTrue(all(r["deals"] <= seeds.MAX_PAIRS for r in rows))
        self.assertTrue(all({r["a"], r["b"]} <= set(PLAN["nets"]) | {PLAN["deep"]} for r in rows))


class RuleTest(unittest.TestCase):
    def call(self, six, m7, direct):
        return budget.rule(PLAN, {"six-k04:m7-k06": rep(six), "m7-k04:m7-k06": rep(m7), "six-k04:m7-k04": rep(direct)})

    def test_confirm(self):
        for scores, want in [((0.50, 0.50, 0.50), "m7-k04"), ((0.50, 0.50, 0.52), "six-k04"),
                             ((0.50, 0.48, 0.52), "six-k04"), ((0.48, 0.50, 0.48), "m7-k04"), ((0.48, 0.48, 0.50), None)]:
            self.assertEqual(self.call(*scores)["confirm"], want, scores)

    def test_margin_needs_two_se(self):
        self.assertFalse(budget.qualifies(PLAN, rep(0.4855)))
        self.assertTrue(budget.qualifies(PLAN, rep(0.4865)))

    def test_partial(self):
        self.assertNotIn("confirm", budget.rule(PLAN, {"six-k04:m7-k06": rep(0.5)}))

    def test_change_is_paired(self):
        got = budget.change_vs_deep(PLAN, {"m7-k06": [1.0, 0.5, 0.0], "m7-k04": [0.5, 0.0, 0.0]})
        self.assertAlmostEqual(got["m7-k04"]["change"], -1 / 3)
        self.assertNotIn("six-k04", got)


if __name__ == "__main__":
    unittest.main()
