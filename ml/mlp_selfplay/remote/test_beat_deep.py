"""E49's plan and rule (beat_deep.py)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beat_deep as bd  # noqa: E402
import seeds  # noqa: E402

PLAN = json.loads(bd.PLAN.read_text())


def rep(score: float, se: float = 0.009) -> dict:
    return {"score": score, "paired_se": se, "capped": 1, "search_s": 5.0}


class PlanTest(unittest.TestCase):
    def test_the_six_training_sets(self):
        e46 = json.loads((seeds.PLANS / "e46.json").read_text())
        self.assertEqual(set(PLAN["pods"]), set(e46["train"]))
        self.assertEqual(len(PLAN["pods"]), 6)

    def test_fresh_seed_is_new(self):
        others = {seeds.HISTORICAL_MAX}
        for path in seeds.PLANS.glob("*.json"):
            if path.name != "e49.json":
                others |= seeds.plan_seeds(json.loads(path.read_text()))
        self.assertTrue(all(abs(PLAN["fresh"][0] - x) >= seeds.STEP for x in others))


class RuleTest(unittest.TestCase):
    def test_every_set_must_be_won(self):
        good = {f"{s}:search": rep(0.60) for s in PLAN["pods"]}
        self.assertTrue(bd.rule(PLAN, good)["search"]["all_sets"])
        self.assertFalse(bd.rule(PLAN, {**good, "HOB:search": rep(0.515)})["search"]["all_sets"])  # under 2 SE
        del good["TLA:search"]  # timed out: the goal stays open
        self.assertNotIn("all_sets", bd.rule(PLAN, good)["search"])

    def test_gain_is_paired(self):
        self.assertAlmostEqual(bd.gain([1.0, 0.5, 1.0], [0.5, 0.5, 0.5])["gain"], 1 / 3)
        with self.assertRaises(SystemExit):
            bd.gain([1.0], [1.0, 0.5])

    def test_result_table(self):
        reports = {"FRA:search": rep(0.7), "FRA:raw": rep(0.6), "HOB:search": rep(0.6)}
        summary = {"reports": reports, "gain": {"FRA": {"gain": 0.1, "paired_se": 0.01}}, "timed_out": ["TLA:search"],
                   "rule": bd.rule(PLAN, reports)}
        with tempfile.TemporaryDirectory() as d:
            bd.write_result(Path(d), PLAN, summary)
            text = (Path(d) / "RESULT.md").read_text()
        rows = [x for x in text.splitlines() if x.startswith("| ")]
        self.assertEqual({x.count("|") for x in rows}, {7})
        self.assertIn("| FRA | 0.700 ± 0.009 | 0.600 ± 0.009 | +0.100 ± 0.010 | 5.0 | 1 / 1 |", text)
        self.assertIn("| TLA |  |  |  |  |  /  |", text)
        self.assertIn("Timed out, not scored: TLA:search.", text)


if __name__ == "__main__":
    unittest.main()
