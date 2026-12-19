"""E46's plan (sixset.py on features v2): its matches and its rule against E44's net."""
from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seeds  # noqa: E402
import sixset  # noqa: E402

PLAN = json.loads((sixset.HERE / "plans" / "e46.json").read_text())
E44 = json.loads(sixset.PLAN.read_text())


def rep(score: float, se: float = 0.006) -> dict:
    return {"score": score, "paired_se": se}


def reports(held: float, shuffle: float, vs_e44: float, fra: float = 0.67) -> dict:
    out = {}
    for pod, x in PLAN["pods"].items():
        out[f"{pod}:six:six:blank"] = rep(held if x["set"] in PLAN["heldout"] else fra)
    for pod in PLAN["heldout"]:
        out[f"{pod}:six:six:shuffle"] = rep(shuffle)
        out[f"{pod}:six:e44six"] = rep(vs_e44)
    return out


class PlanTest(unittest.TestCase):
    def test_only_features_and_seeds_differ_from_e44(self):
        same = {k for k in E44 if k not in ("name", "title", "notes", "fresh", "references", "e38_ratio")}
        self.assertEqual({k: PLAN[k] for k in same}, {k: E44[k] for k in same})
        self.assertEqual(PLAN["features"], "v2")
        self.assertEqual(PLAN["compare"], "e44six")
        self.assertIsNone(PLAN["references"]["e44six"]["sha256"])

    def test_fresh_seeds_are_new(self):
        others = set()
        for path in seeds.PLANS.glob("*.json"):
            if path.name != "e46.json":
                others |= seeds.plan_seeds(json.loads(path.read_text()))
        held, trained = PLAN["fresh"]
        # later plans may use higher seeds; E46's must only stay a full step from everyone else's
        for seed in (held, trained):
            self.assertTrue(all(abs(seed - other) >= seeds.STEP for other in others))
        self.assertEqual(trained - held, seeds.STEP)

    def test_verdict_plays_e44s_net_on_trk(self):
        rows = sixset.verdict_matches(PLAN)
        e44 = [(m["pod"], m["a"], m["b"]) for m in rows if "e44six" in (m["a"], m["b"])]
        self.assertIn(("TRK", "six", "e44six"), e44)
        self.assertIn(("TRK-recipe", "six", "e44six"), e44)
        self.assertIn(("TRK-recipe", "e44six", PLAN["deep"]), e44)
        held = {m["seed"] for m in rows if PLAN["pods"][m["pod"]]["set"] in PLAN["heldout"]}
        self.assertEqual(held, {PLAN["fresh"][0]})


class RuleTest(unittest.TestCase):
    def test_calls(self):
        # FRA value 0.17: r_TRK = (held - 0.5) / 0.17
        self.assertEqual(sixset.rule(PLAN, reports(0.60, 0.53, 0.53))["call"], "works")
        self.assertEqual(sixset.rule(PLAN, reports(0.56, 0.53, 0.53))["call"], "better, not enough")
        self.assertEqual(sixset.rule(PLAN, reports(0.56, 0.53, 0.505))["call"], "no")
        self.assertEqual(sixset.rule(PLAN, reports(0.60, 0.50, 0.53))["call"], "better, not enough")

    def test_no_call_without_the_comparison(self):
        rep_ = reports(0.60, 0.53, 0.53)
        del rep_["TRK:six:e44six"]
        self.assertNotIn("call", sixset.rule(PLAN, rep_))

    def test_e44s_rule_is_unchanged(self):
        self.assertNotIn("compare", E44)
        self.assertNotIn("vs_compare", sixset.rule(E44, reports(0.60, 0.53, 0.53)))



class TimedOut(unittest.TestCase):
    def test_rule_needs_only_blank_shuffle_and_compare(self):
        needed = {(m["pod"], m["b"]) for m in sixset.verdict_matches(PLAN) if sixset.rule_needs(PLAN, m)}
        self.assertIn(("TRK", "six:shuffle"), needed)
        self.assertIn(("TLA", "six:blank"), needed)
        self.assertIn(("TRK", "e44six"), needed)
        self.assertNotIn(("TLA", PLAN["deep"]), needed)
        self.assertFalse(any(sixset.rule_needs(PLAN, m) for m in sixset.verdict_matches(PLAN) if m["a"] != "six"))
        # E44 has no compare net: only blanks and shuffles
        self.assertTrue(all(m["b"].startswith("six:") for m in sixset.verdict_matches(E44) if sixset.rule_needs(E44, m)))

    def test_result_lists_timed_out(self):
        import tempfile
        from pathlib import Path
        m = next(m for m in sixset.verdict_matches(PLAN) if m["pod"] == "TLA" and m["b"] == PLAN["deep"])
        with tempfile.TemporaryDirectory() as d:
            sixset.write_result(Path(d), PLAN, {"marks": {}, "reports": {}, "timed_out": [m]})
            text = (Path(d) / "RESULT.md").read_text()
        self.assertIn(f"| TLA | six | {PLAN['deep']} | 1000 | timed out, not scored | |", text)


class MarkStats(unittest.TestCase):
    def test_a_resumed_mark_reads_only_its_own_updates(self):
        rows = [{"recorded": 10, "wall_s": float(i), "alarms": ["invalid_action"] if i == 2 else [],
                 "invalid": int(i == 2), "hung": {"TLA": 1} if i == 5 else {},
                 "gauntlet": {"deep@pool": {"score": i / 10}}} for i in range(1, 7)]
        for mark in (1, 2, 3):  # the file holds three marks of two updates; each must not see the later ones
            self.assertEqual(sixset.mark_stats(rows, 2 * mark, 2), sixset.mark_stats(rows[:2 * mark], 2 * mark, 2))
        self.assertEqual(sixset.mark_stats(rows, 2, 2),
                         {"decisions": 20, "update_s": 1.5, "alarms": ["invalid_action"], "invalid_updates": 1,
                          "hung_calls": 0, "gauntlet": {"deep": 0.2}})


if __name__ == "__main__":
    unittest.main()
