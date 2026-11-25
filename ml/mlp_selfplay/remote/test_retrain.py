"""The engine-cycle driver: plan validation and the report plans."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import retrain  # noqa: E402
import seeds  # noqa: E402

PLAN = {"name": "E99", "simulator": "0" * 40, "engine": "sim-engine-v277", "deep": "deep-format-v26",
        "old_deep": "deep-format-v21", "incumbent": {"name": "magiclp4", "path": "magiclp/magiclp-4.bin", "sha256": "0" * 64},
        "marks": 16, "track": [770_000_000, 780_000_000], "fresh": [1_030_000_000, 1_040_000_000]}


def load(**change) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "plan.json"
        path.write_text(json.dumps({**PLAN, **change}))
        return retrain.load_plan(path)


class PlanTest(unittest.TestCase):
    def test_defaults_fill_in(self):
        plan = load()
        self.assertEqual(plan["mark_updates"], 250)
        self.assertEqual(plan["verdict_pairs"], 4000)

    def test_refuses_bad_plans(self):
        for change in ({"deep": "deep-format-v21"}, {"fresh": [770_000_000, 1]}, {"fresh": [1]},
                       {"marks": 0}, {"mark_updates": 60}, {"snapshot_every": 40},
                       {"incumbent": {"name": "L12", "path": "x", "sha256": "0"}},
                       {"incumbent": {"name": "magiclp4"}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                load(**change)
        with self.assertRaises(ValueError):
            retrain.load_plan(self._without("fresh"))
        with self.assertRaises(ValueError):
            load(driver="train_arms")

    def _without(self, key: str) -> Path:
        tmp = Path(tempfile.mkdtemp())
        (tmp / "plan.json").write_text(json.dumps({k: v for k, v in PLAN.items() if k != key}))
        return tmp / "plan.json"

    def test_committed_plans_load(self):
        for path in sorted(seeds.PLANS.glob("*.json")):
            if json.loads(path.read_text()).get("driver", "retrain") != "retrain":
                continue  # test_train_arms loads those
            with self.subTest(plan=path.name):
                plan = retrain.load_plan(path)
                self.assertEqual(path.stem, plan["name"].lower())


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.plan = load()

    def test_baseline(self):
        tasks = retrain.baseline_plan(self.plan)
        self.assertEqual(len(tasks), 5)
        self.assertEqual({(t["a"], t["b"]) for t in tasks},
                         {("magiclp4", "deep-format-v26"), ("magiclp4", "deep-format-v21"),
                          ("deep-format-v26", "deep-format-v21")})
        self.assertTrue(all(t["seed"] in self.plan["track"] for t in tasks))

    def test_tracking_looks_back_only_when_it_can(self):
        early = retrain.track_plan(self.plan, retrain.LOOKBACK)
        self.assertFalse(any(t.get("lookback") for t in early))
        late = retrain.track_plan(self.plan, retrain.LOOKBACK + 1)
        self.assertEqual({t["b"] for t in late if t.get("lookback")}, {retrain.soup(1)})
        heads = [t for t in late if t["b"] == "magiclp4"]
        self.assertEqual([t["pairs"] for t in heads], [4000, 4000])

    def test_verdict_uses_only_fresh_seeds(self):
        tasks = retrain.verdict_plan(self.plan, 7)
        self.assertTrue(all(t["seed"] in self.plan["fresh"] and t["a"] == "L07" for t in tasks))
        self.assertEqual(sorted(t["pairs"] for t in tasks if t["b"] == "magiclp4"), [4000, 4000])

    def test_report_names_are_unique(self):
        tasks = retrain.baseline_plan(self.plan) + [t for m in range(1, 17) for t in retrain.track_plan(self.plan, m)]
        tasks += retrain.verdict_plan(self.plan, 9)
        self.assertEqual(len({retrain.name(t) for t in tasks}), len(tasks))

    def test_best_mark_prefers_the_later_tie(self):
        self.assertEqual(retrain.best_mark({1: 0.51, 2: 0.53, 3: 0.53}), 3)
        self.assertIsNone(retrain.best_mark({}))

    def test_short(self):
        self.assertEqual(retrain.short("deep-format-v26"), "Deep v26")
        self.assertEqual(retrain.short("magiclp4"), "magiclp4")


if __name__ == "__main__":
    unittest.main()
