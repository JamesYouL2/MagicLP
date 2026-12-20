"""E48's plan and rule (confirm_budget.py), and train.py's guard against a stalled self-play call."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import confirm_budget as cb  # noqa: E402
import seeds  # noqa: E402
import train  # noqa: E402

PLAN = json.loads(cb.PLAN.read_text())
E44 = json.loads((seeds.PLANS / "e44.json").read_text())


def reports(scores: dict, se: float = 0.003) -> dict:
    return {f"{s}:{seed}:six:m7": {"score": x, "paired_se": se} for (s, seed), x in scores.items()}


class PlanTest(unittest.TestCase):
    def test_sets_are_outside_e44(self):
        self.assertFalse(set(PLAN["sets"]) & (set(E44["train"]) | set(E44["heldout"])))
        self.assertEqual(len(cb.cells(PLAN)), 4)

    def test_fresh_seeds_are_new_and_clear_of_each_other(self):
        others = {seeds.HISTORICAL_MAX}
        for path in seeds.PLANS.glob("*.json"):
            if path.name != "e48.json":
                others |= seeds.plan_seeds(json.loads(path.read_text()))
        for seed in PLAN["fresh"]:
            self.assertTrue(all(abs(seed - x) >= seeds.STEP for x in others))
        self.assertEqual(len(PLAN["fresh"]), len(PLAN["seeds"]))
        self.assertEqual(PLAN["fresh"][1] - PLAN["fresh"][0], seeds.STEP)
        self.assertTrue(all(m["deals"] <= seeds.MAX_PAIRS for m in cb.matches(PLAN)))

    def test_recipe_is_e47s(self):
        e47 = json.loads((seeds.PLANS / "e47.json").read_text())
        self.assertEqual((PLAN["margin"], PLAN["h2h_deals"]), (e47["margin"], e47["h2h_deals"]))
        self.assertEqual((cb.updates(PLAN, "six"), cb.updates(PLAN, "m7")), (1000, 1500))


class RuleTest(unittest.TestCase):
    def test_every_cell_must_pass(self):
        good = {c: 0.495 for c in cb.cells(PLAN)}
        self.assertTrue(cb.rule(PLAN, reports(good))["confirmed"])
        for c in good:
            self.assertFalse(cb.rule(PLAN, reports({**good, c: 0.485}))["confirmed"])  # 0.485 - 2 SE is under 0.48

    def test_no_call_before_every_cell(self):
        got = cb.rule(PLAN, reports({cb.cells(PLAN)[0]: 0.40}))
        self.assertEqual(list(got["cells"].values()), [False])
        self.assertNotIn("confirmed", got)


class StallTest(unittest.TestCase):
    def play(self, stalls: int):
        calls = []

        def fake(args, mode, *rest, decks, timeout=None):
            calls.append(int(rest[rest.index("--first-id") + 1]))
            if len(calls) <= stalls:
                raise subprocess.TimeoutExpired("actor", timeout)
            return {"timeout": timeout}
        real, train.actor = train.actor, fake
        try:
            return train.selfplay(SimpleNamespace(actor_timeout=5.0, decks="d"), 120, "--games", "20"), calls
        finally:
            train.actor = real

    def test_a_stalled_call_is_replayed_on_other_deals(self):
        self.assertEqual(self.play(0), (({"timeout": 5.0}, 0), [120]))
        self.assertEqual(self.play(2), (({"timeout": 5.0}, 2), [120, 120 + train.HANG_SHIFT, 120 + 2 * train.HANG_SHIFT]))

    def test_it_gives_up_after_three(self):
        with self.assertRaises(SystemExit):
            self.play(3)


if __name__ == "__main__":
    unittest.main()
