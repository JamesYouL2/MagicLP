"""E18's driver: the report plan, the arm flags and the head-loss summary."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_aux  # noqa: E402
from learn import Config  # noqa: E402


class PlanTest(unittest.TestCase):
    def test_fresh_seeds_only_at_the_last_mark(self):
        early = train_aux.plan(1, last=False)
        final = train_aux.plan(6, last=True)
        self.assertFalse({t["seed"] for t in early} & set(train_aux.FRESH))
        verdict = [t for t in final if t["seed"] in train_aux.FRESH and t["a"] == "aux" and t["b"] == "control"]
        self.assertEqual(sorted(t["seed"] for t in verdict), list(train_aux.FRESH))
        self.assertEqual(len({train_aux.name(t) for t in final}), len(final))

    def test_arm_flags_are_train_options(self):
        self.assertEqual(train_aux.ARMS["control"], [])
        flags = train_aux.ARMS["aux"]
        fields = vars(Config())
        for flag, value in zip(flags[::2], flags[1::2]):
            self.assertIn(flag[2:].replace("-", "_"), fields)
            self.assertGreater(float(value), 0)

    def test_head_losses_first_and_last(self):
        rows = [{"aux_kind_ce": float(i), "aux_hand_bce": 1.0, "aux_card_ce": 2.0, "aux_target_ce": 3.0} for i in range(100)]
        got = train_aux.head_losses([{"kl": 0.0}] + rows)
        self.assertEqual(got["aux_kind_ce"]["first"], sum(range(25)) / 25)
        self.assertEqual(got["aux_kind_ce"]["last"], sum(range(75, 100)) / 25)
        self.assertEqual(train_aux.head_losses([{"kl": 0.0}]), {})


if __name__ == "__main__":
    unittest.main()
