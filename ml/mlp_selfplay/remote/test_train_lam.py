"""E19's driver: the report plan and the arm flags."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_lam  # noqa: E402
from learn import Config  # noqa: E402


class PlanTest(unittest.TestCase):
    def test_fresh_seeds_only_at_the_last_mark(self):
        early = train_lam.plan(1, last=False)
        final = train_lam.plan(6, last=True)
        self.assertFalse({t["seed"] for t in early} & set(train_lam.FRESH))
        for arm in train_lam.TREATMENTS:
            verdict = [t for t in final if t["seed"] in train_lam.FRESH and t["a"] == arm and t["b"] == "control"]
            self.assertEqual(sorted(t["seed"] for t in verdict), list(train_lam.FRESH))
        self.assertEqual(len({train_lam.name(t) for t in final}), len(final))

    def test_fresh_seeds_are_new(self):
        import train_aux
        self.assertFalse(set(train_lam.FRESH) & (set(train_aux.FRESH) | set(train_aux.TRACK)))

    def test_control_matches_e18_and_lams_are_train_options(self):
        import train_aux
        self.assertEqual(train_lam.ARMS["control"], train_aux.ARMS["control"])
        self.assertEqual(Config().lam, 0.98)
        for arm in train_lam.TREATMENTS:
            flag, value = train_lam.ARMS[arm]
            self.assertIn(flag[2:].replace("-", "_"), vars(Config()))
            self.assertLess(float(value), Config().lam)


if __name__ == "__main__":
    unittest.main()
