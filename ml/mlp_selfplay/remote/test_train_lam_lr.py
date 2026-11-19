"""E20's driver: the report plan, the arm flags and the reused control."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_lam_lr as e20  # noqa: E402
from learn import Config  # noqa: E402


def flags(arm: str) -> dict:
    args = e20.ARMS[arm]
    return dict(zip(args[::2], args[1::2]))


class PlanTest(unittest.TestCase):
    def test_fresh_seeds_only_at_the_last_mark(self):
        early = e20.plan(1, last=False)
        final = e20.plan(6, last=True)
        self.assertFalse({t["seed"] for t in early} & set(e20.FRESH))
        for arm in e20.TREATMENTS:
            verdict = [t for t in final if t["seed"] in e20.FRESH and t["a"] == arm and t["b"] == "control"]
            self.assertEqual(sorted(t["seed"] for t in verdict), list(e20.FRESH))
        self.assertEqual(len({e20.name(t) for t in final}), len(final))

    def test_fresh_seeds_are_new(self):
        import train_aux
        import train_lam
        import train_v21
        import train_wide
        used = set()
        for m in (train_aux, train_lam, train_v21, train_wide):
            used |= set(m.FRESH) | set(m.TRACK)
        self.assertFalse(set(e20.FRESH) & used)

    def test_control_is_e19s_reused_arm(self):
        import train_lam
        self.assertEqual(e20.REUSED, "lam90")
        self.assertEqual(flags("control"), {"--lam": train_lam.ARMS["lam90"][1], "--lr-max": train_lam.LR_MAX})
        self.assertEqual(e20.SEEDS, train_lam.SEEDS)
        self.assertEqual(e20.MARK_UPDATES, train_lam.MARK_UPDATES)
        self.assertEqual(e20.SNAPSHOT_EVERY, train_lam.SNAPSHOT_EVERY)

    def test_each_treatment_changes_one_thing(self):
        base = flags("control")
        for arm in e20.TREATMENTS:
            got = flags(arm)
            self.assertEqual(set(got), {"--lam", "--lr-max"})
            for flag in got:
                self.assertIn(flag[2:].replace("-", "_"), vars(Config()))
            changed = [f for f in got if got[f] != base[f]]
            self.assertEqual(len(changed), 1, arm)
        self.assertTrue(all(float(flags(a)["--lam"]) < 0.9 for a in ("lam80", "lam70", "lam60")))
        self.assertTrue(all(float(flags(a)["--lr-max"]) > 1e-4 for a in ("lr2", "lr4")))


if __name__ == "__main__":
    unittest.main()
