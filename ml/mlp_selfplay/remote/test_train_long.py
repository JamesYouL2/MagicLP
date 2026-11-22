"""E21's driver: the stopping rule, the best mark, the report plans and the recipe."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_long as e21  # noqa: E402
from learn import Config  # noqa: E402


class PlateauTest(unittest.TestCase):
    def test_never_before_the_minimum_mark(self):
        flat = [0.5] * e21.PLATEAU_MIN  # marks 0 .. PLATEAU_MIN - 1
        self.assertFalse(e21.plateaued(flat))
        self.assertTrue(e21.plateaued(flat + [0.5]))

    def test_steady_gain_keeps_going(self):
        rising = [0.5 + 0.004 * k for k in range(e21.MAX_MARKS + 1)]  # +0.004 per mark, 0.032 per window
        self.assertFalse(any(e21.plateaued(rising[:n]) for n in range(1, len(rising) + 1)))

    def test_stops_when_the_window_cannot_beat_the_best_by_the_gain(self):
        early = [0.5, 0.51, 0.52, 0.53, 0.54]
        window = [0.545, 0.548, 0.536, 0.541, 0.549, 0.539, 0.544, 0.547]
        self.assertTrue(e21.plateaued(early + window))
        self.assertFalse(e21.plateaued(early + window[:-1] + [0.551]))

    def test_best_mark_prefers_the_later_on_a_tie(self):
        self.assertIsNone(e21.best_mark([0.5]))
        self.assertEqual(e21.best_mark([0.5, 0.52, 0.53, 0.53, 0.51]), 3)
        self.assertEqual(e21.best_mark([0.5, 0.49]), 1)


class PlanTest(unittest.TestCase):
    def test_tracking_never_uses_the_fresh_seeds(self):
        for mark in range(1, e21.MAX_MARKS + 1):
            self.assertFalse({t["seed"] for t in e21.track_plan(mark)} & set(e21.FRESH))

    def test_lookback(self):
        self.assertFalse(any(t.get("lookback") for t in e21.track_plan(e21.LOOKBACK - 1)))
        self.assertEqual({t["b"] for t in e21.track_plan(e21.LOOKBACK) if t.get("lookback")}, {e21.START})
        self.assertEqual({t["b"] for t in e21.track_plan(9) if t.get("lookback")}, {e21.soup(9 - e21.LOOKBACK)})

    def test_report_names_are_unique(self):
        tasks = [t for m in range(1, e21.MAX_MARKS + 1) for t in e21.track_plan(m)] + e21.verdict_plan(7)
        self.assertEqual(len({e21.name(t) for t in tasks}), len(tasks))

    def test_tracking_deal_ranges_do_not_overlap(self):
        # eval seeds a pair with base + t, t < 2016 deck pairs x pairs; keep each seed's range clear of the next.
        span = 64 * 63 // 2 * e21.TRACK_PAIRS
        seeds = sorted(e21.TRACK)
        self.assertTrue(all(b - a > span for a, b in zip(seeds, seeds[1:])))

    def test_fresh_seeds_are_new(self):
        import magiclp_checks
        import ppo_branch
        import train_aux
        import train_lam
        import train_lam_lr
        import train_v21
        import train_wide
        used = set(magiclp_checks.FRESH) | set(ppo_branch.FRESH)
        for m in (train_aux, train_lam, train_lam_lr, train_v21, train_wide):
            used |= set(m.FRESH) | set(m.TRACK)
        self.assertFalse(set(e21.FRESH) & used)


class RecipeTest(unittest.TestCase):
    def test_recipe_is_e20s_control(self):
        import train_lam_lr
        self.assertEqual(e21.RECIPE, train_lam_lr.ARMS["control"])
        self.assertEqual(e21.SEEDS, train_lam_lr.SEEDS)
        self.assertEqual(e21.MARK_UPDATES, train_lam_lr.MARK_UPDATES)
        self.assertEqual(e21.SNAPSHOT_EVERY, train_lam_lr.SNAPSHOT_EVERY)
        self.assertEqual(e21.DEEP, train_lam_lr.DEEP)
        for flag in e21.RECIPE[::2]:
            self.assertIn(flag[2:].replace("-", "_"), vars(Config()))


if __name__ == "__main__":
    unittest.main()
