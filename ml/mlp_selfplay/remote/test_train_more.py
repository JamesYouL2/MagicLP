"""E22's driver: the budget, the best mark, the report plans and the recipe."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_long as e21  # noqa: E402
import train_more as e22  # noqa: E402


class MarkTest(unittest.TestCase):
    def test_continues_where_e21_stopped(self):
        self.assertEqual(e22.FIRST_MARK, e22.E21_LAST + 1)
        self.assertEqual(e22.LAST_MARK - e22.FIRST_MARK + 1, 16)
        self.assertLessEqual(e22.LAST_MARK, e21.MAX_MARKS)

    def test_best_mark_prefers_the_later_on_a_tie(self):
        self.assertIsNone(e22.best_mark({}))
        self.assertEqual(e22.best_mark({13: 0.52, 14: 0.53, 15: 0.53, 16: 0.51}), 15)
        self.assertEqual(e22.best_mark({13: 0.49}), 13)

    def test_soups_match_e21s_names(self):
        self.assertEqual(e22.soup(12), e21.soup(12))
        self.assertEqual(e22.INCUMBENT, e22.soup(e22.E21_LAST))


class PlanTest(unittest.TestCase):
    def test_tracking_matches_e21(self):
        for mark in range(e22.FIRST_MARK, e22.LAST_MARK + 1):
            self.assertEqual(e22.track_plan(mark), e21.track_plan(mark))

    def test_first_lookbacks_reach_e21s_soups(self):
        backs = {t["b"] for m in range(e22.FIRST_MARK, e22.FIRST_MARK + e22.LOOKBACK)
                 for t in e22.track_plan(m) if t.get("lookback")}
        self.assertEqual(backs, {e22.soup(k) for k in range(e22.FIRST_MARK - e22.LOOKBACK, e22.FIRST_MARK)})

    def test_tracking_never_uses_the_fresh_seeds(self):
        for mark in range(e22.FIRST_MARK, e22.LAST_MARK + 1):
            self.assertFalse({t["seed"] for t in e22.track_plan(mark)} & set(e22.FRESH))

    def test_verdict(self):
        plan = e22.verdict_plan(20)
        head = [t for t in plan if t["b"] == e22.INCUMBENT]
        self.assertEqual({t["seed"] for t in head}, set(e22.FRESH))
        self.assertTrue(all(t["pairs"] == e22.VERDICT_PAIRS and t["a"] == "L20" for t in head))
        self.assertEqual({t["b"] for t in plan}, {e22.INCUMBENT, e22.START, e22.DEEP})

    def test_report_names_are_unique(self):
        tasks = [t for m in range(e22.FIRST_MARK, e22.LAST_MARK + 1) for t in e22.track_plan(m)] + e22.verdict_plan(20)
        self.assertEqual(len({e22.name(t) for t in tasks}), len(tasks))

    def test_fresh_deal_ranges_do_not_overlap(self):
        # eval seeds a pair with base + t, t < 2016 deck pairs x pairs; keep each seed's range clear of the next.
        span = 64 * 63 // 2 * e22.VERDICT_PAIRS
        seeds = sorted(e22.FRESH)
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
        for m in (train_aux, train_lam, train_lam_lr, train_v21, train_wide, e21):
            used |= set(m.FRESH) | set(m.TRACK)
        self.assertFalse(set(e22.FRESH) & used)


if __name__ == "__main__":
    unittest.main()
