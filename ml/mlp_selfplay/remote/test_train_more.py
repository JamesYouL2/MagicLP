"""E22/E23's driver: the stages, the best mark and the report plans."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_long as e21  # noqa: E402
import train_more as e22  # noqa: E402


E22, E23 = e22.STAGES["e22"], e22.STAGES["e23"]


class StageTest(unittest.TestCase):
    def test_e22_is_what_ran(self):
        # 0231ddd's constants, which E22 ran with (docs/research/magiclp-e22-2026-11-23/manifest.json).
        self.assertEqual((E22.first, E22.last, E22.incumbent, E22.fresh, E22.verdict_pairs),
                         (13, 28, "L12", (990_000_000, 1_000_000_000), 2000))

    def test_each_stage_starts_where_the_last_stopped(self):
        self.assertEqual(E22.source_last, 12)  # E21's plateau stop
        self.assertEqual(E23.source_last, E22.last)
        for stage in e22.STAGES.values():
            self.assertEqual(stage.last - stage.first + 1, e22.MARKS)
            self.assertLessEqual(stage.first - e22.LOOKBACK, stage.source_last)

    def test_e23_plays_e22s_best_soup(self):
        self.assertEqual(E23.incumbent, e22.soup(26))  # docs/research/magiclp-e22-2026-11-23: best mark 26

    def test_best_mark_prefers_the_later_on_a_tie(self):
        self.assertIsNone(e22.best_mark({}))
        self.assertEqual(e22.best_mark({13: 0.52, 14: 0.53, 15: 0.53, 16: 0.51}), 15)
        self.assertEqual(e22.best_mark({13: 0.49}), 13)

    def test_soups_match_e21s_names(self):
        self.assertEqual(e22.soup(12), e21.soup(12))


class PlanTest(unittest.TestCase):
    def test_tracking_matches_e21(self):
        for mark in range(E22.first, E23.last + 1):
            self.assertEqual(e22.track_plan(mark), e21.track_plan(mark))

    def test_first_lookbacks_reach_the_previous_stages_soups(self):
        for stage in e22.STAGES.values():
            backs = {t["b"] for m in range(stage.first, stage.first + e22.LOOKBACK)
                     for t in e22.track_plan(m) if t.get("lookback")}
            self.assertEqual(backs, {e22.soup(k) for k in range(stage.first - e22.LOOKBACK, stage.first)})

    def test_tracking_never_uses_fresh_seeds(self):
        fresh = {s for stage in e22.STAGES.values() for s in stage.fresh}
        for mark in range(E22.first, E23.last + 1):
            self.assertFalse({t["seed"] for t in e22.track_plan(mark)} & fresh)

    def test_verdict(self):
        for stage in e22.STAGES.values():
            plan = e22.verdict_plan(stage, stage.last)
            head = [t for t in plan if t["b"] == stage.incumbent]
            self.assertEqual({t["seed"] for t in head}, set(stage.fresh))
            self.assertTrue(all(t["pairs"] == stage.verdict_pairs and t["a"] == e22.soup(stage.last) for t in head))
            self.assertEqual({t["b"] for t in plan}, {stage.incumbent, e22.START, e22.DEEP})

    def test_report_names_are_unique(self):
        for stage in e22.STAGES.values():
            tasks = [t for m in range(stage.first, stage.last + 1) for t in e22.track_plan(m)]
            tasks += e22.verdict_plan(stage, stage.last)
            self.assertEqual(len({e22.name(t) for t in tasks}), len(tasks))

    def test_fresh_deal_ranges_do_not_overlap(self):
        # eval seeds a pair with base + t, t < 2016 deck pairs x pairs; keep each seed's range clear of the next.
        seeds = sorted((s, stage.verdict_pairs) for stage in e22.STAGES.values() for s in stage.fresh)
        self.assertTrue(all(b - a > 64 * 63 // 2 * pairs for (a, pairs), (b, _) in zip(seeds, seeds[1:])))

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
        for stage in e22.STAGES.values():  # in order: each stage's seeds are new to every earlier one
            self.assertFalse(set(stage.fresh) & used)
            used |= set(stage.fresh)


if __name__ == "__main__":
    unittest.main()
