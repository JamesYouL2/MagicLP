"""Standard-library checks for the E11 long-run driver's pure helpers."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import ppo_long as e


class MarkTests(unittest.TestCase):
    def test_mark_iteration_is_the_first_update_reaching_the_mark(self):
        self.assertEqual(e.mark_iteration([4, 4, 4], 8), 2)
        self.assertEqual(e.mark_iteration([4, 4, 4], 9), 3)
        self.assertIsNone(e.mark_iteration([4, 4, 4], 13))

    def test_swa_takes_the_last_snapshots_at_or_before_the_mark(self):
        snaps = [Path(f"pool/snap-{n:06d}.bin") for n in (150, 25, 50, 75, 100, 125)]
        self.assertEqual([p.name for p in e.swa_parts(snaps, 110)],
                         ["snap-000025.bin", "snap-000050.bin", "snap-000075.bin", "snap-000100.bin"])
        self.assertEqual(e.swa_parts(snaps, 150)[-1].name, "snap-000150.bin")
        with self.assertRaises(RuntimeError):
            e.swa_parts(snaps, 99)


class CloneTests(unittest.TestCase):
    def test_rounds_continue_only_while_each_beats_the_best_by_the_gain(self):
        self.assertTrue(e.clone_continue([]))
        self.assertEqual(e.clone_continue([0.40]), e.CLONE_ROUNDS > 1)
        with mock.patch.object(e, "CLONE_ROUNDS", 3):
            self.assertTrue(e.clone_continue([0.40, 0.411]))
            self.assertFalse(e.clone_continue([0.40, 0.405]))
            self.assertFalse(e.clone_continue([0.40, 0.42, 0.45]))  # the round cap

    def test_the_cap_is_the_clone_and_one_dagger_round(self):
        self.assertEqual(e.CLONE_ROUNDS, 2)
        self.assertFalse(e.clone_continue([0.40, 0.45]))

    def test_pick_is_the_best_round_and_the_later_on_a_tie(self):
        self.assertEqual(e.clone_pick([0.40, 0.42, 0.41]), 1)
        self.assertEqual(e.clone_pick([0.42, 0.42]), 1)


class PlanTests(unittest.TestCase):
    def names(self, k, remix=True, long=True):
        return {e.report_name(k, t) for t in e.plan(k, remix, long)}

    def test_mark_zero_reads_only_the_clone(self):
        self.assertTrue(all("-init-vs-" in n for n in self.names(0)))

    def test_mark_one_has_no_remix_reports(self):
        names = self.names(1)
        self.assertFalse(any("-R-vs-" in n for n in names))
        self.assertIn("m01-heldout-64-770000000-L-vs-deep", names)
        self.assertIn("m01-heldout-64-770000000-S47-vs-deep", names)

    def test_later_marks_compare_the_arms_and_every_fourth_adds_curated10(self):
        names = self.names(4)
        self.assertIn("m04-heldout-64-770000000-R-vs-L", names)
        self.assertIn("m04-curated10-740000000-R-vs-deep", names)
        self.assertFalse(any("curated10" in n for n in self.names(3)))

    def test_a_stopped_arm_drops_its_reports_and_the_head_to_head(self):
        names = self.names(4, long=False)
        self.assertFalse(any("-L-vs-" in n or "-vs-L" in n or "-S31-" in n for n in names))
        self.assertIn("m04-heldout-64-780000000-R-vs-deep", names)

    def test_the_last_mark_adds_quick(self):
        self.assertIn(f"m{e.MARKS:02d}-heldout-64-770000000-R-vs-quick", self.names(e.MARKS))

    def test_pooled_standard_error_of_independent_reports(self):
        p = e.pooled([{"score": 0.4, "paired_se": 0.03}, {"score": 0.5, "paired_se": 0.04}])
        self.assertAlmostEqual(p["score"], 0.45)
        self.assertAlmostEqual(p["se"], 0.025)
        self.assertIsNone(e.pooled([]))


class ResultTests(unittest.TestCase):
    def test_result_table_has_no_remix_columns_while_remix_is_off(self):
        row = {"decisions_per_seed": 2_500_000, "L_vs_deep": {"score": 0.5, "se": 0.01},
               f"L_vs_init_heldout-64_{e.HELDOUT[0]}": 0.6}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(e, "REMIX", False):
            e.write_result(Path(d), {"clone": {}, "marks": {"m01": row}, "failed": {}})
            text = (Path(d) / "RESULT.md").read_text()
        self.assertNotIn("R vs", text)
        self.assertIn("| 1 | 2,500,000 | 0.500 ± 0.010 | 0.600 |  /  |", text)


class HealthTests(unittest.TestCase):
    def test_unhealthy_reads_the_last_update(self):
        self.assertIsNone(e.unhealthy([]))
        self.assertIsNone(e.unhealthy([{"iteration": 0, "skipped": 1, "invalid": 0, "alarms": []},
                                       {"iteration": 1, "skipped": 0, "invalid": 0, "alarms": []}]))
        why = e.unhealthy([{"iteration": 0, "skipped": 0, "invalid": 0, "alarms": ["kl_spike"], "recorded": 7}])
        self.assertEqual(why["reasons"], ["kl_spike"])
        self.assertEqual(why["recorded_decisions"], 7)


if __name__ == "__main__":
    unittest.main()
