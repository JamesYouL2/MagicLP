"""Standard-library checks for the E8 refresh-interval sweep."""
import copy
import unittest

import ppo_refresh


def e7_manifest():
    return {
        "arms": {"control": [], "refresh25": ["--ref-refresh", "25"]},
        "seeds": list(ppo_refresh.SEEDS), "budget": ppo_refresh.BUDGET,
        "snapshot_every": ppo_refresh.SNAPSHOT_EVERY, "late": ppo_refresh.LATE,
        "blocks": [list(b) for b in ppo_refresh.BLOCKS], "anchors": dict(ppo_refresh.ANCHORS),
        "pairs": 1000, "limit": 1000, "workers": 8, "knowledge": "format-pool-v1",
        "input_sha256": {"actor": "a", "pack": "b"},
        "source_sha256": {"ppo.py": "p", "train.py": "t", "ppo_arms.py": "driver"},
    }


class PlanTests(unittest.TestCase):
    def test_every_report_is_planned_once(self):
        names = [ppo_refresh.name(t) for t in ppo_refresh.plan()]
        self.assertEqual(len(names), len(set(names)))
        # Seeds x blocks x new arms x (Deep18, quick10, E7 control, E7 refresh25).
        self.assertEqual(len(names), 2 * 4 * 4 * 4)

    def test_each_new_arm_meets_both_e7_references_on_every_block(self):
        tasks = ppo_refresh.plan()
        for seed in ppo_refresh.SEEDS:
            for arm in ppo_refresh.ARMS:
                for ref in ppo_refresh.E7_ARMS:
                    blocks = [(t["pod"], t["eval_seed"]) for t in tasks
                              if t["seed"] == seed and t["a"] == arm and t["b"] == ref]
                    self.assertEqual(blocks, list(ppo_refresh.BLOCKS))

    def test_arms_differ_only_by_the_refresh_interval(self):
        intervals = sorted(int(f[1]) for f in ppo_refresh.ARMS.values())
        self.assertEqual(intervals, [5, 10, 50, 100])
        self.assertTrue(all(f[0] == "--ref-refresh" and len(f) == 2 for f in ppo_refresh.ARMS.values()))
        self.assertNotIn(25, intervals)  # E7's refresh25 is reused, not retrained


class E7GuardTests(unittest.TestCase):
    inputs = {"actor": "a", "pack": "b"}
    sources = {"ppo.py": "p", "train.py": "t"}

    def test_matching_e7_setup_passes(self):
        ppo_refresh.check_against_e7(e7_manifest(), self.inputs, self.sources)

    def test_changed_binary_or_source_is_refused(self):
        with self.assertRaises(RuntimeError):
            ppo_refresh.check_against_e7(e7_manifest(), {**self.inputs, "actor": "x"}, self.sources)
        with self.assertRaises(RuntimeError):
            ppo_refresh.check_against_e7(e7_manifest(), self.inputs, {**self.sources, "train.py": "x"})

    def test_changed_budget_or_blocks_is_refused(self):
        for key, value in (("budget", 1), ("blocks", []), ("seeds", [1])):
            manifest = copy.deepcopy(e7_manifest())
            manifest[key] = value
            with self.assertRaises(RuntimeError):
                ppo_refresh.check_against_e7(manifest, self.inputs, self.sources)


if __name__ == "__main__":
    unittest.main()
