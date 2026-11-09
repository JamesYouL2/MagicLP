"""Standard-library checks for the E10 follow-up queue."""
from pathlib import Path
import unittest

import ppo_followup as f


def summary(scores: dict[str, list[tuple[float, float]]], pod="heldout-64") -> dict:
    out = {}
    for arm, rows in scores.items():
        for k, (score, se) in enumerate(rows):
            seed = f.SEEDS[k % 2]
            out[f"{arm}-{k}"] = {"a": arm, "b": f.BASELINE, "pod": pod, "seed": seed, "score": score,
                                 "paired_se": se}
            out[f"{arm}-{k}-deep"] = {"a": arm, "b": "deep18", "pod": pod, "seed": seed, "score": 0.9,
                                      "paired_se": 0.01}
    return out


FLAT = [(0.5, 0.01)] * 8


class SelectionTests(unittest.TestCase):
    def e8(self, **arms):
        return summary({a: arms.get(a, FLAT) for a in f.E8_ARMS}, pod="curated10")

    def e9(self, **arms):
        return summary({a: arms.get(a, FLAT[:4]) for a in f.E9_ARMS})

    def test_no_clear_winner_keeps_e7(self):
        s = f.select(self.e8(refresh10=[(0.505, 0.01)] * 8), self.e9())
        self.assertEqual((s["interval"], s["pool"], s["control"]), (25, "pod96", ["e7", "refresh25"]))

    def test_a_winner_must_win_at_every_seed(self):
        one_seed = [(0.56, 0.01), (0.495, 0.01)] * 4  # pooled .5275, clears 2 SE, loses at seed 47
        self.assertEqual(f.select(self.e8(refresh10=one_seed), self.e9())["interval"], 25)

    def test_an_arm_missing_a_seed_cannot_win(self):
        e8 = self.e8(refresh100=[(0.6, 0.01)] * 8)
        e8 = {k: v for k, v in e8.items() if not (v["a"] == "refresh100" and v["seed"] == 31)}
        self.assertEqual(f.select(e8, self.e9())["interval"], 25)

    def test_an_arm_with_no_reports_is_left_out(self):
        e8 = {k: v for k, v in self.e8(refresh10=[(0.53, 0.01)] * 8).items() if v["a"] != "refresh100"}
        s = f.select(e8, self.e9())
        self.assertNotIn("refresh100", s["e8"])
        self.assertEqual(s["interval"], 10)

    def test_clear_interval_winner_reuses_its_e8_runs(self):
        s = f.select(self.e8(refresh10=[(0.53, 0.01)] * 8), self.e9())
        self.assertEqual((s["interval"], s["pool"], s["control"]), (10, "pod96", ["e8", "refresh10"]))

    def test_clear_pool_winner_reuses_its_e9_runs(self):
        s = f.select(self.e8(), self.e9(poolall=[(0.54, 0.01)] * 4))
        self.assertEqual(s["control"], ["e9", "poolall"])

    def test_both_winners_need_a_new_combo_control(self):
        s = f.select(self.e8(refresh50=[(0.53, 0.01)] * 8), self.e9(pool1000=[(0.54, 0.01)] * 4))
        self.assertEqual(s["control"], ["e10", "combo"])
        flags = f.combo_flags(s, Path("d"))
        self.assertEqual(flags, ["--ref-refresh", "50", "--decks", str(Path("d") / "pool-1000.json")])

    def test_pool_choice_reads_only_heldout_reports(self):
        e9 = self.e9()
        e9.update(summary({"pool1000": [(0.7, 0.01)] * 4}, pod="curated10"))
        e9 = {k + ("-c" if v["pod"] == "curated10" else ""): v for k, v in e9.items()}
        e9.update(self.e9())
        self.assertEqual(f.select(self.e8(), e9)["pool"], "pod96")

    def test_se_pools_as_root_sum_square_over_count(self):
        p = f.pooled(summary({"x": [(0.6, 0.03), (0.4, 0.04)]}), "x")
        self.assertAlmostEqual(p["score"], 0.5)
        self.assertAlmostEqual(p["se"], 0.025)


class PlanTests(unittest.TestCase):
    def test_every_report_is_planned_once(self):
        names = [f.name(t) for t in f.plan()]
        self.assertEqual(len(names), len(set(names)))
        per_block = 2 + 3 + 3 + len(f.PILOT_MARKS) + len(f.VARIANTS) * len(f.SEEDS) * 2
        self.assertEqual(len(names), len(f.BLOCKS) * per_block)

    def test_each_variant_meets_its_own_seed_control_on_every_block(self):
        tasks = f.plan()
        for variant in f.VARIANTS:
            for seed in f.SEEDS:
                blocks = {(t["pod"], t["eval_seed"]) for t in tasks
                          if t["a"] == (variant, seed) and t["b"] == ("control", seed)}
                self.assertEqual(blocks, set(f.BLOCKS))

    def test_blocks_reuse_e9_heldout_and_e7_curated_seeds(self):
        self.assertEqual({s for p, s in f.BLOCKS if p == "heldout-64"}, {770000000, 780000000})
        self.assertEqual({s for p, s in f.BLOCKS if p == "curated10"}, {730000000, 740000000})


class HealthTests(unittest.TestCase):
    def test_a_skipped_step_in_the_last_update_is_a_health_stop(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "metrics.jsonl"
            self.assertIsNone(f.unhealthy(Path(d)))
            rows = [{"iteration": 0, "recorded": 10, "skipped": 0, "invalid": 0, "alarms": [], "kl": 0.003}]
            m.write_text("\n".join(json.dumps(r) for r in rows))
            self.assertIsNone(f.unhealthy(Path(d)))
            rows.append({"iteration": 1, "recorded": 10, "skipped": 2, "invalid": 0,
                         "alarms": ["nonfinite_step"], "kl": 0.003})
            m.write_text("\n".join(json.dumps(r) for r in rows))
            why = f.unhealthy(Path(d))
            self.assertEqual((why["reasons"], why["iteration"], why["recorded_decisions"]), (["skipped"], 1, 20))


class SnapshotTests(unittest.TestCase):
    def test_first_snapshot_at_or_past_the_mark(self):
        rows = [{"iteration": i, "recorded": 100} for i in range(100)]
        pool = Path("pool")
        # 2,000 decisions are reached after update 19 (20 updates); the next snapshot is snap-25.
        self.assertEqual(f.snapshot_at(rows, 2000, pool), pool / "snap-000025.bin")
        self.assertEqual(f.snapshot_at(rows, 2500, pool), pool / "snap-000025.bin")
        self.assertEqual(f.snapshot_at(rows, 2501, pool), pool / "snap-000050.bin")
        with self.assertRaises(RuntimeError):
            f.snapshot_at(rows, 10_001, pool)


if __name__ == "__main__":
    unittest.main()
