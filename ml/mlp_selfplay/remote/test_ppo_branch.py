"""Standard-library checks for the E13 driver's pure helpers and its branch copy."""
import json
from pathlib import Path
import tempfile
import unittest

import ppo_branch as b


def row(score, se=0.006):
    return {"score": score, "paired_se": se}


class BranchPointTests(unittest.TestCase):
    def test_budget_counts_from_e11s_mark(self):
        self.assertEqual(b.budget(0), 22_500_000)
        self.assertEqual(b.budget(10), 47_500_000)

    def test_a_run_stopped_at_the_mark_is_accepted(self):
        self.assertEqual(b.branch_point([22_500_000, 8_637], 2), 22_508_637)

    def test_metrics_must_match_the_saved_state(self):
        with self.assertRaises(RuntimeError):
            b.branch_point([22_500_000, 8_637], 3)

    def test_a_run_short_of_or_past_the_mark_is_refused(self):
        for total in (22_499_999, 22_500_000 + b.BRANCH_SLACK):
            with self.assertRaises(RuntimeError):
                b.branch_point([total], 1)

    def test_rebased_pool_points_at_the_copies_and_keeps_the_rest(self):
        state = {"iteration": 7, "pool": ["C:\\e11\\long\\seed-31\\train\\pool\\snap-000025.bin", "/x/pool/snap-000050.bin"]}
        got = b.rebased(state, Path("/new/pool"))
        self.assertEqual(got["pool"], ["/new/pool/snap-000025.bin", "/new/pool/snap-000050.bin"])
        self.assertEqual(got["iteration"], 7)
        self.assertTrue(state["pool"][0].startswith("C:\\e11"))  # the input is not edited

    def test_branch_copies_the_resumable_state_and_leaves_the_source_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "e11" / "seed-31", Path(tmp) / "e13" / "gap" / "seed-31"
            (src / "train" / "pool").mkdir(parents=True)
            (src / "control").mkdir()
            dst.parent.mkdir(parents=True)
            (src / "control" / "bc.pt").write_bytes(b"clone")
            (src / "train" / "ckpt.pt").write_bytes(b"ckpt")
            (src / "train" / "summary-not-copied.json").write_text("{}")
            snaps = [src / "train" / "pool" / f"snap-{n:06d}.bin" for n in (25, 50)]
            for snap in snaps:
                snap.write_bytes(snap.name.encode())
            (src / "train" / "metrics.jsonl").write_text(
                json.dumps({"recorded": 22_500_000}) + "\n" + json.dumps({"recorded": 9_000}) + "\n")
            (src / "train" / "state.json").write_text(json.dumps({"iteration": 2, "pool": [str(snaps[1])]}))
            before = sorted(p.name for p in src.rglob("*"))
            b.branch(src, dst)
            b.branch(src, dst)  # a resume does not copy again
            self.assertEqual(sorted(p.name for p in src.rglob("*")), before)
            state = json.loads((dst / "train" / "state.json").read_text())
            self.assertEqual(state["pool"], [str(dst / "train" / "pool" / "snap-000050.bin")])
            self.assertEqual(sorted(p.name for p in (dst / "train").iterdir()),
                             ["ckpt.pt", "metrics.jsonl", "pool", "state.json"])
            self.assertEqual([p.name for p in (dst / "train" / "pool").iterdir()], ["snap-000050.bin"])
            self.assertEqual((dst / "control" / "bc.pt").read_bytes(), b"clone")
            self.assertEqual(json.loads((dst / "branch.json").read_text())["decisions"], 22_509_000)


class PlanTests(unittest.TestCase):
    def names(self, j, arms=tuple(b.ARMS)):
        return [b.report_name(j, t) for t in b.plan(j, list(arms))]

    def test_mark_zero_reads_e11s_soup(self):
        self.assertEqual(self.names(0), ["m00-770000000-base-vs-magiclp", "m00-780000000-base-vs-magiclp",
                                         "m00-770000000-base-vs-deep"])

    def test_a_mark_reads_every_arm_and_each_treatment_against_control(self):
        names = self.names(3)
        self.assertEqual(len(names), 4 * 3 + 3 * 2)
        self.assertEqual(len(set(names)), len(names))
        self.assertIn("m03-780000000-gap-vs-control", names)
        self.assertNotIn("m03-770000000-control-vs-control", names)
        self.assertFalse([n for n in names if "810000000" in n or "-vs-base" in n])

    def test_the_last_mark_adds_the_fresh_seeds_and_the_training_length_read(self):
        names = self.names(b.MARKS)
        self.assertEqual(len(names), 18 + (4 * 4 + 3 * 2) + 2)
        self.assertEqual(len(set(names)), len(names))
        for name in ("m10-810000000-control-vs-base", "m10-820000000-lrdown-vs-control",
                     "m10-820000000-fullbatch-vs-deep", "m10-810000000-gap-vs-magiclp"):
            self.assertIn(name, names)

    def test_a_dead_control_drops_the_comparisons_against_it(self):
        names = self.names(b.MARKS, ("lrdown", "gap"))
        self.assertFalse([n for n in names if "control" in n])
        self.assertIn("m10-810000000-gap-vs-magiclp", names)


class VerdictTests(unittest.TestCase):
    def test_wins_needs_two_standard_errors_and_both_seeds(self):
        self.assertTrue(b.wins([row(0.52), row(0.515)])["wins"])
        self.assertFalse(b.wins([row(0.505), row(0.508)])["wins"])  # 0.5065 - 2 * 0.0042 < 0.5
        self.assertFalse(b.wins([row(0.56), row(0.499)])["wins"])  # one seed at or below 0.5
        self.assertIsNone(b.wins([]))

    def test_block_stats_takes_the_updates_inside_the_mark(self):
        rows = [{"recorded": 10, "lr": 1.0, "kl": 0.1}, {"recorded": 10, "lr": 2.0, "kl": float("nan")},
                {"recorded": 10, "lr": 4.0, "gap_share": 0.5}, {"recorded": 10, "lr": 9.0}]
        got = b.block_stats(rows, 10, 30)
        self.assertEqual(got["updates"], 2)
        self.assertEqual(got["lr"], 3.0)
        self.assertEqual(got["gap_share"], 0.5)
        self.assertNotIn("kl", got)

    def test_result_reports_marks_failures_and_verdicts(self):
        p = lambda s: {"score": s, "se": 0.004, "reports": 2}  # noqa: E731
        last = {"decisions_per_seed": b.budget(b.MARKS), "control_vs_magiclp": p(0.52), "gap_vs_magiclp": p(0.54),
                "gap_vs_control": p(0.53), "control_vs_deep": p(0.70), "fresh_gap_vs_magiclp": p(0.535),
                "fresh_gap_vs_deep": p(0.71)}
        summary = {"marks": {"k00": {"decisions_per_seed": b.budget(0), "base_vs_magiclp": p(0.47), "base_vs_deep": p(0.69)},
                             b.tag(b.MARKS): last},
                   "training": {}, "failed": {"lrdown": {"mark": 2, "reasons": ["kl_spike"]}}, "reports": {},
                   "verdicts": {"longer_training": {**p(0.505), "seeds": [0.51, 0.50], "wins": False},
                                "gap": {**p(0.53), "seeds": [0.53, 0.53], "wins": True}}}
        with tempfile.TemporaryDirectory() as tmp:
            b.write_result(Path(tmp), summary)
            text = (Path(tmp) / "RESULT.md").read_text(encoding="utf-8")
        self.assertIn("| 0 | 22,500,000 | 0.470 ± 0.004 |", text)
        self.assertIn("gap against control: 0.530 ± 0.004 (seeds 0.530 / 0.530): wins.", text)
        self.assertIn("does longer training pay?): 0.505 ± 0.004 (seeds 0.510 / 0.500): does not win.", text)
        self.assertIn("kl_spike", text)
        self.assertIn("- gap: vs MagicLP 0.535 ± 0.004, vs Deep v20 0.710 ± 0.004.", text)


if __name__ == "__main__":
    unittest.main()
