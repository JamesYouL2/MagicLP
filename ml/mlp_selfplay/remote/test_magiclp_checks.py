"""Standard-library checks for the E12 driver's pure helpers."""
import json
from pathlib import Path
import tempfile
import unittest

import magiclp_checks as c


class TeacherStopTests(unittest.TestCase):
    def test_never_before_the_minimum_mark(self):
        self.assertFalse(c.teacher_stop([0.701, 0.60, 0.60, 0.60]))

    def test_stops_when_no_recent_mark_beats_magiclp_by_the_gain(self):
        self.assertTrue(c.teacher_stop([0.701, 0.70, 0.705, 0.71, 0.69]))

    def test_continues_while_a_recent_mark_clears_the_gain(self):
        self.assertFalse(c.teacher_stop([0.701, 0.70, 0.705, 0.712, 0.69]))

    def test_later_marks_compare_against_the_best_earlier_mark(self):
        scores = [0.701, 0.73, 0.72, 0.72, 0.72, 0.735, 0.739, 0.70, 0.70]
        self.assertTrue(c.teacher_stop(scores))  # 0.739 < 0.73 + 0.01
        self.assertFalse(c.teacher_stop(scores[:-1] + [0.741]))


class ReadingTests(unittest.TestCase):
    def test_exploit_reading_uses_the_fixed_thresholds(self):
        self.assertEqual(c.exploit_reading([]), "no marks")
        self.assertEqual(c.exploit_reading([0.52, 0.55]), "no cheap exploit found")
        self.assertEqual(c.exploit_reading([0.52, 0.57]), "weak evidence")
        self.assertEqual(c.exploit_reading([0.52, 0.60, 0.58]), "exploitable")

    def test_verdict_needs_two_combined_standard_errors(self):
        old = {"score": 0.70, "se": 0.006}
        self.assertTrue(c.verdict({"score": 0.718, "se": 0.006}, old)["beats_magiclp"])
        no = c.verdict({"score": 0.715, "se": 0.006}, old)
        self.assertFalse(no["beats_magiclp"])
        self.assertAlmostEqual(no["se"], 0.006 * 2 ** 0.5)


class PastNetTests(unittest.TestCase):
    def test_clone_resolves_to_the_picked_round_and_others_to_nets(self):
        with tempfile.TemporaryDirectory() as tmp:
            e11 = Path(tmp)
            (e11 / "summary.json").write_text(json.dumps({"clone": {"picked": "r1"}}))
            self.assertEqual(c.past_net("clone", e11), e11 / "clone" / "r1" / "bc-ep6.bin")
            self.assertEqual(c.past_net("L-k03", e11), e11 / "nets" / "L-k03.bin")


class WriteResultTests(unittest.TestCase):
    def test_result_renders_every_phase(self):
        report = lambda b, s, x: {"a": "mlp:m", "b": b, "seed": s, "score": x, "paired_se": 0.01}  # noqa: E731
        pooled = {"score": 0.6, "se": 0.007, "reports": 2}
        row = lambda opp, other: {"decisions_per_seed": 2_500_000, "net": "n", f"vs_{opp}": pooled,  # noqa: E731
                                  f"S31_vs_{opp}": 0.61, f"S47_vs_{opp}": 0.59, f"vs_{other}": 0.66}
        summary = {"robust": {"magiclp_fresh_vs_deep": pooled}, "errors": {"robust-racing-exploiter-v1-770000000": "actor exit 1"},
                   "reports": {"robust-deep-format-v18-770000000": report("deep-format-v18", 770000000, 0.72)},
                   "exploit": {"k01": row("magiclp", "deep")}, "teacher": {"k01": row("deep", "magiclp")},
                   "exploit_reading": "exploitable", "failed": {},
                   "teacher_stopped": {"mark": 4, "reason": "plateau", "scores": []},
                   "teacher_picked": {"mark": 1, "fresh_vs_deep": pooled,
                                      "verdict": c.verdict(pooled, {"score": 0.7, "se": 0.006})}}
        with tempfile.TemporaryDirectory() as tmp:
            c.write_result(Path(tmp), summary, {"score": 0.701, "se": 0.006})
            text = (Path(tmp) / "RESULT.md").read_text()
        self.assertIn("| deep-format-v18 | 770000000 | 0.720 ± 0.010 |", text)
        self.assertIn("not run: actor exit 1", text)
        self.assertIn("| 1 | 2,500,000 | 0.600 ± 0.007 | 0.610 / 0.590 | 0.660 |", text)
        self.assertIn("Exploiter reading (fixed before launch): exploitable.", text)
        self.assertIn("does not beat MagicLP.", text)


if __name__ == "__main__":
    unittest.main()
