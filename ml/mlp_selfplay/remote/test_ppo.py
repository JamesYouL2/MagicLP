"""Standard-library checks for safe decision accounting and snapshot selection."""
import json
from pathlib import Path
import tempfile
import unittest

import ppo


class ResumeTests(unittest.TestCase):
    def test_only_consistent_completed_updates_count(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            self.assertEqual(ppo.completed_metrics(work), [])
            (work / "state.json").write_text(json.dumps({"iteration": 2}))
            (work / "metrics.jsonl").write_text('\n'.join(json.dumps(r) for r in [
                {"iteration": 0, "recorded": 7000}, {"iteration": 1, "recorded": 8100}]))
            self.assertEqual(sum(r["recorded"] for r in ppo.completed_metrics(work)), 15100)
            with open(work / "metrics.jsonl", "a") as handle:
                handle.write('\n' + json.dumps({"iteration": 2, "recorded": 8000}))
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                ppo.completed_metrics(work)

    def test_late_block_excludes_same_update_and_orphan_future_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "pool").mkdir()
            (work / "state.json").write_text(json.dumps({"iteration": 125}))
            for iteration in (25, 50, 75, 100, 125, 150):
                (work / "pool" / f"snap-{iteration:06d}.bin").touch()
            self.assertEqual([p.name for p in ppo.late_snapshots(work, 4)],
                             ["snap-000050.bin", "snap-000075.bin", "snap-000100.bin", "final.bin"])
            self.assertEqual([p.name for p in ppo.late_snapshots(work, 1)], ["final.bin"])


class ReplayTests(unittest.TestCase):
    def fake(self, directory, invalid, fault="invalid"):
        calls = []

        def run(rest):
            calls.append(list(rest))
            n = invalid[len(calls) - 1]
            (Path(directory) / "shard-7.bin").write_bytes(b"x")
            (Path(directory) / "shard-7.json").write_text("{}")
            return {"totals": {"invalid": 0, "errors": 0, "internal": 0, fault: n}}
        return run, calls

    def test_rejected_selfplay_shard_is_kept_and_replayed_at_new_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            out, log = str(Path(directory) / "shard-7"), Path(directory) / "rejected.jsonl"
            run, calls = self.fake(directory, [1, 0])
            rest = ["--games", "100", "--first-id", "700", "--out", out]
            self.assertEqual(ppo.play_checked(run, "selfplay", rest, out, log)["totals"]["invalid"], 0)
            self.assertEqual([c[3] for c in calls], ["700", str(700 + ppo.REPLAY_ID_STRIDE)])
            self.assertTrue((Path(directory) / "shard-7-rejected-1.bin").exists())
            self.assertEqual(json.loads(log.read_text())["attempt"], 1)

    def test_internal_error_selfplay_shard_is_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            out, log = str(Path(directory) / "shard-7"), Path(directory) / "rejected.jsonl"
            run, calls = self.fake(directory, [1, 0], fault="internal")
            rest = ["--games", "100", "--first-id", "700", "--out", out]
            self.assertEqual(ppo.play_checked(run, "selfplay", rest, out, log)["totals"]["internal"], 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(json.loads(log.read_text())["internal"], 1)
            run, calls = self.fake(directory, [1], fault="errors")
            with self.assertRaisesRegex(RuntimeError, "correctness"):
                ppo.play_checked(run, "selfplay", ["--first-id", "0", "--out", out], out, log)
            self.assertEqual(len(calls), 1)

    def test_repeated_rejection_and_non_selfplay_invalid_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            out, log = str(Path(directory) / "shard-7"), Path(directory) / "rejected.jsonl"
            run, calls = self.fake(directory, [1] * ppo.REPLAYS)
            with self.assertRaisesRegex(RuntimeError, "correctness"):
                ppo.play_checked(run, "selfplay", ["--first-id", "0", "--out", out], out, log)
            self.assertEqual(len(calls), ppo.REPLAYS)
            run, calls = self.fake(directory, [1])
            with self.assertRaisesRegex(RuntimeError, "correctness"):
                ppo.play_checked(run, "eval", ["--out", out], out, log)
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
