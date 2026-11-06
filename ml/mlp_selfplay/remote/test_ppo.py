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


if __name__ == "__main__":
    unittest.main()
