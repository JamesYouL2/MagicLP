"""Driver resumption checks; no GPU, torch, or game execution required."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import plain


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_collection_skips_completed_shard_and_retries_partial(self):
        (self.root / "imit-000.json").write_text(json.dumps({
            "mode": "imitate", "teacher": "deep-format-v18", "student": None}))
        (self.root / "imit-000.bin").write_bytes(b"complete")
        (self.root / "imit-001.bin").write_bytes(b"partial")

        def actor(command, *_):
            out = Path(command[command.index("--out") + 1])
            out.with_suffix(".bin").write_bytes(b"complete")
            out.with_suffix(".json").write_text("{}")

        with patch.object(plain, "invoke", side_effect=actor) as invoke, patch.object(
                plain.shutil, "disk_usage", return_value=type("Disk", (), {"free": 100 * 1024**3})()):
            plain.collect(self.root, self.root, self.root, self.root, self.root,
                          1000, 8, self.root / "collect.log")
        self.assertEqual(invoke.call_count, 1)
        command = invoke.call_args.args[0]
        self.assertEqual(command[command.index("--first-id") + 1], "500")

    def test_failed_training_restarts_in_fresh_attempt_then_skips_success(self):
        # Parameter order: py/repo/actor/pack/decks/features/top/games/seed/workers/threads.
        args = [self.root] * 7 + [400000, 2, 8, 3]
        with patch.object(plain, "invoke", side_effect=subprocess.CalledProcessError(1, "bc")):
            with self.assertRaises(subprocess.CalledProcessError):
                plain.train(*args)

        def learner(command, *_):
            work = Path(command[command.index("--work") + 1])
            (work / "bc.jsonl").write_text("\n".join(json.dumps({"epoch": k}) for k in range(1, 7)))
            (work / "bc.pt").write_bytes(b"checkpoint")
            (work / "bc-ep6.bin").write_bytes(b"weights")
            self.assertEqual(command[command.index("--seed") + 1], "2")

        with patch.object(plain, "invoke", side_effect=learner) as invoke:
            attempt = plain.train(*args)
            self.assertEqual(attempt.name, "attempt-002")
            self.assertEqual(plain.train(*args), attempt)
            self.assertEqual(invoke.call_count, 1)
        (attempt / "bc-ep6.bin").write_bytes(b"modified")
        with self.assertRaises(ValueError):
            plain.train(*args)

    def test_evaluation_resumes_only_missing_verdicts(self):
        (self.root / "deep-format-v18-9001.json").write_text('{"score": 0.45, "paired_se": 0.008}')

        def actor(command, *_):
            Path(command[command.index("--out") + 1]).with_suffix(".json").write_text(
                '{"score": 0.46, "paired_se": 0.008}')

        with patch.object(plain, "invoke", side_effect=actor) as invoke:
            results = plain.evaluate(*([self.root] * 6), 8)
        self.assertEqual(invoke.call_count, 3)
        self.assertEqual(len(results), 4)
        self.assertEqual(results[0]["score"], 0.45)


if __name__ == "__main__":
    unittest.main()
