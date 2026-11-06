"""Receipt and scheduling checks for the Windows attention driver."""
import json
from pathlib import Path
import tempfile
import unittest

from attention import ARMS, digest, schedule, verified_attempt, write_json


class AttentionDriverTests(unittest.TestCase):
    def test_narrow_control_changes_only_attention(self):
        a, b = dict(ARMS["a1"]), dict(ARMS["n64"])
        self.assertEqual(a.pop("attn"), 1)
        self.assertEqual(b.pop("attn"), 0)
        self.assertEqual(a, b)
        self.assertEqual(schedule(), [("a1", 24), ("n64", 24), ("a1", 41), ("n64", 41), ("w4", 41)])

    def test_success_requires_complete_metrics_and_unchanged_artifacts(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            attempt = root / "attempt-001"
            attempt.mkdir()
            self.assertIsNone(verified_attempt(root, 6))
            (attempt / "bc.pt").write_bytes(b"checkpoint")
            metrics = attempt / "bc.jsonl"
            metrics.write_text("\n".join(json.dumps({"epoch": i}) for i in range(1, 7)))
            write_json(root / "trained.json", {"attempt": attempt.name,
                "hashes": {p.name: digest(p) for p in (metrics, attempt / "bc.pt")}})
            self.assertEqual(verified_attempt(root, 6), attempt)
            (attempt / "bc.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                verified_attempt(root, 6)


if __name__ == "__main__":
    unittest.main()
