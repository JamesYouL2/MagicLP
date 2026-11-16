"""Merged checkpoint/export contracts; synthetic batches, no actor or training campaign."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import average
import train
from aux_heads import AuxHeads
from compatibility import require_checkpoint
from net import MlpNet
from test_ref_aux import ENC, make_batch


class TrainingCompatibility(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.enc = {**ENC, "encoding": "mlp-enc-v2"}
        torch.manual_seed(42)
        model = MlpNet(self.enc, emb=4, obj=8, trunk=16, head=8)
        self.initial = {"net": model.state_dict(), "sizes": model.sizes, "encoder": self.enc}
        self.init = self.root / "init.pt"
        torch.save(self.initial, self.init)
        self.work = self.root / "run"
        self.batch = make_batch([[0, 1] * 6, [1, 0] * 6], masks=[3, 3])
        self.selfplays = 0

    def actor(self, args, mode, *options, **kwargs):
        if mode == "encoder":
            return {"encoder": self.enc, "pack_checksum": "synthetic-compatibility-test"}
        self.assertEqual(mode, "selfplay")
        self.selfplays += 1
        weights = Path(options[options.index("--net") + 1])
        header, tensors = average.read_weights(weights)
        self.assertEqual(header[:9], b"MLPW3\x02\x00\x00\x00")
        self.assertFalse(any(name.startswith(("kind", "hand")) for name, _ in tensors))
        # Only actor IO is substituted. The actual learner, optimizer, checkpoint
        # save/resume, reference refresh, auxiliary heads and exports execute.
        Path(options[options.index("--out") + 1] + ".bin").write_bytes(b"synthetic batch")
        return {"wall_s": 0.0, "totals": {"decisions": 24, "games": 2, "forced": 0,
                                          "invalid": 0, "errors": 0, "internal": 0}}

    def run_train(self, iters):
        argv = ["train.py", "--actor", "unused", "--pack", "unused", "--decks", "unused",
                "--eval-decks", "unused", "--work", str(self.work), "--init", str(self.init),
                "--iters", str(iters), "--games", "2", "--threads", "1", "--workers", "1",
                "--snapshot-every", "1", "--rate-vs", "", "--eta", "0.1", "--ref-refresh", "1",
                "--aux-kind", "0.1", "--aux-hand", "0.1", "--aux-card", "0.1", "--epochs", "1"]
        with patch.object(sys, "argv", argv), patch.object(train, "actor", self.actor), \
             patch.object(train, "read", return_value=self.batch), \
             patch.object(train, "probe", return_value={"vs_random": 0.5}):
            return train.main()

    def test_aux_reference_checkpoint_round_trip_resume_and_swa_keep_current_identity(self):
        self.assertEqual(self.run_train(1), 0)
        checkpoint = torch.load(self.work / "ckpt.pt", map_location="cpu", weights_only=True)
        self.assertIs(require_checkpoint(checkpoint, self.enc), checkpoint)
        self.assertTrue({"net", "opt", "sizes", "encoder", "ref", "aux"} <= checkpoint.keys())
        model = MlpNet(self.enc, **checkpoint["sizes"])
        model.load_state_dict(checkpoint["net"])
        ref = MlpNet(self.enc, **checkpoint["sizes"])
        ref.load_state_dict(checkpoint["ref"])
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, ref.state_dict()[name], rtol=0, atol=0)
        heads = AuxHeads(16, 8, self.enc["n_kinds"], self.enc["vocab"], cards=True)
        heads.load_state_dict(checkpoint["aux"])
        self.assertGreater(len(checkpoint["opt"]["param_groups"][0]["params"]), len(list(model.parameters())))
        self.assertEqual(self.run_train(2), 0)
        self.assertEqual(self.selfplays, 2)
        rows = [json.loads(row) for row in (self.work / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([row["iteration"] for row in rows], [0, 1])
        self.assertTrue(all(row["ref_refreshed"] and row["aux_labeled_share"] > 0 for row in rows))
        self.assertTrue(all(row["aux_card_ce"] > 0 and row["aux_target_ce"] > 0 for row in rows))
        state = json.loads((self.work / "state.json").read_text())
        self.assertEqual(state["encoder"], self.enc["encoding"])
        self.assertIn("health", state)
        header, mean = average.average(sorted((self.work / "pool").glob("snap-*.bin")))
        out = self.root / "swa.bin"
        average.write_weights(out, header, mean)
        self.assertEqual(average.read_weights(out)[0][:9], b"MLPW3\x02\x00\x00\x00")
        self.assertEqual(torch.load(self.work / "ckpt.pt", weights_only=True)["encoder"], self.enc)

    def test_shape_identical_old_or_unbound_init_is_refused_before_collection(self):
        for encoder in (None, {**self.enc, "encoding": "mlp-enc-v1"}):
            old = {key: value for key, value in self.initial.items() if key != "encoder"}
            if encoder is not None:
                old["encoder"] = encoder
            torch.save(old, self.init)
            with self.assertRaisesRegex(ValueError, "checkpoint encoder identity mismatch"):
                self.run_train(1)
            self.assertEqual(self.selfplays, 0)
            self.assertFalse((self.work / "latest.bin").exists())

    def test_shape_identical_old_or_unbound_aux_resume_is_atomic(self):
        self.run_train(1)
        path = self.work / "ckpt.pt"
        checkpoint = torch.load(path, weights_only=True)
        for encoder in (None, {**self.enc, "encoding": "mlp-enc-v1"}):
            old = {key: value for key, value in checkpoint.items() if key != "encoder"}
            if encoder is not None:
                old["encoder"] = encoder
            torch.save(old, path)
            before = {str(p.relative_to(self.work)): p.read_bytes() for p in self.work.rglob("*") if p.is_file()}
            with self.assertRaisesRegex(ValueError, "checkpoint encoder identity mismatch"):
                self.run_train(2)
            after = {str(p.relative_to(self.work)): p.read_bytes() for p in self.work.rglob("*") if p.is_file()}
            self.assertEqual(after, before)
            self.assertEqual(self.selfplays, 1)


if __name__ == "__main__":
    unittest.main()
