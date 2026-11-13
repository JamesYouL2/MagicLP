"""`widen.py`: a v2 weight file padded to v3 computes the same thing and ignores the new columns."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import average  # noqa: E402
import widen  # noqa: E402
from net import MlpNet, save_weights  # noqa: E402


def enc(f_obj: int, encoding: str) -> dict:
    return {"vocab": 9, "f_obj": f_obj, "n_groups": 2, "f_global": 4, "n_kinds": 5, "f_arg": 2,
            "obj_scale": [1.0] * f_obj, "global_scale": [1.0] * 4, "arg_scale": [1.0] * 2, "encoding": encoding}


class WidenTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        torch.manual_seed(3)
        self.old = MlpNet(enc(widen.V2_OBJ, "mlp-enc-v2"), emb=4, obj=8, trunk=16, head=8)
        self.path = str(Path(self.dir.name) / "old.bin")
        save_weights(self.old, self.path)

    def test_same_object_layer_output_and_new_columns_ignored(self):
        header, tensors = widen.widen(*average.read_weights(self.path))
        self.assertEqual(header[5:9], (3).to_bytes(4, "little"))
        new = MlpNet(enc(widen.V3_OBJ, "mlp-enc-v3"), emb=4, obj=8, trunk=16, head=8)
        new.load_state_dict({name: torch.from_numpy(array) for name, array in tensors})
        x = torch.randn(5, 4 + widen.V2_OBJ)
        extra = torch.randn(5, widen.V3_OBJ - widen.V2_OBJ)
        self.assertTrue(torch.equal(self.old.obj1(x), new.obj1(torch.cat([x, extra], dim=1))))
        for (name, array), (_, before) in zip(tensors, average.read_weights(self.path)[1]):
            if name != widen.LAYER:
                self.assertTrue((array == before).all(), name)

    def test_refuses_what_is_not_v2(self):
        header, tensors = average.read_weights(self.path)
        widened = widen.widen(header, tensors)
        with self.assertRaises(ValueError):
            widen.widen(*widened)
        with self.assertRaises(ValueError):
            widen.widen(header, [(n, a[:, :-1] if n == widen.LAYER else a) for n, a in tensors])


if __name__ == "__main__":
    unittest.main()
