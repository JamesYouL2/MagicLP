"""A v3 checkpoint started on the v4 encoder plays exactly as it did, whatever the new columns hold."""
import unittest

import torch

from compatibility import widen_start
from net import MlpNet


def enc(f_arg, encoding):
    return {"vocab": 9, "f_obj": 3, "n_groups": 2, "f_global": 4, "n_kinds": 5, "f_arg": f_arg, "max_refs": 2,
            "obj_scale": [1.0] * 3, "global_scale": [1.0] * 4, "arg_scale": [1.0, 0.5, *[0.2] * (f_arg - 2)],
            "encoding": encoding}


class WidenStartTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.old = MlpNet(enc(2, "mlp-enc-v3"), emb=4, obj=8, trunk=16, head=8)
        self.ckpt = {"encoder": enc(2, "mlp-enc-v3"), "net": self.old.state_dict(), "sizes": {"emb": 4}}

    def test_new_columns_are_ignored(self):
        got = widen_start(self.ckpt, enc(5, "mlp-enc-v4"))
        self.assertEqual(got["encoder"]["f_arg"], 5)
        new = MlpNet(enc(5, "mlp-enc-v4"), emb=4, obj=8, trunk=16, head=8)
        new.load_state_dict(got["net"])
        t = {"glob": torch.randn(1, 4), "obj_row": torch.arange(3), "obj_vocab": torch.tensor([1, 2, 0]),
             "obj_group": torch.tensor([0, 1, 1]), "obj_feat": torch.randn(3, 3), "obj_dec": torch.zeros(3, dtype=torch.int64),
             "act_dec": torch.zeros(2, dtype=torch.int64), "act_kind": torch.tensor([1, 3]), "act_card": torch.tensor([0, 2]),
             "act_refs": torch.tensor([[0, 1], [2, -1]]), "act_role": torch.tensor([[0, 1], [0, 0]])}
        args = torch.randn(2, 2)
        wide = torch.cat([args, torch.randn(2, 3)], dim=1)
        with torch.no_grad():
            a, b = self.old({**t, "act_args": args}), new({**t, "act_args": wide})
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    def test_other_mismatches_are_refused(self):
        with self.assertRaises(ValueError):
            widen_start(self.ckpt, {**enc(5, "mlp-enc-v4"), "f_obj": 4})
        with self.assertRaises(ValueError):
            widen_start({**self.ckpt, "encoder": enc(2, "mlp-enc-v2")}, enc(5, "mlp-enc-v4"))


if __name__ == "__main__":
    unittest.main()
