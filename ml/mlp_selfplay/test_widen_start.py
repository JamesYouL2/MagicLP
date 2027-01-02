"""A v3 or v4 checkpoint started on the v5 encoder plays exactly as it did, whatever the new columns hold."""
import copy
import tempfile
import unittest

import numpy as np
import torch

import average
from compatibility import V3_ARGS, V3_GLOBALS, V4_ARGS, hide, hide_weights, widen_start
from net import MlpNet, save_weights
from widen import widen_v5


def enc(f_arg, encoding):
    f_global = 7 if encoding == "mlp-enc-v5" else 4
    return {"vocab": 9, "f_obj": 3, "n_groups": 2, "f_global": f_global, "n_kinds": 5, "f_arg": f_arg, "max_refs": 2,
            "obj_scale": [1.0] * 3, "global_scale": [1.0, 0.5, *[0.2] * (f_global - 2)], "arg_scale": [1.0, 0.5, *[0.2] * (f_arg - 2)],
            "encoding": encoding}


class WidenStartTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.old = MlpNet(enc(2, "mlp-enc-v3"), emb=4, obj=8, trunk=16, head=8)
        self.ckpt = {"encoder": enc(2, "mlp-enc-v3"), "net": self.old.state_dict(), "sizes": {"emb": 4}}

    def test_new_columns_are_ignored(self):
        got = widen_start(self.ckpt, enc(5, "mlp-enc-v5"))
        self.assertEqual(got["encoder"]["f_arg"], 5)
        new = MlpNet(enc(5, "mlp-enc-v5"), emb=4, obj=8, trunk=16, head=8)
        new.load_state_dict(got["net"])
        t = {"glob": torch.randn(1, 4), "obj_row": torch.arange(3), "obj_vocab": torch.tensor([1, 2, 0]),
             "obj_group": torch.tensor([0, 1, 1]), "obj_feat": torch.randn(3, 3), "obj_dec": torch.zeros(3, dtype=torch.int64),
             "act_dec": torch.zeros(2, dtype=torch.int64), "act_kind": torch.tensor([1, 3]), "act_card": torch.tensor([0, 2]),
             "act_refs": torch.tensor([[0, 1], [2, -1]]), "act_role": torch.tensor([[0, 1], [0, 0]])}
        args = torch.randn(2, 2)
        wide = torch.cat([args, torch.randn(2, 3)], dim=1)
        more = torch.cat([t["glob"], torch.randn(1, 3)], dim=1)
        with torch.no_grad():
            a, b = self.old({**t, "act_args": args}), new({**t, "glob": more, "act_args": wide})
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    def test_the_whole_run_state_is_widened(self):
        opt = torch.optim.Adam(self.old.parameters(), lr=0.1)
        sum(p.sum() for p in self.old.parameters()).backward()
        opt.step()
        columns = {"a_args.weight": [[0.5, 1.0, -1.0]] * 8, "tr1.weight": [[2.0, 0.0, -0.5]] * 16}
        ckpt = {**self.ckpt, "ref": self.old.state_dict(), "opt": opt.state_dict()}
        got = widen_start(ckpt, enc(5, "mlp-enc-v5"), columns)
        new = MlpNet(enc(5, "mlp-enc-v5"), emb=4, obj=8, trunk=16, head=8)
        new.load_state_dict(got["ref"])
        self.assertEqual(new.a_args.weight[:, 2:].tolist(), columns["a_args.weight"])
        self.assertEqual(new.tr1.weight[:, -3:].tolist(), columns["tr1.weight"])
        new_opt = torch.optim.Adam(new.parameters(), lr=0.1)
        new_opt.load_state_dict(got["opt"])
        for p in new.parameters():
            self.assertEqual(new_opt.state[p]["exp_avg"].shape, p.shape)
        sum(p.sum() for p in new.parameters()).backward()
        new_opt.step()
        for wrong in ({**columns, "tr1.weight": [[0.5]] * 16}, {"a_args.weight": columns["a_args.weight"]}):
            with self.assertRaises(ValueError):
                widen_start(ckpt, enc(5, "mlp-enc-v5"), wrong)

    def test_each_hidden_group_is_zero_and_the_rest_stays(self):
        class B:
            def __init__(self):
                self.act = np.ones(3, dtype=[("args", "<i2", (V4_ARGS + 12,))])
                self.dec = np.ones(2, dtype=[("glob", "<i2", (V3_GLOBALS + 34,))])
        wide = MlpNet({**enc(V4_ARGS + 12, "mlp-enc-v5"), "f_global": V3_GLOBALS + 34, "global_scale": [1.0] * (V3_GLOBALS + 34)},
                      emb=4, obj=8, trunk=16, head=8)
        for what, args, globals_ in ((["blocks"], range(V3_ARGS, V4_ARGS), []), (["mana"], range(V4_ARGS, V4_ARGS + 12), range(V3_GLOBALS, V3_GLOBALS + 34)),
                                     ([], [], []), (["blocks", "mana"], range(V3_ARGS, V4_ARGS + 12), range(V3_GLOBALS, V3_GLOBALS + 34))):
            batch, net = hide(B(), what), copy.deepcopy(wide)
            hide_weights(net, what)
            self.assertEqual(np.flatnonzero((batch.act["args"] == 0).all(0)).tolist(), list(args))
            self.assertEqual(np.flatnonzero((batch.dec["glob"] == 0).all(0)).tolist(), list(globals_))
            self.assertEqual((net.a_args.weight == 0).all(0).nonzero()[:, 0].tolist(), list(args))
            first = net.tr1.weight.shape[1] - V3_GLOBALS - 34
            self.assertEqual((net.tr1.weight == 0).all(0).nonzero()[:, 0].tolist(), [first + g for g in globals_])

    def test_v5_files_average_and_do_not_mix_with_v3(self):
        with tempfile.TemporaryDirectory() as d:
            new = MlpNet(enc(5, "mlp-enc-v5"), emb=4, obj=8, trunk=16, head=8)
            new.load_state_dict(widen_start(self.ckpt, enc(5, "mlp-enc-v5"), {"a_args.weight": [[1.0] * 3] * 8, "tr1.weight": [[1.0] * 3] * 16})["net"])
            save_weights(new, f"{d}/new.bin")
            save_weights(self.old, f"{d}/old.bin")
            weight = dict(average.average([f"{d}/new.bin"] * 2)[1])["a_args.weight"]
            self.assertEqual(weight[:, 2:].tolist(), [[1.0] * 3] * 8)
            with self.assertRaises(ValueError):
                average.average([f"{d}/new.bin", f"{d}/old.bin"])
            average.write_weights(f"{d}/wide.bin", *widen_v5(*average.read_weights(f"{d}/old.bin"), {"a_args.weight": 3, "tr1.weight": 3}))
            want = MlpNet(enc(5, "mlp-enc-v5"), emb=4, obj=8, trunk=16, head=8)
            want.load_state_dict(widen_start(self.ckpt, enc(5, "mlp-enc-v5"))["net"])
            save_weights(want, f"{d}/want.bin")
            with open(f"{d}/wide.bin", "rb") as a, open(f"{d}/want.bin", "rb") as b:
                self.assertEqual(a.read(), b.read())
            with self.assertRaises(ValueError):
                widen_v5(*average.read_weights(f"{d}/new.bin"), {"a_args.weight": 3})

    def test_other_mismatches_are_refused(self):
        with self.assertRaises(ValueError):
            widen_start(self.ckpt, {**enc(5, "mlp-enc-v5"), "f_obj": 4})
        with self.assertRaises(ValueError):
            widen_start({**self.ckpt, "encoder": enc(2, "mlp-enc-v2")}, enc(5, "mlp-enc-v5"))


if __name__ == "__main__":
    unittest.main()
