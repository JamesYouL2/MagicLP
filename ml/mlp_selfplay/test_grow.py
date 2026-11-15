"""`grow.py`: a grown net gives the old net's value and logits, and new units start unread."""

from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grow  # noqa: E402
from net import MlpNet, sizes  # noqa: E402

ENC = {"vocab": 9, "f_obj": 6, "n_groups": 3, "f_global": 4, "n_kinds": 5, "f_arg": 2,
       "obj_scale": [1.0] * 6, "global_scale": [1.0] * 4, "arg_scale": [1.0] * 2, "encoding": "mlp-enc-v3"}
OLD = sizes(emb=4, obj=8, trunk=16, head=8)


def batch(decisions: int = 7, objects: int = 40, actions: int = 30) -> dict:
    """Random inputs in the shapes `net.tensors` produces."""
    g = torch.Generator().manual_seed(11)
    rand = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    ints = lambda high, *shape: torch.randint(0, high, shape, generator=g)  # noqa: E731
    refs = ints(objects, actions, 3)
    refs[ints(2, actions, 3) == 0] = -1
    return {"glob": rand(decisions, ENC["f_global"]), "obj_vocab": ints(ENC["vocab"], objects),
            "obj_group": ints(ENC["n_groups"], objects), "obj_feat": rand(objects, ENC["f_obj"]),
            "obj_dec": torch.sort(ints(decisions, objects)).values, "act_dec": torch.sort(ints(decisions, actions)).values,
            "act_kind": ints(ENC["n_kinds"], actions), "act_card": ints(ENC["vocab"], actions), "act_refs": refs,
            "act_role": ints(2, actions, 3), "act_args": rand(actions, ENC["f_arg"])}


class GrowTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.old = MlpNet(ENC, **OLD)
        with torch.no_grad():  # a trained net: outputs far from the near-zero initial ones
            self.old.a_out.weight.mul_(100.0)
            self.old.v2.weight.mul_(100.0)
        self.inputs = batch()

    def grown(self, **changes) -> MlpNet:
        new = {**OLD, **changes}
        net = MlpNet(ENC, **new)
        net.load_state_dict(grow.grow(self.old.state_dict(), ENC, OLD, new, seed=5))
        return net

    def same(self, net: MlpNet) -> None:
        with torch.no_grad():
            value, logits = self.old(self.inputs)
            new_value, new_logits = net(self.inputs)
        self.assertGreater(float(logits.std()), 0.01)
        self.assertTrue(torch.allclose(value, new_value, atol=1e-6))
        self.assertTrue(torch.allclose(logits, new_logits, atol=1e-5))

    def test_each_width_alone_and_all_together_keep_the_function(self):
        for changes in ({"emb": 7}, {"obj": 20}, {"trunk": 40}, {"head": 24}, {"depth": 4},
                        {"emb": 6, "obj": 16, "trunk": 32, "head": 16, "depth": 3}):
            with self.subTest(changes):
                self.same(self.grown(**changes))

    def test_same_sizes_return_the_old_weights(self):
        state = grow.grow(self.old.state_dict(), ENC, OLD, OLD, seed=5)
        for name, value in self.old.state_dict().items():
            self.assertTrue(torch.equal(value, state[name]), name)

    def test_new_units_get_gradient_on_the_first_step(self):
        net = self.grown(obj=16, trunk=32, head=16)
        _, logits = net(self.inputs)
        logits.square().sum().backward()
        self.assertGreater(float(net.a_out.weight.grad[:, OLD["head"]:].abs().sum()), 0.0)
        self.assertGreater(float(net.tr2.weight.grad[:OLD["trunk"], OLD["trunk"]:].abs().sum()), 0.0)

    def test_the_same_seed_gives_the_same_net_and_another_seed_does_not(self):
        new = {**OLD, "trunk": 32}
        first = grow.grow(self.old.state_dict(), ENC, OLD, new, seed=5)
        again = grow.grow(self.old.state_dict(), ENC, OLD, new, seed=5)
        other = grow.grow(self.old.state_dict(), ENC, OLD, new, seed=6)
        self.assertTrue(all(torch.equal(first[n], again[n]) for n in first))
        self.assertFalse(torch.equal(first["tr1.weight"], other["tr1.weight"]))

    def test_refuses_shrinking_and_attention(self):
        with self.assertRaises(ValueError):
            grow.grow(self.old.state_dict(), ENC, OLD, {**OLD, "trunk": 8}, seed=5)
        with self.assertRaises(ValueError):
            grow.grow(self.old.state_dict(), ENC, OLD, {**OLD, "attn": 1}, seed=5)


if __name__ == "__main__":
    unittest.main()
