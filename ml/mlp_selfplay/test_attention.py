import struct
import tempfile
import unittest
from pathlib import Path

import torch

from net import MlpNet, save_weights


ENC = {"vocab": 9, "n_groups": 8, "f_obj": 72, "f_global": 66, "f_arg": 20,
       "n_kinds": 47, "obj_scale": [1.] * 72, "global_scale": [1.] * 66,
       "arg_scale": [1.] * 20}


def inputs(counts):
    counts = torch.tensor(counts)
    n = int(counts.sum())
    refs = torch.full((len(counts) * 2, 6), -1, dtype=torch.long)
    offset = 0
    for i, count in enumerate(counts):
        if count:
            refs[2 * i:2 * i + 2, 0] = offset
        offset += int(count)
    return {"obj_vocab": torch.arange(n) % 9, "obj_group": torch.arange(n) % 8,
            "obj_feat": torch.randn(n, 72), "obj_dec": torch.repeat_interleave(torch.arange(len(counts)), counts),
            "glob": torch.randn(len(counts), 66), "act_dec": torch.arange(len(counts)).repeat_interleave(2),
            "act_kind": torch.arange(len(counts) * 2) % 47,
            "act_card": torch.zeros(len(counts) * 2, dtype=torch.long), "act_refs": refs,
            "act_role": torch.zeros_like(refs), "act_args": torch.randn(len(counts) * 2, 20)}


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_padded_batch_matches_independent_decisions_including_empty(self):
        net = MlpNet(ENC, emb=4, obj=8, trunk=8, head=4, attn=2, heads=4).eval()
        t = inputs([0, 1, 17])
        with torch.no_grad():
            value, logits = net(t)
            for i in range(3):
                obj, act = t["obj_dec"] == i, t["act_dec"] == i
                part = {k: v[obj] if k.startswith("obj_") else v[act]
                        for k, v in t.items() if k != "glob"}
                part["glob"] = t["glob"][i:i + 1]
                part["obj_dec"] = torch.zeros(int(obj.sum()), dtype=torch.long)
                part["act_dec"] = torch.zeros(int(act.sum()), dtype=torch.long)
                part["act_refs"] = torch.where(part["act_refs"] >= 0,
                    part["act_refs"] - int((t["obj_dec"] < i).sum()), part["act_refs"])
                v, a = net(part)
                torch.testing.assert_close(v, value[i:i + 1], atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(a, logits[act], atol=1e-6, rtol=1e-5)

    def test_object_permutation_preserves_outputs_when_references_follow(self):
        net = MlpNet(ENC, emb=4, obj=8, trunk=8, head=4, attn=1).eval()
        t = inputs([17])
        with torch.no_grad():
            expected = net(t)
            order = torch.randperm(17)
            inverse = torch.argsort(order)
            shuffled = {k: v[order] if k.startswith("obj_") else v.clone() for k, v in t.items()}
            refs = shuffled["act_refs"]
            shuffled["act_refs"] = torch.where(refs >= 0, inverse[refs.clamp(min=0)], refs)
            actual = net(shuffled)
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, atol=1e-6, rtol=1e-5)

    def test_plain_header_unchanged_attention_records_heads(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "weights.bin"
            for blocks, heads in ((0, 4), (1, 2), (2, 4)):
                net = MlpNet(ENC, emb=4, obj=8, trunk=8, head=4, attn=blocks, heads=heads)
                save_weights(net, str(path))
                data = path.read_bytes()
                self.assertEqual(data[:5], b"MLPW2" if blocks else b"MLPW1")
                if blocks:
                    self.assertEqual(struct.unpack("<II", data[5:13]), (blocks, heads))
                else:
                    self.assertEqual(struct.unpack("<I", data[5:9])[0], len(net.state_dict()))


if __name__ == "__main__":
    unittest.main()
