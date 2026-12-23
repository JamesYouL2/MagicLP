"""The learner's shortcuts give the same inputs, outputs and gradients as the plain way."""

import numpy as np
import torch

from net import distinct_objects, part_tensors, row_ranges, tensors
from shard import subset
from test_ref_aux import make_batch, net


def batch():
    b = make_batch([[0, 1, 0, 1, 0], [1, 0, 1], [0, 1, 1, 0]], masks=[3, 3, 3])
    b.obj["feat"] = b.obj["feat"] // 2  # fewer distinct rows, so some repeat
    b.act["refs"][:, 1] = np.where(np.arange(len(b.act)) % 3 == 0, 2, -1)
    b.act["role"][:, 1] = 1
    return b


def plain(b):
    """`tensors` with every object row spelled out."""
    t = tensors(b)
    row = t.pop("obj_row")
    return {**t, "obj_vocab": t["obj_vocab"][row], "obj_feat": t["obj_feat"][row]}


def outputs(t):
    model = net()
    value, logits = model(t)
    (value.square().sum() + logits.sin().sum()).backward()
    return [value, logits, *(p.grad for p in model.parameters())]


def close(a, b):
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)


def test_distinct_rows_rebuild_the_objects():
    obj = batch().obj
    first, row = distinct_objects(obj)
    assert len(first) < len(obj)
    for k in ("vocab", "feat"):
        np.testing.assert_array_equal(obj[k][first][row], obj[k])
    assert [len(x) for x in distinct_objects(obj[:0])] == [0, 0]


def test_a_shared_hash_does_not_merge_rows(monkeypatch):
    obj = np.zeros(3, np.dtype([("vocab", "<i4"), ("group", "u1"), ("feat", "i1", (12,))]))
    obj["feat"][0, 0] = obj["feat"][1, 8] = 1  # the same byte of the row's two words, so their plain sums agree

    class Zero:
        def integers(self, low, high, size, dtype):
            return np.zeros(size, dtype)  # every multiplier becomes 1

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Zero())
    first, row = distinct_objects(obj)
    assert len(first) == 3
    np.testing.assert_array_equal(obj["feat"][first][row], obj["feat"])


def test_encoding_distinct_rows_once_changes_nothing():
    b = batch()
    close(outputs(tensors(b)), outputs(plain(b)))


def test_a_part_cut_from_the_whole_is_the_subset():
    b = batch()
    idx = np.array([0, 2, 5, 6, 11])
    cut, whole = part_tensors(tensors(b), row_ranges(b), torch.as_tensor(idx)), tensors(subset(b, idx))
    for k in ("glob", "obj_dec", "obj_group", "act_dec", "act_kind", "act_card", "act_refs", "act_role", "act_args"):
        assert torch.equal(cut[k], whole[k]), k
    for k in ("obj_vocab", "obj_feat"):
        assert torch.equal(cut[k][cut["obj_row"]], whole[k][whole["obj_row"]]), k
    close(outputs(cut), outputs(whole))
