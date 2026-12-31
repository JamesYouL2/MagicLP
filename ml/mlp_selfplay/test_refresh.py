"""The win predictor's refresh: it learns the results, holds the play still and leaves the card embedding alone."""

import numpy as np
import torch

from learn import outcomes, segment_log_softmax
from net import tensors
from refresh import cut, refit, thin
from shard import subset
from test_ref_aux import make_batch, net


def games(n=200):
    b = make_batch([[0, 1, 0, 1, 0, 1]] * n, masks=[3] * n)
    b.dec["glob"][:, 0] = 4 * outcomes(b)  # the winner can be read off the inputs
    return b


def policy(model, b):
    with torch.no_grad():
        t = tensors(b)
        return segment_log_softmax(model(t)[1], t["act_dec"], len(b.dec)), t["act_dec"]


def test_thin_keeps_a_few_decisions_of_each_seat():
    b = make_batch([[0] * 7 + [1] * 2, [1] * 5, [0, 1]], masks=[3, 3, 3])
    t = thin(b, 3, np.random.default_rng(0))
    count = lambda x: {k: int(n) for k, n in zip(*np.unique(x.game * 2 + x.dec["seat"], return_counts=True))}  # noqa: E731
    assert count(t) == {k: min(n, 3) for k, n in count(b).items()} == {0: 3, 1: 2, 3: 3, 4: 1, 5: 1}
    assert len(t.obj) == t.dec["nobj"].sum() and len(t.act) == t.dec["nact"].sum()
    assert len(thin(b, 100, np.random.default_rng(0)).dec) == len(b.dec)


def test_cut_is_subset():
    b = make_batch([[0, 1, 0, 1, 0], [1, 0, 1], [0, 1, 1, 0]], masks=[3, 3, 3])
    for idx in ([0, 2, 5, 6, 11], [3], range(12)):
        x, y = cut(b, np.array(idx)), subset(b, np.array(idx))
        for k in ("game", "dec", "obj", "act", "obj_dec", "act_dec", "obj_offset"):
            np.testing.assert_array_equal(getattr(x, k), getattr(y, k), k)


def test_the_value_learns_the_results_and_the_play_stays():
    b, model = games(), net()
    old, seg = policy(model, b)
    cards = model.emb.weight.detach().clone()
    r = refit(model, b, lr=3e-3, epochs=10, minibatch=128)
    assert r["error_after"] < 0.5 * r["error_before"]
    assert (r["games"], r["decisions"], r["skipped"]) == (200, 180 * 6, 0) and r["steps"] == 10 * 9
    new, _ = policy(model, b)
    kl = float(torch.zeros(len(b.dec)).index_add(0, seg, old.exp() * (old - new)).mean())
    assert 0 <= kl < 0.01 and abs(kl - r["kl"]) < 0.005
    assert torch.equal(cards, model.emb.weight)
    assert all(p.requires_grad and p.grad is None for p in model.parameters())


def test_the_play_would_move_without_the_hold():
    """The hold is what keeps it still: the same fit with nothing to hold to drifts further."""
    b, held, free = games(), net(), net()
    old, seg = policy(held, b)
    refit(held, b, lr=3e-3, epochs=10, minibatch=128)
    opt = torch.optim.Adam([p for k, p in free.named_parameters() if not k.startswith("emb.")], lr=3e-3)
    t, y = tensors(b), torch.as_tensor(outcomes(b), dtype=torch.float32)
    for _ in range(90):
        opt.zero_grad()
        ((free(t)[0] - y) ** 2).mean().backward()
        opt.step()
    drift = lambda m: float(torch.zeros(len(b.dec)).index_add(0, seg, old.exp() * (old - policy(m, b)[0])).mean())  # noqa: E731
    assert drift(held) < 0.5 * drift(free)
