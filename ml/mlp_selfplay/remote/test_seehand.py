"""seehand.py (E62): the widened net is the old one until it learns to read the hand, and the rule says what it should."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import average  # noqa: E402
import net as nets  # noqa: E402
import seeds  # noqa: E402
import seehand  # noqa: E402

PLAN, E60 = (json.loads((seeds.PLANS / f"{n}.json").read_text()) for n in ("e62", "e60"))
ENC = {"encoding": "mlp-enc-v3", "vocab": 9, "f_obj": 3, "f_global": 5, "f_arg": 2, "n_groups": 8, "n_kinds": 4, "max_refs": 2,
       "obj_scale": [1.0] * 3, "global_scale": [1.0] * 5, "arg_scale": [1.0] * 2}
SIZES = {"emb": 4, "obj": 6, "trunk": 16, "head": 8}


def inputs(hand: bool) -> dict:
    """Two decisions with three objects each, plus two cards in the opponent's hand if `hand`."""
    group = [0, 2, 7] + [8, 8] * hand
    n = 2 * len(group)
    gen = torch.Generator().manual_seed(1)
    cards = torch.tensor([1, 2, 3] + [4, 5] * hand).repeat(2)
    return {"glob": torch.rand(2, 5, generator=gen), "obj_vocab": cards, "obj_feat": torch.ones(n, 3),
            "obj_group": torch.tensor(group).repeat(2), "obj_dec": torch.arange(2).repeat_interleave(len(group)),
            "act_dec": torch.tensor([0, 0, 1]), "act_kind": torch.tensor([0, 1, 2]), "act_card": torch.tensor([0, 3, 0]),
            "act_refs": torch.tensor([[0, -1], [1, 2], [len(group), -1]]), "act_role": torch.tensor([[0, 0], [0, 1], [0, 0]]),
            "act_args": torch.zeros(3, 2)}


def start() -> dict:
    torch.manual_seed(0)
    net = nets.MlpNet(ENC, **SIZES)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(3):
        value, logits = net(inputs(False))
        opt.zero_grad()
        (value.sum() + logits.square().sum()).backward()
        opt.step()
    return {"net": net.state_dict(), "ref": net.state_dict(), "opt": opt.state_dict(), "sizes": net.sizes, "encoder": ENC}


def load(ckpt: dict) -> nets.MlpNet:
    net = nets.MlpNet(ckpt["encoder"], **ckpt["sizes"])
    net.load_state_dict(ckpt["net"])
    return net


def test_the_widened_net_plays_the_same_and_then_learns_to_read_the_hand():
    old = start()
    new = seehand.widen(old)
    a, b = load(old), load(new)
    want = a(inputs(False))
    assert all(torch.equal(x, y) for hand in (False, True) for x, y in zip(want, b(inputs(hand))))
    opt = torch.optim.Adam(b.parameters(), lr=1e-3)
    opt.load_state_dict(new["opt"])
    k = [n for n, _ in b.named_parameters()].index("tr1.weight")
    before, moment = b.tr1.weight.detach().clone(), new["opt"]["state"][k]["exp_avg"]
    hand = seehand.new_columns(b.tr1.weight.shape[1], SIZES["obj"], ENC["f_global"])
    assert not before[:, hand].any() and not moment[:, hand].any() and moment.any()
    value, logits = b(inputs(True))
    (value.sum() + logits.sum()).backward()
    opt.step()
    assert b.tr1.weight[:, hand].any() and old["net"]["tr1.weight"].shape[1] == before.shape[1] - 2 * SIZES["obj"]


def test_a_start_of_another_shape_is_refused():
    old = start()
    with pytest.raises(SystemExit, match="laid out"):
        seehand.widen({**old, "encoder": {**ENC, "n_groups": 9}})
    with pytest.raises(SystemExit, match="attention"):
        seehand.widen({**old, "sizes": {**old["sizes"], "attn": 1}})


def test_the_blinded_net_ignores_the_hand_and_nothing_else(tmp_path):
    ckpt = seehand.widen(start())
    ckpt["net"]["tr1.weight"] = torch.randn_like(ckpt["net"]["tr1.weight"])
    net = load(ckpt)
    nets.save_weights(net, tmp_path / "seeing.bin")
    # The file's globals are found from its shape, as in the real net: 66 of them against groups of 256.
    seehand.blind(tmp_path / "seeing.bin", tmp_path / "b" / "blind.bin")
    was, now = (dict(average.read_weights(p)[1]) for p in (tmp_path / "seeing.bin", tmp_path / "b" / "blind.bin"))
    hand = seehand.new_columns(was["tr1.weight"].shape[1], SIZES["obj"], ENC["f_global"])
    assert not now["tr1.weight"][:, hand].any()
    now["tr1.weight"][:, hand] = was["tr1.weight"][:, hand]
    assert all(np.array_equal(was[n], now[n]) for n in was)


def test_the_plan_is_the_controls_but_for_the_hand():
    assert all(PLAN[k] == E60[k] for k in PLAN["as_control"]) and PLAN["control"] == "e60" and PLAN["baseline"] in E60["arms"]
    assert E60["arms"][PLAN["baseline"]] == {} and PLAN["rounds"] % PLAN["track_every"] == 0


@pytest.mark.parametrize("gain, used, says", [(.03, .05, "worth it"), (.03, .0, "worth it"), (.01, .05, "not worth it"),
                                              (.01, .005, "unclear"), (-.01, .05, "not worth it")])
def test_the_rule(gain, used, says):
    g = lambda x: {"gain": x, "paired_se": .002}  # noqa: E731
    assert seehand.verdict(PLAN, g(gain), g(used)).startswith(says)


def test_an_unfinished_control_is_refused(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"plan": E60, "recipe": seehand.RECIPE}))
    (tmp_path / "summary.json").write_text(json.dumps({"total": {}}))
    with pytest.raises(SystemExit, match="not been scored"):
        seehand.check_control(PLAN, tmp_path)
    (tmp_path / "summary.json").write_text(json.dumps({"total": {"base": {}}}))
    seehand.check_control(PLAN, tmp_path)
    with pytest.raises(SystemExit, match="not run as"):
        seehand.check_control({**PLAN, "lr_max": 1}, tmp_path)


def test_only_a_clear_win_over_the_start_goes_on_to_deep():
    assert seehand.beats({"score": 0.505, "paired_se": 0.002}) and not seehand.beats({"score": 0.503, "paired_se": 0.002})
