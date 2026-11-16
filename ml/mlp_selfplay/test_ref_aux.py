"""Opponent auxiliary labels and heads (`aux_heads.py`) and the learner's new loss terms."""

from __future__ import annotations

import copy
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aux_heads  # noqa: E402
from learn import Config, gap_penalty, kl_from_uniform, segment_log_softmax, update  # noqa: E402
from net import MlpNet, tensors  # noqa: E402
from shard import HEADER, Batch, dtypes  # noqa: E402

ENC = {"vocab": 9, "f_obj": 3, "n_groups": 8, "f_global": 4, "n_kinds": 5, "f_arg": 2, "max_refs": 2,
       "obj_scale": [1.0] * 3, "global_scale": [1.0] * 4, "arg_scale": [1.0] * 2}


def make_batch(seats_per_game: list[list[int]], masks: list[int], seed: int = 0) -> Batch:
    """A shard batch: each game's decisions by the listed seats, in play order. Decision k of the
    whole batch holds hand cards {k % 9, (k + 1) % 9} (group 2) and one battlefield object."""
    rng = np.random.default_rng(seed)
    dec_t, obj_t, act_t = dtypes(ENC)
    games = np.zeros(len(seats_per_game), HEADER)
    decs, objs, acts, game = [], [], [], []
    k = 0
    for g, (seats, mask) in enumerate(zip(seats_per_game, masks)):
        games[g]["game"], games[g]["ndec"], games[g]["mask"] = g, len(seats), mask
        games[g]["reward"] = (1.0, 0.0) if g % 2 == 0 else (0.0, 1.0)
        for seat in seats:
            o = np.zeros(3, obj_t)
            o["vocab"] = [k % 9, (k + 1) % 9, 3]
            o["group"] = [2, 2, 0]
            o["feat"] = rng.integers(-2, 3, (3, 3))
            nact = 2 + k % 3
            a = np.zeros(nact, act_t)
            a["kind"] = (np.arange(nact) + k) % 5
            a["card"] = rng.integers(0, 9, nact)
            a["refs"] = -1
            a["refs"][:, 0] = rng.integers(0, 3, nact)
            a["args"] = rng.integers(-1, 2, (nact, 2))
            a["logit"] = rng.normal(size=nact)
            d = np.zeros(1, dec_t)
            d["seat"], d["nobj"], d["nact"] = seat, 3, nact
            d["chosen"] = k % nact
            lp = a["logit"] - np.log(np.exp(a["logit"]).sum())
            d["logp"], d["value"] = lp[k % nact], 0.5
            d["glob"] = rng.integers(0, 3, (1, 4))
            decs.append(d), objs.append(o), acts.append(a), game.append(g)
            k += 1
    dec = np.concatenate(decs)
    obj, act = np.concatenate(objs), np.concatenate(acts)
    obj_dec = np.repeat(np.arange(len(dec)), dec["nobj"].astype(np.int64))
    act_dec = np.repeat(np.arange(len(dec)), dec["nact"].astype(np.int64))
    offset = np.concatenate([[0], np.cumsum(dec["nobj"].astype(np.int64))[:-1]])
    return Batch(games, np.array(game), dec, obj, act, obj_dec, act_dec, offset)


def net(seed: int = 0) -> MlpNet:
    torch.manual_seed(seed)
    return MlpNet(ENC, emb=4, obj=8, trunk=16, head=8)


class LabelTest(unittest.TestCase):
    def test_next_opponent_decision_in_two_seat_games_only(self):
        batch = make_batch([[0, 0, 1, 0, 1], [0, 1, 0]], masks=[3, 1])
        lab = aux_heads.labels(batch)
        # Game 0: decisions 0..4 by seats 0,0,1,0,1; game 1 records one seat, so no labels.
        np.testing.assert_array_equal(lab["next"], [2, 2, 3, 4, -1, -1, -1, -1])
        offsets = np.concatenate([[0], np.cumsum(batch.dec["nact"].astype(np.int64))[:-1]])
        chosen_kind = batch.act["kind"][offsets + batch.dec["chosen"].astype(np.int64)].astype(np.int64)
        expected = np.where(lab["next"] >= 0, chosen_kind[lab["next"]], -1)
        np.testing.assert_array_equal(lab["kind"], expected)

    def test_hand_is_the_opponents_own_hand_rows(self):
        batch = make_batch([[0, 1, 0]], masks=[3])
        lab = aux_heads.labels(batch)
        hand = aux_heads.hand_targets(batch, lab["next"], ENC["vocab"])
        self.assertEqual(sorted(np.flatnonzero(hand[0])), [1, 2])  # decision 1 holds {1, 2}
        self.assertEqual(sorted(np.flatnonzero(hand[1])), [2, 3])  # decision 2 holds {2, 3}
        self.assertFalse(hand[2].any())  # no later opponent decision
        self.assertFalse(hand[:, 3].sum() > 1)  # the battlefield object (vocab 3) never counts as hand


    def test_card_and_target_are_the_opponents_chosen_action_rows(self):
        batch = make_batch([[0, 1, 0, 1], [0, 1]], masks=[3, 1])
        offsets = np.concatenate([[0], np.cumsum(batch.dec["nact"].astype(np.int64))[:-1]])
        chosen = offsets + batch.dec["chosen"].astype(np.int64)
        # Decision 1's chosen action: source object row 1, target object row 2 (vocab 3).
        batch.act["refs"][chosen[1]] = [1, 2]
        batch.act["role"][chosen[1]] = [0, 1]
        # Decision 2's chosen action has no source: it falls back to the card it names.
        batch.act["refs"][chosen[2]] = [-1, -1]
        batch.act["card"][chosen[2]] = 7
        lab = aux_heads.labels(batch)
        np.testing.assert_array_equal(lab["next"], [1, 2, 3, -1, -1, -1])
        self.assertEqual(lab["card"][0], batch.obj["vocab"][batch.obj_offset[1] + 1])  # decision 1 holds {1, 2}: 2
        self.assertEqual(lab["card"][0], 2)
        self.assertEqual(lab["target"][0], 3)
        self.assertEqual(lab["card"][1], 7)
        self.assertEqual(lab["target"][1], 0)
        src = batch.act["refs"][chosen[3], 0]
        self.assertEqual(lab["card"][2], batch.obj["vocab"][batch.obj_offset[3] + src])
        np.testing.assert_array_equal(lab["card"][3:], -1)  # no later opponent decision; one-seat game
        np.testing.assert_array_equal(lab["target"][3:], -1)

    def test_heads_without_cards_keep_the_old_state_dict(self):
        old = set(aux_heads.AuxHeads(16, 8, 5, 9).state_dict())
        new = set(aux_heads.AuxHeads(16, 8, 5, 9, cards=True).state_dict())
        self.assertEqual(old, {k for k in new if not k.startswith(("card", "target"))})
        with self.assertRaises(ValueError):
            aux_heads.loss(aux_heads.AuxHeads(16, 8, 5, 9), torch.zeros(2, 16), torch.zeros(2, dtype=torch.long),
                           torch.zeros(2, 9), 0.1, 0.1, torch.zeros(2, dtype=torch.long),
                           torch.zeros(2, dtype=torch.long), card_coef=0.1)


class LossTest(unittest.TestCase):
    def test_kl_from_uniform(self):
        seg = torch.tensor([0, 0, 0, 1, 1])
        nact = torch.tensor([3.0, 2.0])
        flat = segment_log_softmax(torch.zeros(5), seg, 2)
        torch.testing.assert_close(kl_from_uniform(flat, seg, nact), torch.zeros(2), atol=1e-6, rtol=0)
        logits = torch.tensor([2.0, 0.0, -1.0, 0.5, 0.0])
        logp = segment_log_softmax(logits, seg, 2)
        expected = [float(sum((1 / 3) * (np.log(1 / 3) - logp[i]) for i in range(3))),
                    float(sum((1 / 2) * (np.log(1 / 2) - logp[i]) for i in range(3, 5)))]
        torch.testing.assert_close(kl_from_uniform(logp, seg, nact), torch.tensor(expected), atol=1e-6, rtol=0)

    def test_trunk_output_leaves_policy_and_value_unchanged(self):
        model = net()
        t = tensors(make_batch([[0, 1, 0, 1]], masks=[3]))
        value, logits = model(t)
        value2, logits2, h = model(t, trunk=True)
        torch.testing.assert_close(value, value2)
        torch.testing.assert_close(logits, logits2)
        self.assertEqual(tuple(h.shape), (4, 16))

    def test_default_update_ignores_heads(self):
        batch = make_batch([[0, 1] * 6, [0, 1, 1, 0] * 3], masks=[3, 3])
        results = []
        for with_heads in (False, True):
            torch.manual_seed(5)
            model = net(1)
            heads = aux_heads.AuxHeads(16, 8, 5, 9) if with_heads else None
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            row = update(model, opt, batch, Config(minibatch=8), seed=3, heads=heads)
            results.append((row, [p.detach().clone() for p in model.parameters()]))
        self.assertNotIn("aux_kind_ce", results[1][0])
        for a, b in zip(results[0][1], results[1][1]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_a_one_decision_tail_minibatch_is_dropped_not_skipped(self):
        # 17 decisions at minibatch 8: chunks 8, 8 and 1. The lone decision's advantage std is
        # NaN; before the fix it made one non-finite (skipped) step per epoch and stopped runs.
        batch = make_batch([[0, 1] * 4, [0, 1, 1, 0, 0, 1, 1, 0, 1]], masks=[3, 3])
        self.assertEqual(len(batch.dec), 17)
        model = net(2)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        row = update(model, opt, batch, Config(minibatch=8, epochs=2), seed=4)
        self.assertEqual(row["skipped"], 0)
        self.assertEqual(row["steps"], 4)
        self.assertTrue(all(bool(torch.isfinite(p).all()) for p in model.parameters()))

    def test_aux_update_trains_heads_and_reports(self):
        batch = make_batch([[0, 1] * 6, [0, 1, 1, 0] * 3, [0, 1, 0]], masks=[3, 3, 2])
        model = net(1)
        heads = aux_heads.AuxHeads(16, 8, 5, 9)
        before = [p.detach().clone() for p in heads.parameters()]
        opt = torch.optim.Adam([*model.parameters(), *heads.parameters()], lr=1e-3)
        cfg = Config(minibatch=8, aux_kind=0.1, aux_hand=0.1, uniform_coef=0.01)
        row = update(model, opt, batch, cfg, seed=3, heads=heads)
        self.assertGreater(row["aux_labeled_share"], 0)
        self.assertLess(row["aux_labeled_share"], 1)  # the one-seat game and last decisions have none
        self.assertTrue(np.isfinite(row["aux_kind_ce"]) and row["aux_kind_ce"] > 0)
        self.assertTrue(np.isfinite(row["aux_hand_bce"]) and row["aux_hand_bce"] > 0)
        self.assertGreaterEqual(row["kl_uniform"], 0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, heads.parameters())))

    def test_card_update_trains_card_heads_and_reports(self):
        batch = make_batch([[0, 1] * 6, [0, 1, 1, 0] * 3, [0, 1, 0]], masks=[3, 3, 2])
        model = net(1)
        heads = aux_heads.AuxHeads(16, 8, 5, 9, cards=True)
        before = {k: p.detach().clone() for k, p in heads.named_parameters()}
        opt = torch.optim.Adam([*model.parameters(), *heads.parameters()], lr=1e-3)
        row = update(model, opt, batch, Config(minibatch=8, aux_kind=0.1, aux_hand=0.1, aux_card=0.1), seed=3, heads=heads)
        self.assertTrue(np.isfinite(row["aux_card_ce"]) and row["aux_card_ce"] > 0)
        self.assertTrue(np.isfinite(row["aux_target_ce"]) and row["aux_target_ce"] > 0)
        for name in ("card1.weight", "card2.weight", "target1.weight", "target2.weight"):
            self.assertFalse(torch.equal(before[name], dict(heads.named_parameters())[name]))
        plain = update(net(1), torch.optim.Adam(net(1).parameters()), batch, Config(minibatch=8, aux_kind=0.1),
                       seed=3, heads=aux_heads.AuxHeads(16, 8, 5, 9))
        self.assertNotIn("aux_card_ce", plain)

    def test_uniform_term_lowers_kl_from_uniform(self):
        batch = make_batch([[0, 1] * 10], masks=[3])
        outs = []
        for coef in (0.0, 5.0):
            model = net(2)
            with torch.no_grad():
                model.a_out.weight.mul_(300.0)  # a sharp policy, like the imitation warm start
            opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            cfg = Config(minibatch=64, epochs=4, uniform_coef=coef, entropy_coef=0.0, value_coef=0.0, clip=10.0)
            outs.append(update(model, opt, batch, cfg, seed=1)["kl_uniform"])
        self.assertLess(outs[1], outs[0])

    def test_gap_penalty_counts_only_the_excess_past_the_gap(self):
        logits = torch.tensor([0.0, -3.0, -10.0, 2.0, 2.0])  # decision 0: gaps 0, 3, 10; decision 1: 0, 0
        seg = torch.tensor([0, 0, 0, 1, 1])
        loss, share = gap_penalty(logits, seg, torch.tensor([3.0, 2.0]), gap=7.0)
        np.testing.assert_allclose(loss.numpy(), [9.0 / 3, 0.0], rtol=1e-6)
        np.testing.assert_allclose(share.numpy(), [1.0 / 3, 0.0], rtol=1e-6)

    def test_gap_term_pulls_saturated_actions_back_and_is_off_by_default(self):
        batch = make_batch([[0, 1] * 10], masks=[3])
        t = tensors(batch)
        nact = torch.as_tensor(batch.dec["nact"].astype(np.float32))
        after, rows = {}, {}
        for coef in (0.0, 50.0):
            model = net(2)
            with torch.no_grad():
                model.a_out.weight.mul_(300.0)  # a sharp policy, like the imitation warm start
            opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            cfg = Config(minibatch=64, epochs=4, gap_coef=coef, gap=0.5, entropy_coef=0.0, value_coef=0.0, clip=10.0)
            rows[coef] = update(model, opt, batch, cfg, seed=1)
            with torch.no_grad():
                after[coef] = float(gap_penalty(model(t)[1], t["act_dec"], nact, 0.5)[0].mean())
        self.assertNotIn("gap_loss", rows[0.0])
        self.assertGreater(rows[50.0]["gap_share"], 0.0)
        self.assertGreater(after[0.0], 0.0)
        self.assertLess(after[50.0], after[0.0])

    def test_refresh_copy_matches_the_net(self):
        model = net(3)
        ref = copy.deepcopy(model).eval().requires_grad_(False)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1)
        ref.load_state_dict(model.state_dict())
        t = tensors(make_batch([[0, 1, 0]], masks=[3]))
        torch.testing.assert_close(ref(t)[1], model(t)[1])
        self.assertFalse(any(p.requires_grad for p in ref.parameters()))


if __name__ == "__main__":
    unittest.main()
