"""E33's search targets: the acting policy, reweighted on the search's candidates."""
from __future__ import annotations

import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learn import gather_acts, search_targets  # noqa: E402


def fake(nact: list[int], logits: list[float]):
    dec = np.zeros(len(nact), dtype=[("nact", "<u4")])
    dec["nact"] = nact
    act = np.zeros(len(logits), dtype=[("logit", "<f4")])
    act["logit"] = logits
    return types.SimpleNamespace(dec=dec, act=act)


class SearchTargetTest(unittest.TestCase):
    def test_reweights_only_the_candidates(self):
        # Decision 0 (3 actions) searched: candidates 1 (argmax) and 2; decision 1 not searched.
        batch = fake([3, 2], [0.0, 2.0, 1.0, 0.5, 0.0])
        rows = [{"cand": [1, 2], "means": [0.50, 0.53]}, None]
        target, mask = search_targets(batch, rows, tau=0.03)
        self.assertEqual(mask.tolist(), [True, False])
        p = np.exp([0.0, 2.0, 1.0])
        p /= p.sum()
        self.assertAlmostEqual(float(target[0]), p[0], places=6)  # off the candidates: unchanged
        mass = p[1] + p[2]
        w = np.array([p[1], p[2] * np.exp(0.03 / 0.03)])
        self.assertAlmostEqual(float(target[1]), mass * w[0] / w.sum(), places=6)
        self.assertAlmostEqual(float(target[2]), mass * w[1] / w.sum(), places=6)
        self.assertAlmostEqual(float(target[:3].sum()), 1.0, places=6)
        self.assertTrue((target[3:] == 0).all())  # unsearched: no target

    def test_a_worse_candidate_loses_mass(self):
        batch = fake([2], [1.0, 1.0])
        target, _ = search_targets(batch, [{"cand": [0, 1], "means": [0.6, 0.5]}], tau=0.03)
        self.assertGreater(target[0], 0.9)

    def test_gather_follows_decision_order(self):
        batch = fake([2, 3, 1], [0.0] * 6)
        values = np.arange(6)
        self.assertEqual(gather_acts(values, batch, np.array([2, 0])).tolist(), [5, 0, 1])
        self.assertEqual(gather_acts(values, batch, np.array([1])).tolist(), [2, 3, 4])


if __name__ == "__main__":
    unittest.main()
