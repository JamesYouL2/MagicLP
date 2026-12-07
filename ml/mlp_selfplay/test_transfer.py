import unittest

import numpy as np

import transfer


class TablesTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.src = np.vstack([np.zeros(6), rng.normal(size=(30, 6))])
        self.emb = self.src @ rng.normal(size=(6, 4)) + 0.01 * rng.normal(size=(31, 4))
        self.tgt = np.vstack([np.zeros(6), rng.normal(size=(12, 6))])  # 9 cards, 3 tokens

    def test_feat_on_source_drops_only_the_residual(self):
        feat = transfer.tables(self.emb, self.src, self.src, 25, 0)["feat"]
        self.assertTrue(np.allclose(feat[0], self.emb[0]))
        self.assertLess(np.abs(feat[1:] - self.emb[1:]).max(), 0.1)

    def test_blank_is_one_row(self):
        blank = transfer.tables(self.emb, self.src, self.tgt, 9, 0)["blank"]
        self.assertEqual(blank.shape, (13, 4))
        self.assertTrue(np.allclose(blank[1:], self.emb[1:].mean(0)))
        self.assertTrue(np.allclose(blank[0], self.emb[0]))

    def test_shuffle_permutes_cards_and_tokens_apart(self):
        t = transfer.tables(self.emb, self.src, self.tgt, 9, 3)
        feat, shuffle = t["feat"], t["shuffle"]
        self.assertTrue(np.allclose(shuffle[0], feat[0]))
        for lo, hi in ((1, 10), (10, 13)):
            got = sorted(map(tuple, shuffle[lo:hi].round(6)))
            self.assertEqual(got, sorted(map(tuple, feat[lo:hi].round(6))))
        self.assertFalse(np.allclose(shuffle[1:10], feat[1:10]))


if __name__ == "__main__":
    unittest.main()
