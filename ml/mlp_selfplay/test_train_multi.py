import unittest

import numpy as np

from shard import Batch
from train_multi import HANG_SHIFT, REFRESH_IDS, concat, refresh_first, shifted

OBJ = np.dtype([("vocab", "<i4")])
ACT = np.dtype([("card", "<i4")])


def batch(n_games: int, nobj: list[int], nact: list[int], vocab: list[int], card: list[int]) -> Batch:
    dec = np.zeros(len(nobj), dtype=[("nobj", "<u2"), ("nact", "<u2")])
    dec["nobj"], dec["nact"] = nobj, nact
    return Batch(np.zeros(n_games, dtype=[("game", "<u4")]), np.zeros(len(nobj), dtype=np.int64), dec,
                 np.array([(v,) for v in vocab], dtype=OBJ), np.array([(c,) for c in card], dtype=ACT),
                 np.repeat(np.arange(len(nobj)), nobj), np.repeat(np.arange(len(nact)), nact),
                 np.concatenate([[0], np.cumsum(nobj)[:-1]]).astype(np.int64))


class MultiTest(unittest.TestCase):
    def test_shifted_keeps_zero(self):
        b = shifted(batch(1, [3], [2], [0, 4, 7], [0, 5]), 100)
        self.assertEqual(b.obj["vocab"].tolist(), [0, 104, 107])
        self.assertEqual(b.act["card"].tolist(), [0, 105])

    def test_concat_shifts_indices(self):
        a = batch(1, [2, 1], [1, 2], [1, 2, 3], [1, 0, 2])
        b = batch(2, [2], [1], [9, 8], [7])
        b.game[:] = 1
        c = concat([a, b])
        self.assertEqual(c.game.tolist(), [0, 0, 2])
        self.assertEqual(c.obj_dec.tolist(), [0, 0, 1, 2, 2])
        self.assertEqual(c.act_dec.tolist(), [0, 1, 1, 2])
        self.assertEqual(c.obj_offset.tolist(), [0, 2, 3])
        self.assertEqual(c.obj["vocab"].tolist(), [1, 2, 3, 9, 8])
        self.assertEqual(len(c.games), 3)

    def test_a_refresh_plays_deals_no_other_game_uses(self):
        spans = [refresh_first(it, 100, 14000) for it in (36_100, 36_200, 60_000)]  # E64 starts past update 36,000
        self.assertEqual(spans[1] - spans[0], 14000)
        self.assertGreater(spans[0], 60_000 * 140)  # an update's games are numbered from update x games
        self.assertLessEqual(spans[2] + 14000, HANG_SHIFT)
        self.assertGreaterEqual(spans[0], REFRESH_IDS)
        with self.assertRaises(SystemExit):
            refresh_first(4_000_000, 100, 14000)


if __name__ == "__main__":
    unittest.main()
