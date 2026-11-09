"""Standard-library checks for the E9 deck pools and queue."""
from pathlib import Path
import unittest

import ppo_decks
import trophy_pools


def deck(k: int) -> dict:
    return {"label": f"d{k}", "main": [1000 + k % 7] * 40, "colors": "W",
            "draft_id": f"draft-{k:05d}", "row_order": k}


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.pool = [deck(k) for k in range(4000)]
        rows = sorted(self.pool, key=lambda d: d["row_order"])
        self.pod96 = [d for d in rows if trophy_pools.reserved(d)][:96]
        self.chosen = trophy_pools.select(self.pool, self.pod96)

    def ids(self, name):
        return [d["draft_id"] for d in self.chosen[name]]

    def test_heldout_is_the_next_reserved_decks_after_pod96(self):
        self.assertTrue(self.chosen["pod96_is_first_reserved"])
        rows = sorted(self.pool, key=lambda d: d["row_order"])
        reserved = [d["draft_id"] for d in rows if trophy_pools.reserved(d)]
        self.assertEqual(self.ids("heldout-64"), reserved[96:160])

    def test_training_pools_take_no_reserved_deck_beyond_pod96(self):
        pod = {d["draft_id"] for d in self.pod96}
        for name in ("pool-1000", "pool-all"):
            extra = [d for d in self.chosen[name] if d["draft_id"] not in pod]
            self.assertFalse(any(trophy_pools.reserved(d) for d in extra))
            self.assertEqual(self.ids(name)[:96], [d["draft_id"] for d in self.pod96])
        self.assertEqual(len(self.chosen["pool-1000"]), 1000)
        self.assertEqual(self.ids("pool-all")[:1000], self.ids("pool-1000"))
        self.assertFalse(set(self.ids("heldout-64")) & set(self.ids("pool-all")))

    def test_selection_ignores_everything_but_draft_id_and_row_order(self):
        shuffled = [dict(d, label="x", colors="B") for d in reversed(self.pool)]
        again = trophy_pools.select(shuffled, self.pod96)
        for name in ("heldout-64", "pool-1000", "pool-all"):
            self.assertEqual([d["draft_id"] for d in again[name]], self.ids(name))

    def test_a_pod96_deck_that_differs_from_the_mined_one_is_refused(self):
        changed = [dict(self.pod96[0], main=[1] * 40), *self.pod96[1:]]
        with self.assertRaises(ValueError):
            trophy_pools.select(self.pool, changed)


class PlanTests(unittest.TestCase):
    def test_every_report_is_planned_once(self):
        names = [ppo_decks.name(t) for t in ppo_decks.plan()]
        self.assertEqual(len(names), len(set(names)))
        # Per seed: 6 blocks x 2 arms x 3 opponents + 2 held-out blocks x baseline x 2 anchors.
        self.assertEqual(len(names), 2 * (6 * 2 * 3 + 2 * 2))

    def test_each_arm_meets_the_baseline_on_every_block(self):
        tasks = ppo_decks.plan()
        for seed in ppo_decks.SEEDS:
            for arm in ppo_decks.ARMS:
                blocks = {(t["pod"], t["eval_seed"]) for t in tasks
                          if t["seed"] == seed and t["a"] == arm and t["b"] == ppo_decks.BASELINE[0]}
                self.assertEqual(blocks, {*ppo_decks.HELDOUT_BLOCKS, *ppo_decks.E7_BLOCKS})

    def test_arms_differ_from_the_baseline_only_by_their_decks(self):
        for arm in ppo_decks.ARMS:
            flags = ppo_decks.extra_flags(arm, Path("d"))
            self.assertEqual(flags[:2], ppo_decks.REFRESH)
            self.assertEqual(flags[2], "--decks")
            self.assertEqual(len(flags), 4)

    def test_heldout_seeds_do_not_overlap_e7_blocks(self):
        e7 = {s for _, s in ppo_decks.E7_BLOCKS}
        self.assertFalse(e7 & {s for _, s in ppo_decks.HELDOUT_BLOCKS})


if __name__ == "__main__":
    unittest.main()
