"""E44's plan, matches and rule (sixset.py) and its deck pools (set_pools.py)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seeds  # noqa: E402
import set_pools  # noqa: E402
import sixset  # noqa: E402

PLAN = json.loads(sixset.PLAN.read_text())


def report(score: float, se: float = 0.006) -> dict:
    return {"score": score, "paired_se": se}


def reports(fra: float, held: float, recipe: float, shuffle: float = 0.56) -> dict:
    rep = {}
    for pod, x in PLAN["pods"].items():
        value = {"TRK-recipe": recipe}.get(pod, held if x["set"] in PLAN["heldout"] else fra)
        rep[f"{pod}:six:six:blank"] = report(value)
        if x["set"] in PLAN["heldout"]:
            rep[f"{pod}:six:six:shuffle"] = report(shuffle)
    return rep


class PlanTest(unittest.TestCase):
    def test_six_sets_train_and_trk_is_held_out(self):
        self.assertEqual(len(PLAN["train"]), 6)
        self.assertEqual(sixset.sets_of(PLAN)[0], "FRA")  # the home set: MagicLP-7's
        self.assertFalse(set(PLAN["train"]) & set(PLAN["heldout"]))
        self.assertEqual(PLAN["heldout"], ["TRK"])
        self.assertNotIn("SOS", sixset.sets_of(PLAN))  # its restricted mana hangs this engine
        self.assertEqual({x["set"] for x in PLAN["pods"].values()}, set(sixset.sets_of(PLAN)))
        self.assertEqual(PLAN["games"] % len(PLAN["train"]), 0)

    def test_fresh_seeds_are_new_and_spaced(self):
        others = set()
        for path in seeds.PLANS.glob("*.json"):
            if path.name < "e44.json":  # plans after E44 allocate above it
                others |= seeds.plan_seeds(json.loads(path.read_text()))
        held, trained = PLAN["fresh"]
        self.assertGreater(held, max(others | {seeds.HISTORICAL_MAX, 1_461_000_000}))  # 1,461M: public-library checks
        self.assertEqual(trained - held, seeds.STEP)
        self.assertLessEqual(2000, seeds.MAX_PAIRS)

    def test_verdict_matches_are_the_plans(self):
        rows = sixset.verdict_matches(PLAN)
        keys = [(m["pod"], m["a"], m["b"]) for m in rows]
        self.assertEqual(len(keys), len(set(keys)))
        held_seed, trained_seed = PLAN["fresh"]
        for m in rows:
            held = PLAN["pods"][m["pod"]]["set"] in PLAN["heldout"]
            self.assertEqual(m["seed"], held_seed if held else trained_seed)
        blank = {m["pod"] for m in rows if m["b"] == "six:blank"}
        self.assertEqual(blank, set(PLAN["pods"]))
        self.assertEqual({m["pod"] for m in rows if m["b"] == "six:shuffle"}, {"TRK", "TRK-recipe"})
        self.assertEqual({m["pod"] for m in rows if m["a"] == "six" and m["b"] == PLAN["deep"]}, set(PLAN["pods"]))
        self.assertIn(("FRA", "six", "magiclp7"), keys)
        self.assertIn(("HOB", "six", "e42human"), keys)
        self.assertIn(("TRK", "six", "e38multi"), keys)
        self.assertIn(("TRK-recipe", "six", "e38multi"), keys)
        old = {(m["pod"], m["a"]) for m in rows if m["a"] != "six" and m["b"] == PLAN["deep"]}
        self.assertEqual(old, {("FRA", "magiclp7"), ("HOB", "e42human"), ("TRK-recipe", "e38multi")})
        shipped = {(m["pod"], m["a"]) for m in rows if m["b"] == PLAN["shipped_deep"]}
        self.assertEqual(shipped, {*((p, "six") for p in PLAN["pods"]), ("FRA", "magiclp7")})
        deeps = (PLAN["deep"], PLAN["shipped_deep"])
        self.assertTrue(all(m["pairs"] == (1000 if m["b"] in deeps else 2000) for m in rows))

    def test_tracking_reads_a_trained_and_both_unseen_sets(self):
        keys = [(m["pod"], m["b"]) for m in sixset.track_matches(PLAN)]
        self.assertEqual(keys, [("FRA", "six:blank"), ("TRK", "six:blank"), ("FRA", "magiclp7"), ("HOB", PLAN["deep"])])


class RuleTest(unittest.TestCase):
    def test_works_needs_half_of_fras_card_value_on_the_unseen_set(self):
        got = sixset.rule(PLAN, reports(fra=0.68, held=0.60, recipe=0.60))
        self.assertAlmostEqual(got["ratio"]["TRK"]["ratio"], 0.10 / 0.18)
        self.assertEqual(got["call"], "works")
        self.assertAlmostEqual(got["trained_mean"], 0.18)

    def test_a_net_that_does_not_beat_its_shuffle_does_not_work(self):
        got = sixset.rule(PLAN, reports(fra=0.68, held=0.60, recipe=0.60, shuffle=0.505))
        self.assertEqual(got["call"], "better, not enough")

    def test_better_is_measured_against_e38_on_its_pod(self):
        self.assertEqual(sixset.rule(PLAN, reports(fra=0.68, held=0.55, recipe=0.56))["call"], "better, not enough")
        # E38's own result, r 0.17 on the recipe pod, is not better than itself
        self.assertEqual(sixset.rule(PLAN, reports(fra=0.68, held=0.55, recipe=0.53))["call"], "no")

    def test_no_call_before_every_match_is_in(self):
        rep = reports(fra=0.68, held=0.60, recipe=0.60)
        del rep["TRK:six:six:shuffle"]
        self.assertNotIn("call", sixset.rule(PLAN, rep))
        self.assertEqual(sixset.rule(PLAN, {}), {})


class TimeoutTest(unittest.TestCase):
    def test_a_hung_selfplay_is_replayed_on_other_deals_then_given_up(self):
        import subprocess
        from types import SimpleNamespace
        import train_multi
        calls = []

        def fake(args, mode, pack, decks, *rest, timeout=None):
            calls.append(int(rest[rest.index("--first-id") + 1]))
            if len(calls) < 3:
                raise subprocess.TimeoutExpired("actor", timeout)
            return {"ok": True}
        real, train_multi.run_actor = train_multi.run_actor, fake
        try:
            args = SimpleNamespace(actor_timeout=5.0)
            got, killed = train_multi.selfplay(args, "p", "d", 120, ["--games", "20"])
            self.assertEqual((got, killed), ({"ok": True}, 2))
            self.assertEqual(calls, [120, 120 + train_multi.HANG_SHIFT, 120 + 2 * train_multi.HANG_SHIFT])
            calls.clear()
            train_multi.run_actor = lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("actor", 5))
            with self.assertRaises(SystemExit):
                train_multi.selfplay(args, "p", "d", 120, [])
        finally:
            train_multi.run_actor = real


class HealthTest(unittest.TestCase):
    def rows(self, invalid: int, n: int = 20) -> list[dict]:
        return [{"invalid": int(k < invalid), "skipped": 0, "alarms": []} for k in range(n)][::-1]

    def test_a_few_invalid_actions_are_an_alarm_many_are_a_stop(self):
        self.assertIsNone(sixset.stop_reason(self.rows(2), 20, 20))  # the last update is one of the two
        self.assertEqual(sixset.stop_reason(self.rows(3), 20, 20), "invalid")
        self.assertEqual(sixset.stop_reason(self.rows(0), 21, 20), "short")
        spike = self.rows(0)
        spike[-1]["alarms"] = ["kl_spike"]
        self.assertEqual(sixset.stop_reason(spike, 20, 20), "unhealthy")


class NetsTest(unittest.TestCase):
    def test_shuffle_keeps_cards_and_tokens_apart(self):
        table = np.arange(12, dtype=np.float32)[:, None] * np.ones((1, 3), dtype=np.float32)
        got = sixset.shuffled(table, cards=8)
        self.assertEqual(got[0, 0], 0)
        self.assertEqual(sorted(got[1:9, 0]), list(range(1, 9)))
        self.assertEqual(sorted(got[9:, 0]), [9, 10, 11])
        self.assertFalse(np.array_equal(got, table))
        np.testing.assert_array_equal(got, sixset.shuffled(table, cards=8))

    def test_blank_gives_every_card_one_row(self):
        table = np.arange(8, dtype=np.float32).reshape(4, 2)
        got = sixset.blanked(table, np.array([9.0, 9.0], dtype=np.float32))
        np.testing.assert_array_equal(got[0], table[0])
        self.assertTrue((got[1:] == 9).all())


class PoolsTest(unittest.TestCase):
    def decks(self, n: int) -> list[dict]:
        return [{"draft_id": f"draft-{k}", "row_order": n - k, "main": [k, k + 1]} for k in range(n)]

    def test_pod_is_the_first_reserved_decks_in_row_order(self):
        pool = self.decks(400)
        pod = set_pools.heldout(pool, size=64)
        self.assertEqual(len(pod), 64)
        self.assertTrue(all(hashlib.sha256(d["draft_id"].encode()).digest()[0] < 128 for d in pod))
        rest = [d["row_order"] for d in pool if set_pools.reserved(d["draft_id"]) and d not in pod]
        self.assertLess(max(d["row_order"] for d in pod), min(rest))

    def test_training_pool_has_no_reserved_deck_and_no_copy_of_a_pod_deck(self):
        pool = self.decks(400)
        pod = set_pools.heldout(pool, size=64)
        twin = next(d for d in pool if not set_pools.reserved(d["draft_id"]))
        twin["main"] = list(reversed(pod[0]["main"]))
        train = set_pools.training(pool, pod)
        self.assertFalse(any(set_pools.reserved(d["draft_id"]) for d in train))
        self.assertNotIn(twin, train)
        self.assertEqual([d["row_order"] for d in train], sorted(d["row_order"] for d in train))
        with self.assertRaises(SystemExit):
            set_pools.training(pool, [twin])

    def test_too_few_reserved_decks_is_an_error(self):
        with self.assertRaises(SystemExit):
            set_pools.heldout(self.decks(40), size=64)


if __name__ == "__main__":
    unittest.main()
