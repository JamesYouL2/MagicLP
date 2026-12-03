"""The arms driver: plan validation, partner flags, the report schedule and the result page."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seeds  # noqa: E402
import train_arms  # noqa: E402

NET = {"name": "exploit5", "path": "e25/nets/exploit-k08.bin", "sha256": "1" * 64}
SEARCH = {"name": "search5", "path": "magiclp/magiclp-5.bin", "sha256": "0" * 64, "search": "4:16:16:1:0.95"}
PLAN = {"name": "E99", "driver": "train_arms", "title": "test", "simulator": "0" * 40, "engine": "sim-engine-v277",
        "deep": "deep-format-v26", "incumbent": {"name": "magiclp5", "path": "magiclp/magiclp-5.bin", "sha256": "0" * 64},
        "marks": 4, "track": [770_000_000, 780_000_000], "fresh": [1_050_000_000, 1_060_000_000],
        "arms": {"control": {}, "wide": {"sizes": {"obj": 256, "trunk": 1024, "head": 512}},
                 "exploit": {"partners": ["incumbent"], "gauntlet_frac": 1, "gauntlet_floor": 1}},
        "compare": [["wide", "control"], ["exploit", "incumbent"]],
        "describe": [["control", "deep"], ["wide", "incumbent"]]}


def load(**change) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "plan.json"
        path.write_text(json.dumps({**PLAN, **change}))
        return train_arms.load_plan(path)


def arms(**change) -> dict:
    return {**PLAN["arms"], **change}


class PlanTest(unittest.TestCase):
    def test_defaults_fill_in(self):
        plan = load()
        self.assertEqual(plan["mark_updates"], 250)
        self.assertEqual(plan["pairs"], 1000)
        self.assertEqual(plan["notes"], [])

    def test_refuses_bad_plans(self):
        for change in ({"driver": "retrain"}, {"fresh": [770_000_000, 1]}, {"marks": 0}, {"mark_updates": 60},
                       {"incumbent": {"name": "magiclp5"}}, {"arms": {}}, {"compare": []},
                       {"arms": arms(deep={})}, {"arms": arms(Wide={})}, {"arms": arms(x={"lr": 1})},
                       {"arms": arms(x={"sizes": {"attn": 1}})}, {"arms": arms(x={"sizes": {"obj": 0}})},
                       {"arms": arms(x={"partners": []})}, {"arms": arms(x={"partners": ["quick-blind-v10"]})},
                       {"arms": arms(x={"partners": ["deep", "deep"]})},
                       {"arms": arms(x={"partners": [{**NET, "name": "incumbent"}]})},
                       {"arms": arms(x={"partners": [{**NET, "name": "control"}]})},
                       {"arms": arms(x={"partners": [{"name": "y", "path": "p"}]})},
                       {"arms": arms(x={"partners": [NET]}, y={"partners": [{**NET, "sha256": "2" * 64}]})},
                       {"arms": arms(x={"partners": [{**SEARCH, "search": "4:16:16"}]})},
                       {"arms": arms(x={"partners": [{**SEARCH, "search": 4}]})},
                       {"arms": arms(x={"partners": [{**SEARCH, "depth": 2}]})},
                       {"arms": arms(x={"gauntlet_frac": 0})}, {"arms": arms(x={"gauntlet_floor": 1.5})},
                       {"compare": [["control", "control"]]}, {"compare": [["deep", "control"]]},
                       {"compare": [["control", "nobody"]]}, {"describe": [["wide", "control"]]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                load(**change)

    def test_a_shared_partner_net_is_fine(self):
        load(arms=arms(x={"partners": [NET]}, y={"partners": ["deep", NET]}))

    def test_a_partner_net_can_be_reported_against(self):
        plan = load(arms=arms(x={"partners": [NET]}), describe=[["control", "exploit5"]])
        tasks = train_arms.stage_tasks(plan, 1, "track", set(plan["arms"]))
        self.assertIn(("control", "exploit5"), {(t["a"], t["b"]) for t in tasks})
        self.assertEqual(train_arms.label(plan, "exploit5"), "exploit5")

    def test_committed_plans_load(self):
        for path in sorted(seeds.PLANS.glob("*.json")):
            if json.loads(path.read_text()).get("driver") != train_arms.DRIVER:
                continue
            with self.subTest(plan=path.name):
                plan = train_arms.load_plan(path)
                self.assertEqual(path.stem, plan["name"].lower())


class GauntletTest(unittest.TestCase):
    def test_partner_flags(self):
        plan = load(arms=arms(x={"partners": ["deep", "incumbent", NET], "gauntlet_frac": 0.5}))
        runs = Path("/runs")
        self.assertEqual(train_arms.gauntlet(plan, "control", runs), ["--gauntlet", "deep-format-v26@format-pool-v1"])
        self.assertEqual(train_arms.gauntlet(plan, "exploit", runs),
                         ["--gauntlet", "mlp:/runs/magiclp/magiclp-5.bin", "--gauntlet-frac", "1", "--gauntlet-floor", "1"])
        self.assertEqual(train_arms.gauntlet(plan, "x", runs),
                         ["--gauntlet", "deep-format-v26@format-pool-v1,mlp:/runs/magiclp/magiclp-5.bin,"
                          "mlp:/runs/e25/nets/exploit-k08.bin", "--gauntlet-frac", "0.5"])
        self.assertEqual(train_arms.partner_nets(plan), {"exploit5": NET})

    def test_a_search_partner_seats_msearch(self):
        plan = load(arms=arms(x={"partners": ["deep", SEARCH], "gauntlet_frac": 0.4}), describe=[["x", "search5"]])
        self.assertEqual(train_arms.gauntlet(plan, "x", Path("/runs")),
                         ["--gauntlet", "deep-format-v26@format-pool-v1,msearch:4:16:16:1:0.95:/runs/magiclp/magiclp-5.bin",
                          "--gauntlet-frac", "0.4"])
        self.assertEqual(train_arms.seat(SEARCH, Path("/n.bin")), "msearch:4:16:16:1:0.95:/n.bin")
        self.assertEqual(train_arms.seat(NET, Path("/n.bin")), "mlp:/n.bin")

    def test_teach_flags(self):
        t = {"spec": "6:8:16:1:0.99", "frac": 0.5, "coef": 1.0, "tau": 0.03}
        plan = load(arms=arms(x={"teach": t}))
        self.assertEqual(train_arms.teach(plan, "x"), ["--teach", "6:8:16:1:0.99", "--teach-frac", "0.5",
                                                       "--search-coef", "1.0", "--search-tau", "0.03"])
        self.assertEqual(train_arms.teach(plan, "control"), [])
        for bad in [{**t, "spec": "6:8"}, {**t, "frac": 0}, {**t, "coef": 0}, {k: v for k, v in t.items() if k != "tau"},
                    {**t, "extra": 1}, "6:8:16:1:0.99"]:
            with self.assertRaises(ValueError):
                load(arms=arms(x={"teach": bad}))


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        self.plan = load()
        self.alive = set(self.plan["arms"])

    def test_tracking(self):
        tasks = train_arms.stage_tasks(self.plan, 2, "track", self.alive)
        got = {(t["a"], t["b"], t["seed"], t["pairs"], t["kind"]) for t in tasks}
        track = self.plan["track"]
        self.assertEqual(got, {("wide", "control", track[0], 4000, "compare"), ("wide", "control", track[1], 4000, "compare"),
                               ("exploit", "incumbent", track[0], 4000, "compare"),
                               ("exploit", "incumbent", track[1], 4000, "compare"),
                               ("control", "deep", track[0], 1000, "describe"),
                               ("wide", "incumbent", track[0], 1000, "describe"),
                               ("wide", "incumbent", track[1], 1000, "describe")})

    def test_verdict_uses_only_fresh_seeds(self):
        tasks = train_arms.stage_tasks(self.plan, 4, "verdict", self.alive)
        self.assertEqual({t["seed"] for t in tasks}, set(self.plan["fresh"]))
        self.assertEqual({t["pairs"] for t in tasks if t["kind"] == "compare"}, {4000})
        self.assertEqual(len([t for t in tasks if (t["a"], t["b"]) == ("control", "deep")]), 2)

    def test_stopped_arms_drop_out(self):
        tasks = train_arms.stage_tasks(self.plan, 2, "track", self.alive - {"control"})
        self.assertEqual({(t["a"], t["b"]) for t in tasks}, {("exploit", "incumbent"), ("wide", "incumbent")})

    def test_report_names_are_unique(self):
        tasks = [t for m in range(1, 5) for s in ("track", "verdict") for t in train_arms.stage_tasks(self.plan, m, s, self.alive)]
        self.assertEqual(len({train_arms.name(t) for t in tasks}), len(tasks))


class ResultTest(unittest.TestCase):
    def test_result_page(self):
        plan = load(notes=["A note."])
        got = {"score": 0.52, "se": 0.004, "seeds": [0.52, 0.52], "wins": True}
        speed = {"update_s": 30.0, "act_s": 20.0, "learn_s": 10.0, "decisions_per_s": 100.0}
        summary = {"start": {"wide": {"score": 0.5, "se": 0.0}}, "failed": {"control": {"seed": 47, "mark": 2}},
                   "marks": {"1": {"decisions": {"wide": 10, "exploit": 10, "control": 10},
                                   "speed": {"wide": speed, "exploit": speed, "control": speed},
                                   "track": {"wide|control": got, "exploit|incumbent": got, "control|deep": got}}},
                   "verdict_mark": 4, "verdict": {"exploit|incumbent": got, "wide|incumbent": got}}
        with tempfile.TemporaryDirectory() as tmp:
            train_arms.write_result(plan, Path(tmp), summary)
            text = (Path(tmp) / "RESULT.md").read_text()
        self.assertIn("vs Deep v26", text)
        self.assertIn("`exploit` against magiclp5: 0.520 ± 0.004", text)
        self.assertIn("wins", text)
        self.assertIn("Stopped arms", text)
        self.assertIn("wide 0.500 ± 0.000", text)
        self.assertIn("A note.", text)


if __name__ == "__main__":
    unittest.main()
