"""engine_cycle.py's local logic: the pin, the actor merge plan, names, plans, the run script."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine_cycle as ec  # noqa: E402
import retrain  # noqa: E402

OLD, NEW = "b0be6af0bcf20b3bc2e73d4dab1c29d3f0d85dd5", "92df2ee48ff59579a5411c087a3d51fcb44c4483"
TOML = f'[dependencies]\ndecklogic-sim = {{ git = "https://github.com/Unrealities-Media/DeckLogic", rev = "{OLD}" }}\n'


class PinTest(unittest.TestCase):
    def test_round_trip(self):
        self.assertEqual(ec.pinned(TOML), OLD)
        moved = ec.repin(TOML, NEW)
        self.assertEqual(ec.pinned(moved), NEW)
        self.assertEqual(moved.replace(NEW, OLD), TOML)
        self.assertEqual(ec.source_url(TOML), "https://github.com/Unrealities-Media/DeckLogic")

    def test_refuses(self):
        with self.assertRaises(ValueError):
            ec.repin(TOML, "92df2ee")
        with self.assertRaises(RuntimeError):
            ec.pinned(TOML + TOML)
        self.assertEqual(ec.resolve(NEW, "unused"), NEW)

    def test_the_repo_is_pinned(self):
        self.assertRegex(ec.pinned((ec.ROOT / "Cargo.toml").read_text()), r"^[0-9a-f]{40}$")


class MergeTest(unittest.TestCase):
    def test_actions(self):
        old = {"main.rs", "encode.rs", "encode_json.rs", "net.rs"}
        new = {"main.rs", "encode.rs", "encode_json.rs", "net.rs", "fresh.rs"}
        ours = {"main.rs", "encode.rs", "net.rs", "noise.rs"}
        self.assertEqual(ec.merge_actions(old, new, ours),
                         {"encode.rs": "merge", "encode_json.rs": "skip", "fresh.rs": "add", "main.rs": "merge",
                          "net.rs": "merge"})

    def test_removed_and_own_files_are_left_alone(self):
        self.assertEqual(ec.merge_actions({"gone.rs", "main.rs"}, {"main.rs"}, {"gone.rs", "main.rs", "noise.rs"}),
                         {"main.rs": "merge"})


class NamesTest(unittest.TestCase):
    def test_next_name(self):
        self.assertEqual(ec.next_name(["e21", "e23", "kits", "e23-run.sh", "magiclp"],
                                      ["magiclp-e22-2026-11-23", "bot-fast-loop-2026-10-27", "README.md"], []), "E24")
        self.assertEqual(ec.next_name([], [], ["e24.json"]), "E25")
        self.assertEqual(ec.next_name(["e9_mine.ps1"], [], []), "E1")

    def test_latest_magiclp(self):
        self.assertEqual(ec.latest_magiclp(["magiclp-3.bin", "magiclp-10.bin", "magiclp-4.bin", "magiclp-4.bin.json"]),
                         "magiclp-10.bin")
        with self.assertRaises(RuntimeError):
            ec.latest_magiclp(["best.bin"])


class PlanTest(unittest.TestCase):
    def test_make_plan_is_loadable(self):
        body = ec.make_plan("E24", {"simulator": NEW}, {"engine": "sim-engine-v277", "deep": "deep-format-v26"},
                            {"name": "magiclp4", "path": "magiclp/magiclp-4.bin", "sha256": "0" * 64},
                            "deep-format-v21", 16, [1_030_000_000, 1_040_000_000])
        import json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "e24.json").write_text(json.dumps(body))
            plan = retrain.load_plan(Path(tmp) / "e24.json")
        self.assertEqual(plan["deep"], "deep-format-v26")

    def test_previous_deep_skips_plans_on_the_new_deep(self):
        import json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ec.previous_deep("deep-format-v67", Path(tmp)), ec.LEGACY_DEEP)
            for name, deep in (("e9", "deep-format-v21"), ("e34", "deep-format-v26"), ("e35", "deep-format-v67")):
                (Path(tmp) / f"{name}.json").write_text(json.dumps({"deep": deep}))
            self.assertEqual(ec.previous_deep("deep-format-v67", Path(tmp)), "deep-format-v26")
            self.assertEqual(ec.previous_deep("deep-format-v70", Path(tmp)), "deep-format-v67")

    def test_run_script_waits_without_matching_itself(self):
        script = ec.run_script({"name": "E24"}, "92df2ee48-abcdef012")
        wait = next(line for line in script.splitlines() if line.startswith("while pgrep"))
        pattern = wait.split("'")[1]
        self.assertTrue(all("[" in alt and "]" in alt for alt in pattern.split("|")))
        self.assertIn("retrain.py --plan plans/e24.json --kit /home/james/work/runs/kits/92df2ee48-abcdef012", script)
        self.assertIn("cd /home/james/work/MagicLP-e24/ml/mlp_selfplay/remote", script)

    def test_arms_plans_are_loadable_and_dispatch(self):
        import json, tempfile
        from pathlib import Path
        pool = [{"name": "magiclp4", "path": "magiclp/magiclp-4.bin", "sha256": "4" * 64}]
        exploiters = [{"name": "e25exploit", "path": "e25/nets/exploit-k08.bin", "sha256": "e" * 64}]
        for kind in ec.ARMS_KINDS:
            body = ec.make_arms_plan(kind, "E25", {"simulator": NEW}, {"engine": "sim-engine-v277", "deep": "deep-format-v26"},
                                     {"name": "magiclp5", "path": "magiclp/magiclp-5.bin", "sha256": "0" * 64},
                                     8, [1_050_000_000, 1_060_000_000], pool, exploiters)
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "e25.json").write_text(json.dumps(body))
                plan = ec.load_plan(Path(tmp) / "e25.json")
                self.assertEqual(plan["kind"], kind)
                with self.assertRaises(ValueError):
                    retrain.load_plan(Path(tmp) / "e25.json")
                script = ec.run_script(plan, "f1a18443d-abcdef012")
                self.assertIn("exec /home/james/work/venv/bin/python -u train_arms.py --plan plans/e25.json", script)
                self.assertEqual(ec.running(plan), "[t]rain_arms\\.py --plan plans/e25\\.json")
                self.assertRegex("train_arms.py --plan plans/e25.json", ec.running(plan))
                self.assertRegex("train_arms.py", ec.BUSY)
        league = ec.make_arms_plan("league", "E26", {"simulator": NEW}, {"engine": "e", "deep": "deep-format-v26"},
                                   {"name": "magiclp5", "path": "p", "sha256": "0" * 64}, 8, [1, 2], pool, exploiters)
        self.assertIn(["league", "e25exploit"], league["describe"])
        self.assertEqual(league["arms"]["league"]["partners"][:2], ["deep", "incumbent"])
        with self.assertRaises(ValueError):
            ec.make_arms_plan("league", "E26", {"simulator": NEW}, {"engine": "e", "deep": "deep-format-v26"},
                              {"name": "magiclp5", "path": "p", "sha256": "0" * 64}, 8, [1, 2])
        self.assertEqual(ec.running({"name": "E24"}), "[r]etrain\\.py --plan plans/e24\\.json")


if __name__ == "__main__":
    unittest.main()
