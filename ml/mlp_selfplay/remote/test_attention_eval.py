"""Safety of resumable evaluation, pairing, error analysis and health checks."""
import argparse
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from attention import write_json
from attention_eval import evaluate_task, exclusive, pin, ready
from attention_results import PODS, deals, diagnosis_comparison, markdown, summarize, tasks, validate_report
from attention_status import snapshot
from ppo_stats import paired


def report(a="mlp:policy", b="deep-format-v18"):
    scores = [0, .25, .5, .75, 1] * 200
    stat = paired(scores)
    return dict(mode="eval", a=a, b=b, encoder={"encoding": "test"}, pack_checksum="pack",
                pairs=1000, pair_scores=scores, score=stat["score"], paired_se=stat["paired_se"], wall_s=20,
                totals=dict(games=2000, capped=1, invalid=0, errors=0, internal=0))


def expected(value):
    return {k: value[k] for k in ("mode", "a", "b", "encoder", "pack_checksum")}


class PlanTests(unittest.TestCase):
    def test_both_training_seeds_have_direct_comparisons_on_disjoint_deals(self):
        plan = tasks()
        self.assertEqual(len({t["name"] for t in plan}), len(plan))
        for pod, (_, seeds) in PODS.items():
            self.assertFalse(deals(pod, seeds[0]) & deals(pod, seeds[1]))
            # Adjacent seed bases overlap on curated10; catch a tempting regression.
            if pod == "curated10":
                self.assertTrue(deals(pod, seeds[0]) & deals(pod, seeds[0] + 45))
            for seed in seeds:
                panel = [t for t in plan if t["pod"] == pod and t["eval_seed"] == seed]
                for training in (24, 41):
                    for control in ("n64", "w4"):
                        self.assertEqual(sum(t["a"] == f"a1-seed-{training}" and
                                             t["b"] == f"{control}-seed-{training}" for t in panel), 1)
                self.assertEqual(panel[0]["purpose"], "timing-before")
                self.assertEqual(panel[-1]["purpose"], "timing-after")
        self.assertFalse(any(t["eval_seed"] in (810000000, 820000000, 830000000, 840000000) for t in plan))

    def test_report_checks_observations_identity_correctness_and_wall_time(self):
        original = report()
        stat = validate_report(original, expected(original))
        self.assertEqual(stat["games_per_second"], 100)
        self.assertAlmostEqual(stat["paired_se"], math.sqrt(.125 / 999))
        changes = [lambda r: r.update(a="wrong-policy"), lambda r: r.update(pack_checksum="new-pack"),
                   lambda r: r.update(encoder={}), lambda r: r.update(pair_scores=[.5] * 999),
                   lambda r: r["pair_scores"].__setitem__(0, float("nan")),
                   lambda r: r.update(score=.6), lambda r: r.update(paired_se=0),
                   lambda r: r["totals"].update(games=1999), lambda r: r["totals"].update(internal=1),
                   lambda r: r["totals"].update(capped=-1), lambda r: r.update(wall_s=0)]
        for change in changes:
            r = copy.deepcopy(original)
            change(r)
            with self.assertRaises(ValueError):
                validate_report(r, expected(original))

    def test_error_changes_require_identical_decision_buckets(self):
        bucket = dict(name="Cast", n=20, ce=.4, acc=.8)
        r = dict(holdout=dict(n=20, ce=.4, acc=.8, by_kind=[bucket], by_nact=[{**bucket, "name": "2-2"}]))
        candidate = copy.deepcopy(r)
        candidate["holdout"]["by_kind"][0].update(ce=.3, acc=.9)
        result = diagnosis_comparison(candidate, r)
        self.assertAlmostEqual(result["buckets"][0]["ce_delta"], -.1)
        candidate["holdout"]["by_kind"][0]["n"] = 19
        with self.assertRaisesRegex(ValueError, "counts"):
            diagnosis_comparison(candidate, r)

    def test_anchor_gain_pairs_deals_instead_of_pooling_policy_observations(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "reports").mkdir()
            plan = [t for t in tasks() if t["pod"] == "curated10" and t["eval_seed"] == 730000000
                    and t["a"] in ("a1-seed-24", "n64-seed-24") and t["b"] == "deep-format-v18"]
            for task in plan:
                scores = [0, .5, 1, .5] if task["a"].startswith("n64") else [.25, .5, 1, .75]
                path = root / (task["a"] + ".json")
                write_json(path, {"pair_scores": scores})
                write_json(root / "reports" / (task["name"] + ".done.json"),
                           {"report": path.name, "statistics": {**paired(scores), "games_per_second": 100,
                                                                  "capped_games": 0}})
            bucket = dict(name="Cast", n=4, ce=.4, acc=.8)
            diag = {"holdout": dict(n=4, ce=.4, acc=.8, by_kind=[bucket], by_nact=[bucket])}
            diagnoses = {f"{arm}-seed-{seed}": diag for arm in ("a1", "n64", "w4") for seed in (24, 41)}
            result = summarize(root, plan, diagnoses)
            gain = result["matched_anchor_gains"][0]
            self.assertEqual(gain["pairs"], 4)
            self.assertEqual(gain["score"], .125)
            self.assertEqual(gain["paired_se"], paired([.25, 0, 0, .25], null=0)["paired_se"])
            self.assertIn("a1-seed-24", markdown(result))


class ResumeTests(unittest.TestCase):
    def test_success_is_skipped_but_partial_attempts_are_preserved_and_tampering_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "reports").mkdir()
            task = tasks()[0]
            policies = {task["a"]: root / "a.bin", task["b"]: root / "b.bin"}
            args = argparse.Namespace(work=root, actor=root / "actor", repo=root)
            manifest = {"encoder": {"encoding": "test"}}
            partial = root / "reports" / (task["name"] + "-attempt-001.json")
            partial.write_text('{"interrupted":')

            def fake_actor(command, cwd, log, destination):
                log.touch()
                out = Path(command[command.index("--out") + 1] + ".json")
                a, b = (command[command.index(flag) + 1] for flag in ("--a", "--b"))
                write_json(out, report(a, b))
                return 22

            with patch("attention_eval.invoke", side_effect=fake_actor) as actor:
                evaluate_task(task, args, manifest, root / "pack", policies, "pack")
                evaluate_task(task, args, manifest, root / "pack", policies, "pack")
                self.assertEqual(actor.call_count, 1)
                self.assertEqual(partial.read_text(), '{"interrupted":')
                completed = root / "reports" / (task["name"] + "-attempt-002.json")
                completed.write_text("{}")
                with self.assertRaisesRegex(ValueError, "changed"):
                    evaluate_task(task, args, manifest, root / "pack", policies, "pack")

    def test_manifest_drift_and_second_driver_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pin(root / "manifest.json", {"actor": "one"})
            pin(root / "manifest.json", {"actor": "one"})
            with self.assertRaisesRegex(RuntimeError, "changed"):
                pin(root / "manifest.json", {"actor": "two"})
            with exclusive(root / "lock"):
                with self.assertRaises(OSError):
                    with exclusive(root / "lock"):
                        self.fail("second evaluator acquired the lock")

    def test_readiness_requires_final_diagnosis_and_stage_a_completion(self):
        from attention import schedule
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for arm, seed in schedule():
                work = root / f"{arm}-seed-{seed}"
                attempt = work / "attempt-001"
                attempt.mkdir(parents=True)
                write_json(work / "trained.json", {"attempt": attempt.name})
                (attempt / "diagnosis.json").write_text("{}")
            self.assertFalse(ready(root))
            (root / "experiment.log").write_text("ATTENTION STAGE A DONE\n")
            self.assertTrue(ready(root))
            (attempt / "diagnosis.json").unlink()
            self.assertFalse(ready(root))


class StatusTests(unittest.TestCase):
    def test_stale_and_completed_training_and_evaluator_failure_are_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log = root / "experiment.log"
            log.write_text('{"phase":"train-a1-seed-24"}\n')
            now = log.stat().st_mtime
            self.assertEqual(snapshot(root, now=now)["training"]["health"], "active")
            self.assertEqual(snapshot(root, now=now + 181)["training"]["health"], "stale")
            log.write_text("ATTENTION STAGE A DONE\n")
            self.assertEqual(snapshot(root, now=now + 999)["training"]["health"], "complete")
            write_json(root / "status.json", {"updated_unix": now, "state": "failed", "error": "actor failed"})
            self.assertEqual(snapshot(root, root, now=now + 999)["evaluation"]["state"], "failed")
            write_json(root / "status.json", {"updated_unix": now, "state": "running"})
            self.assertEqual(snapshot(root, root, now=now + 181)["evaluation"]["state"], "stale")


if __name__ == "__main__":
    unittest.main()
