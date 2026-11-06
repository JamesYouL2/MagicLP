import math
import unittest

from ppo_stats import analyze, block_scores, paired


class PairedTests(unittest.TestCase):
    def test_repeating_snapshot_does_not_shrink_uncertainty(self):
        scores = [0, 0.5, 1, 0.5]
        self.assertEqual(paired(block_scores([scores] * 4)), paired(scores))
        with self.assertRaises(ValueError):
            block_scores([scores, scores, scores, [0]])

    def test_symmetric_pairs(self):
        result = paired([0, 1, 0.5, 0.5])
        self.assertEqual(result["score"], 0.5)
        self.assertAlmostEqual(result["paired_se"], math.sqrt(1 / 24))
        self.assertEqual(result["z"], 0)
        self.assertEqual(result["sign_p_one_sided"], 0.75)

    def test_ties_do_not_inflate_sign_test(self):
        result = paired([1] * 6 + [0.5] * 100)
        self.assertEqual(result["sign_p_one_sided"], 1 / 64)
        self.assertEqual(result["ahead"], 6)

    def test_difference_uses_zero_null(self):
        result = paired([0.25, 0, -0.25, 0.5], null=0)
        self.assertEqual(result["score"], 0.125)
        self.assertEqual(result["ahead"], 2)
        self.assertEqual(result["behind"], 1)

    def test_invalid_observations_fail(self):
        for scores in ([1], [0, float("nan")]):
            with self.assertRaises(ValueError):
                paired(scores)

    def test_full_comparison_rejects_missing_data_and_actor_drift(self):
        evidence = {"manifest": {"inputs": {"actor/mlp_actor.exe": "frozen"}},
                    "training_manifests": {str(s): {"input_sha256": {"actor/mlp_actor.exe": "frozen"}} for s in (31, 47)},
                    "runs": []}
        scores = [0, 0.5, 1, 0.5] * 250
        for pod, evals in {"fra-curated10": (730000000, 740000000),
                           "fra-training32": (750000000, 760000000)}.items():
            for seed in (31, 47):
                for evaluation in evals:
                    for opponent in ("deep-format-v18", "quick-blind-v10", "control"):
                        policies = ["ppo-1", "ppo-2", "ppo-3", "ppo-final"]
                        if opponent != "control":
                            policies.append("control")
                        for policy in policies:
                            evidence["runs"].append({"pod": pod, "training_seed": seed,
                                "eval_seed": evaluation, "opponent": opponent, "policy": policy,
                                "report": {"pair_scores": scores, "pairs": 1000, "score": 0.5,
                                           "paired_se": paired(scores)["paired_se"],
                                           "totals": {"games": 2000, "capped": 0}}})
        result = analyze(evidence)
        self.assertEqual(len(result["blocks"]), 24)
        self.assertEqual(result["blocks"][0]["paired_se"], paired(scores)["paired_se"])
        saved = evidence["runs"].pop()
        with self.assertRaises(ValueError):
            analyze(evidence)
        evidence["runs"].append(saved)
        evidence["manifest"]["inputs"]["actor/mlp_actor.exe"] = "changed"
        with self.assertRaisesRegex(ValueError, "Actor changed"):
            analyze(evidence)
