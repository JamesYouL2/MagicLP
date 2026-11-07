"""Standard-library checks for the E7 arms queue."""
import unittest

import ppo_arms


class PlanTests(unittest.TestCase):
    def test_every_report_is_planned_once(self):
        tasks = ppo_arms.plan()
        names = [ppo_arms.name(t) for t in tasks]
        self.assertEqual(len(names), len(set(names)))
        # Per seed and block: 4 arms x (Deep18, quick10, SWA vs final) + 3 arms vs control.
        self.assertEqual(len(tasks), 2 * 4 * 15)

    def test_each_treatment_meets_its_own_seed_control_on_every_block(self):
        tasks = ppo_arms.plan()
        for seed in ppo_arms.SEEDS:
            for arm in ppo_arms.ARMS:
                direct = [(t["pod"], t["eval_seed"]) for t in tasks
                          if t["seed"] == seed and t["a"] == (arm, "final") and t["b"] == ("control", "final")]
                self.assertEqual(direct, [] if arm == "control" else list(ppo_arms.BLOCKS))

    def test_arms_differ_from_control_only_by_their_own_flags(self):
        self.assertEqual(ppo_arms.ARMS["control"], [])
        flags = {a: set(f[::2]) for a, f in ppo_arms.ARMS.items()}
        self.assertEqual(flags["refresh25-uniform"] - flags["refresh25"], {"--uniform-coef"})
        self.assertEqual(flags["aux"], {"--aux-kind", "--aux-hand"})


if __name__ == "__main__":
    unittest.main()
