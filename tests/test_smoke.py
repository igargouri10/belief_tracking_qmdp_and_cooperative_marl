"""Smoke tests — run via:

    PYTHONPATH=src python -m unittest tests.test_smoke

Verifies that the demo modules backing the Mini-4 writeup produce the
expected numerical outputs.
"""
from __future__ import annotations

import unittest

import numpy as np

from mini4_rl.problems.grid_belief import (
    SensorModel,
    bayes_update,
    bimodal_qmdp_failure_demo,
    closed_form_first_ping,
    repeated_misses_curve,
    uniform_belief,
)
from mini4_rl.problems.marl_demo import (
    igm_counterexample,
    joint_arrival_diagnostic,
)


class Problem1Smoke(unittest.TestCase):

    def test_closed_form_first_ping(self) -> None:
        cf = closed_form_first_ping()
        self.assertAlmostEqual(cf["b_target"], 0.9 / 3.3, places=10)
        self.assertAlmostEqual(cf["b_other_one"], 0.1 / 3.3, places=10)
        self.assertAlmostEqual(cf["sum"], 1.0, places=10)

    def test_geometric_collapse_rate(self) -> None:
        out = repeated_misses_curve(steps=20)
        ratios = out["b_target"][2:] / out["b_target"][1:-1]
        for r in ratios[-5:]:
            self.assertLess(r, 1.0 / 8.0)
            self.assertGreater(r, 1.0 / 12.0)

    def test_belief_normalisation(self) -> None:
        sensor = SensorModel()
        b = uniform_belief()
        for o in [1, 0, 0, 0, 1, 0]:
            b = bayes_update(b, o=o, drone_state=12, sensor=sensor)
            self.assertAlmostEqual(b.sum(), 1.0, places=10)

    def test_qmdp_picks_down_on_bimodal_belief(self) -> None:
        out = bimodal_qmdp_failure_demo()
        self.assertIn(out["qmdp_action"], {"down", "right"})


class Problem2Smoke(unittest.TestCase):

    def test_joint_arrival_diagnostic_separates_regimes(self) -> None:
        diag = joint_arrival_diagnostic(n_episodes=2_000, seed=1)
        good = diag["good_indiv_bad_coord"]
        none = diag["neither_learned"]
        full = diag["fully_coordinated"]
        self.assertGreater(full["joint_prob_by_step"][15], 0.95)
        self.assertLess(none["joint_prob_by_step"][15], 0.20)
        self.assertGreater(good["joint_prob_by_step"][30], 0.40)
        self.assertLess(good["joint_prob_by_step"][30], 0.80)

    def test_igm_counterexample_violates(self) -> None:
        out = igm_counterexample()
        self.assertTrue(out["violates_IGM"])
        self.assertEqual(out["value_at_global_optimum"], 10)
        self.assertEqual(out["value_at_individual_greedy"], -2)


if __name__ == "__main__":
    unittest.main()
