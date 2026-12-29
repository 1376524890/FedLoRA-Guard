"""Algebraic regression tests. No checkpoint or GPU performance claims."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.e12.audit import RUNS, SOURCE
from scripts.e12.tasks.budget_math import bounds, closest_exact, split_schedule


class BudgetTests(unittest.TestCase):
    def test_archived_bounds(self):
        # Other exploratory runs share construct/. Use the same frozen cohort as audit.py.
        summary = json.loads((SOURCE / "wp3_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(summary), RUNS)
        self.assertEqual(len(RUNS), 5)
        for tag in RUNS:
            with self.subTest(run=tag):
                path = SOURCE / "construct" / tag / "result.json"
                result = json.loads(path.read_text(encoding="utf-8"))
                lengths = result["geometry"]["normal_upload_delta_F_norms"]
                self.assertEqual(len(lengths), 10)
                cap = max(lengths)
                self.assertAlmostEqual(result["R_T"], 2 * cap, places=11)
                row, = [i for i in result["history"] if i["iter"] == result["used_best_iter"]]
                metrics = bounds(row["T_norm"], cap, 0.)
                self.assertEqual(metrics["min_sum_error"], 0.)
                self.assertIsNone(metrics["min_relative_to_U_minus_G00"])
                expected = ("distinct_possible" if tag == "hist_dolly_s2026_r60"
                            else "identical_only")
                self.assertEqual(metrics["exact_geometry"], expected)

    def test_reported_ratios(self):
        # Dimensionless ratios in the 2026-12-30 E12 report, precision limited to 0.001.
        for ratio in (1.583, 1.520, 1.574, 1.530, 1.626, 1.562):
            metrics = bounds(2 * ratio, 1., 0.)
            self.assertEqual(metrics["exact_geometry"], "impossible")
            self.assertAlmostEqual(metrics["min_relative_to_T"], 1 - 1 / ratio)

    def test_projection_identities(self):
        # Theorems on the two coordinate axes, not experimental runs.
        x, y = np.eye(2)
        self.assertIsNone(closest_exact(3*x, x, y, 1))
        for target, first, second, expected in (
                (2*x, y, -y, x), (0*x, 2*y, -2*y, y),
                (x+y, x, y, x), (x, 2*x, -2*x, x),
                (x, 2*y, -2*y, x/2 + np.sqrt(.75)*y)):
            a, b = closest_exact(target, first, second, 1)
            np.testing.assert_allclose(a, expected, atol=1e-13)
            np.testing.assert_allclose(a + b, target, atol=1e-13)
            self.assertLessEqual(max(np.linalg.norm(a), np.linalg.norm(b)), 1+1e-13)

    def test_partition(self):
        order = list(range(40))
        u, v = (split_schedule(order, block=k) for k in (1, 2))
        for pair in (u, v):
            self.assertEqual(sorted(pair[0] + pair[1]), order)
            for client in pair:
                self.assertEqual(len(client), 20)
                self.assertEqual(sum(i < 20 for i in client), 10)
        self.assertEqual(len(set(u[0]) & set(v[0])), 10)
        with self.assertRaises(ValueError):
            split_schedule(order[:-1])


if __name__ == "__main__":
    unittest.main()
