import unittest
import numpy as np
from symmetry import locked, force, invariant, simulate
from universal_stats import theory, PAIRS


class Transfer(unittest.TestCase):
    def test_parity(self):
        for a, b in PAIRS:
            if b:
                # Stratify on a common grid so all jumps fall on cell boundaries.
                x = (np.arange(2 * a * b * 10) + 0.5) / (2 * a * b * 10)
                e = lambda t: np.rint(t) - t
                # Integrate the piecewise quadratic with the midpoint correction.
                r = 12 * np.mean(e(a * x) * e(b * x)) + a * b / len(x) ** 2
                self.assertAlmostEqual(r, theory(a, b), places=10)

    def test_linear_growth(self):
        np.testing.assert_array_equal(locked().cumsum(), np.arange(1, 257) * 2.0**-22)

    def test_subflows(self):
        for name in ["harmonic", "kepler", "quartic", "chain"]:
            q, p = np.random.default_rng(13).normal(
                size=(2, 5, 16, 1 if name == "chain" else 2)
            )
            g = invariant(name, q, p)
            np.testing.assert_allclose(invariant(name, q + 0.25 * p, p), g, atol=1e-12)
            np.testing.assert_allclose(
                invariant(name, q, p + 0.25 * force(name, q)), g, atol=1e-12
            )
            for row in simulate(name, 1, 2, 64):
                self.assertAlmostEqual(row[4], sum(row[-9:]), places=11)
