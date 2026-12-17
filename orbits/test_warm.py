import unittest
import numpy as np
from warm import state, measure, charge
from ensemble import gram_force


class WarmChecks(unittest.TestCase):
    def test_state(self):
        for ratio in (0.25, 2.0, 8.0):
            q, v = state(8, 8001, ratio)
            for x in (q, v):
                np.testing.assert_allclose(x, x.conj().swapaxes(-2, -1), atol=1e-13)
                np.testing.assert_allclose(np.trace(x, axis1=1, axis2=2), 0, atol=1e-13)
            h, k, *_ = measure(q[None], v[None])
            self.assertAlmostEqual((k / (h - k))[0], ratio, places=12)
            self.assertLess(
                np.linalg.norm(charge(q[None], v[None])) / h[0] ** 0.75, 1e-9
            )

    def test_map(self):
        q, v = state(5, 8000)
        h = 0.001
        p = v + h / 2 * gram_force(q)
        for f in [1.0, 0.5, 0.25, 1 / 3, 2 / 5, 3 / 8, 513 / 1024]:
            y = q.copy()
            u = p.copy()
            for _ in range(32):
                y += h * u
                a = gram_force(y)
                u += h * f * a
                integer = u + h * (0.5 - f) * a
                u += h * (1 - f) * a
            if f == 1.0:
                reference = y, integer
            else:
                np.testing.assert_allclose((y, integer), reference, atol=1e-13, rtol=0)

    def test_scalar_correlation(self):
        x = (np.arange(120000) + 0.5) / 120000
        for a, b in [(1, 1), (1, 2), (1, 3), (2, 3), (3, 5), (1, 4), (1, 5)]:
            e = lambda y: np.rint(y) - y
            measured = 12 * np.mean(e(a * x) * e(b * x))
            self.assertAlmostEqual(
                measured, (1 if a * b % 2 else -0.5) / (a * b), places=7
            )
