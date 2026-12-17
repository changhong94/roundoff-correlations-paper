"""Fast CPU checks independent of the saved trajectories."""

import unittest
import numpy as np
from controls import force, measure, charge
from constraints import project_velocity
from ensemble import initial, gram_force, diagnostics
from increments import trace


class GaussChecks(unittest.TestCase):
    def test_batched_force_and_energy(self):
        q = np.stack([initial(5, seed) for seed in (1, 2)])
        v = q[:, ::-1]
        h = measure(q, v)[0]
        for j, a in enumerate(force(q)):
            np.testing.assert_allclose(a, gram_force(q[j]), atol=1e-13)
            self.assertAlmostEqual(h[j], diagnostics(q[j], v[j])[0], places=10)
        np.testing.assert_allclose(charge(q, force(q)), 0, atol=1e-12)

    def test_projection(self):
        q, v = initial(6, 11), initial(6, 12)
        p = project_velocity(q, v)
        self.assertLess(np.linalg.norm(charge(q[None], p[None])), 1e-8)
        self.assertAlmostEqual(np.vdot(v - p, p).real, 0, places=8)
        self.assertAlmostEqual(
            np.linalg.norm(v) ** 2 - np.linalg.norm(p) ** 2,
            np.linalg.norm(p - v) ** 2,
            places=8,
        )
        np.testing.assert_allclose(project_velocity(q, q), q, atol=1e-14)

    @unittest.skipUnless(
        np.finfo(np.longdouble).eps < np.finfo(float).eps, "extended precision required"
    )
    def test_every_prefix(self):
        pieces, endpoint = trace("cpu", 4, 3, 128)
        defect = pieces.sum(axis=1).cumsum(axis=0) - endpoint
        self.assertLess(np.linalg.norm(defect) / np.linalg.norm(endpoint), 0.001)

    def test_equivalent_layouts(self):
        q = initial(4, 22)
        v = initial(4, 23)
        y = q.copy()
        p = v + 0.0005 * gram_force(q)
        for _ in range(16):
            v += 0.0005 * gram_force(q)
            q += 0.001 * v
            v += 0.0005 * gram_force(q)
            y += 0.001 * p
            p += 0.001 * gram_force(y)
        np.testing.assert_allclose(y, q, atol=1e-13, rtol=0)
        np.testing.assert_allclose(p - 0.0005 * gram_force(y), v, atol=1e-13, rtol=0)
