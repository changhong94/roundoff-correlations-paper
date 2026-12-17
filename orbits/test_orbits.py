import unittest
import numpy as np
from symmetry import force
from phase_forecast import initial, coarse, kernel, predict, SYSTEMS
from phase_probe import probe
from orbit_tests import step, COEFFICIENTS
from universal_stats import theory


class Phase(unittest.TestCase):
    def test_axis(self):
        for name in SYSTEMS:
            q, p = coarse(name, *initial(20000, 3))
            np.testing.assert_allclose(
                force(name, q), np.stack([force(name, x) for x in q])
            )
            both = predict(name, q, p, 0.001, 1, 2)
            for i in range(3):
                x, y = q[:, i : i + 1], p[:, i : i + 1]
                np.testing.assert_allclose(predict(name, x, y, 0.001, 1, 2)[0], both[i])
                if name == "kepler":
                    np.testing.assert_allclose(
                        probe(x, y, 0.001, 1, 2)[0], probe(q, p, 0.001, 1, 2)[i]
                    )

    def test_kernel(self):
        x = (np.arange(600000) + 0.5) / 600000
        for m, n in ((1, 2), (3, 5), (2, 2), (2, 4)):
            if m != n and m != 2:
                self.assertAlmostEqual(kernel(m, n, 0), theory(m, n))
            for d in (0, 0.037, -0.114):
                e = lambda t: np.rint(t) - t
                self.assertAlmostEqual(
                    kernel(m, n, d), 12 * np.mean(e(m * x) * e(n * (x + d))), places=8
                )

    def test_order(self):
        # Softened circular orbit with unit radius.
        w = 1.25 ** (-0.75)
        for name, (edge, stages) in COEFFICIENTS.items():
            errors = []
            for n in (16, 32):
                q, p = np.array([1.0, 0.0]), np.array([0.0, w])
                boundary = "D" if name == "dkd" else "K"
                for i in range(n):
                    for op, c in [(boundary, edge), *stages, (boundary, edge)]:
                        q, p = step(q, p, op, c / n, lambda x: x)
                errors.append(np.linalg.norm(q - [np.cos(w), np.sin(w)]))
            self.assertAlmostEqual(
                np.log2(errors[0] / errors[1]),
                4 if name == "yoshida" else 2,
                delta=0.05,
            )


class StagePredictions(unittest.TestCase):
    def test_translated_symmetry(self):
        for m, n in [(1, 2), (3, 5), (4, 2), (3, 3)]:
            x = np.linspace(-1, 1, 4097)
            np.testing.assert_allclose(kernel(m, n, x), kernel(n, m, -x), atol=1e-13)
            slope = abs(np.diff(kernel(m, n, x)) / np.diff(x))
            self.assertLessEqual(slope.max(), 6 * np.gcd(m, n) + 1e-9)

    def test_stage_reduction(self):
        from composition_forecast import moments
        from lag_forecast import forecast

        q, p = coarse("kepler", *initial(60000, 3))
        for h in (0.0005, 0.001, 0.004):
            for a, b in ((1, 1), (1, 2), (3, 5)):
                explicit = predict("kepler", q, p, h, a, b)
                full = moments(q, p, h, "verlet", a, b)
                np.testing.assert_allclose(full, explicit[:, 0], atol=1e-11)
            np.testing.assert_allclose(
                forecast(q, p, h)[:, 0],
                predict("kepler", q, p, h, 1, 2)[:, 0],
                atol=1e-11,
            )

    def test_boundary_split_at_variable_steps(self):
        for method, (edge, stages) in COEFFICIENTS.items():
            op = "D" if method == "dkd" else "K"
            grid = np.linspace(0.001, 0.005, 10)
            q, p = initial(10000, 2)
            x, v = q, p
            f = 1 / 3
            for j, h in enumerate(grid):
                for kind, c in [(op, edge), *stages, (op, edge)]:
                    q, p = step(q, p, kind, h * c, lambda a: a)
                left = edge * h if j == 0 else edge * (h + grid[j - 1]) * (1 - f)
                right = edge * (h + grid[(j + 1) % len(grid)]) * f
                x, v = step(x, v, op, left, lambda a: a)
                for kind, c in stages:
                    x, v = step(x, v, kind, c * h, lambda a: a)
                x, v = step(x, v, op, right, lambda a: a)
                z = step(x, v, op, h * edge - right, lambda a: a)
                np.testing.assert_allclose(z, (q, p), atol=1e-13, rtol=0)
