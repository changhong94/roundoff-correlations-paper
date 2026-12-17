"""Independent checks from rational cell integrals and scalar orbital arithmetic."""

from fractions import Fraction as F
from math import floor, gcd, sqrt
import csv
from pathlib import Path
from struct import pack, unpack


def direct(m, n, t):
    # Partition at every rounding threshold. Ties have measure zero.
    edges = {F(0), F(1)}
    for r, offset in [(m, 0), (n, t)]:
        for i in range(r):
            edges.add((F(2 * i + 1, 2 * r) - offset) % 1)
    knots = sorted(edges)
    ans = F()
    for lo, hi in zip(knots, knots[1:]):
        x = (lo + hi) / 2
        u = m * x
        v = n * (x + t)
        a = floor(u + F(1, 2)) - u
        b = floor(v + F(1, 2)) - v
        ans += (hi - lo) * (12 * a * b + m * n * (hi - lo) ** 2)
    return ans


def closed(m, n, t):
    g = gcd(m, n)
    r = (F(m + n, 2 * g) + F(m * n, g) * t) % 1
    return F(g * g, m * n) * (1 - 6 * r * (1 - r))


def round32(x):
    return unpack("f", pack("f", x))[0]


def orbit(q, p, h, count):
    # Unconnected scalar implementation at 1:2. Start from integer momentum.
    x, y = q
    u, v = p
    last = x * v - y * u
    prev = sq = lag = 0.0
    for i in range(count):
        w = (x * x + y * y + 0.25) ** 1.5
        c = h * (1 - 1 / 3 if i else 0.5)
        u, v = round32(u + c * (-x / w)), round32(v + c * (-y / w))
        x, y = round32(x + h * u), round32(y + h * v)
        w = (x * x + y * y + 0.25) ** 1.5
        u, v = round32(u + h * (1 / 3) * (-x / w)), round32(v + h * (1 / 3) * (-y / w))
        # Correction parallel to position has zero angular impulse.
        g = x * v - y * u
        delta = g - last
        lag += delta * prev
        sq += delta * delta
        prev, last = delta, g
    return lag, sq


def check():
    import numpy as np
    from phase_forecast import kernel

    cases = 0
    largest = 0.0
    for m, n in [(i, j) for i in range(1, 13) for j in range(1, 13)] + [(513, 511)]:
        for t in (F(), F(1, 8), F(-5, 11), F(7, 9), F(3, 4), F(1, 257), F(23, 16)):
            z = direct(m, n, t)
            assert z == closed(m, n, t)
            largest = max(largest, abs(kernel(m, n, float(t)) - float(z)))
            cases += 1
    assert largest < 1e-12
    # For 1:2 the kick polynomial has an interior minimizer x=3/26.
    for x in [F(i, 800) for i in range(101)] + [F(3, 26)]:
        val = direct(1, 1, x) + direct(2, 2, x) + direct(1, 2, 0) + direct(2, 1, 2 * x)
        assert val == F(6, 13) + 78 * (x - F(3, 26)) ** 2
    print(cases, "exact integral tests; max float discrepancy", largest)
    root = Path(__file__).parent / "results/orbits"
    with (root / "out_kepler.csv").open() as stream:
        expected = {
            int(r["seed"]): float(r["rho"])
            for r in csv.DictReader(stream)
            if (r["h"], r["a"], r["b"]) == ("0.001", "1", "2")
        }
    assert sorted(expected) == list(range(19000, 19060))
    errors = []
    for seed, value in expected.items():
        q, p = np.random.default_rng(seed).normal(size=(2, 16, 2))
        rows = [
            orbit(tuple(map(round32, x)), tuple(map(round32, v)), 0.001, 4096)
            for x, v in zip(q, p)
        ]
        a, b = map(sum, zip(*rows))
        errors.append(abs(a / b - value))
    print(len(errors), "scalar orbit reductions; max absolute discrepancy", max(errors))
    assert max(errors) < 1e-7


if __name__ == "__main__":
    check()
