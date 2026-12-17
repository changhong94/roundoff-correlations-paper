"""Apply a translated sawtooth kernel to commensurate stage pairs."""

import csv
from fractions import Fraction
import numpy as np
from phase_forecast import initial, coarse, kernel
from orbit_tests import COEFFICIENTS
from symmetry import force

FIRST = 21000
ARMS = ("verlet", "dkd", "minimum_norm", "yoshida")
GRID = (0.0005, 0.001, 0.002, 0.004)


def stages(method, a, b):
    edge, inner = COEFFICIENTS[method]
    outer = "D" if method == "dkd" else "K"
    parts = [(outer, edge * 2 * b / (a + b)), *inner, (outer, edge * 2 * a / (a + b))]
    clock = {"D": 0.0, "K": 0.0}
    for op, c in parts:
        yield op, c, clock["D" if op == "K" else "K"]
        clock[op] += c


def moments(q, p, h, method, a, b):
    t = (q * q).sum(-1, keepdims=True) + 0.25
    jerk = -p / t**1.5 + 3 * q * (q * p).sum(-1, keepdims=True) / t**2.5
    seq = list(stages(method, a, b))
    power = []
    for lag in (0, 1):
        total = 0
        for op, field, vel, deriv in [
            ("K", q, p, jerk),
            ("D", p, q, force("kepler", q)),
        ]:
            u = abs(np.spacing(vel.astype("f")).astype(float))
            shear = h * h * deriv / u
            weight = (field[..., ::-1] * u) ** 2
            csum = 0
            for kind, c, r in seq:
                if kind != op:
                    continue
                for kind2, d, s in seq:
                    if kind2 != op:
                        continue
                    ratio = abs(c / d)
                    rational = Fraction(ratio).limit_denominator(32)
                    if abs(float(rational) - ratio) > 1.0e-12:
                        continue
                    m, n = rational.numerator, rational.denominator
                    offset = abs(c) / m * (lag + s - r)
                    csum += np.sign(c * d) * kernel(m, n, offset * shear)
            total += (csum * weight).sum(axis=(0, 2, 3))
        power.append(total)
    assert (power[0] > 0).all()
    return power[1] / power[0]


if __name__ == "__main__":
    q, p = coarse("kepler", *initial(FIRST))
    with open("stage_predictions.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method", "h", "a", "b", "seed", "pred"])
        for method in ARMS:
            for h in GRID:
                for b in (1, 2, 3):
                    z = moments(q, p, h, method, 1, b)
                    for seed, rho in enumerate(z, FIRST):
                        w.writerow([method, h, 1, b, seed, rho])
