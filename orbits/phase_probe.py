"""Two-step angular impulse forecast using deterministic phases on a coarse orbit."""

import csv
import numpy as np
from phase_forecast import initial, coarse, force, predict, PAIRS, STEPS
from symmetry import rounded

FIRST = 17000


def cross(q, p):
    return q[..., 0] * p[..., 1] - q[..., 1] * p[..., 0]


def probe(q, p, h, a, b):
    # Independent local windows, each with an FP32 lattice origin.
    f = a / (a + b)
    acc = force("kepler", q)
    q = rounded(q)
    # Pilot p is an integer-time momentum. P includes the previous closing kick.
    p = rounded(p + h * (f - 0.5) * acc)
    z = cross(q, p)
    dz = []
    for i in range(2):
        p = rounded(p + h * (1 - f) * force("kepler", q))
        q = rounded(q + h * p)
        p = rounded(p + h * f * force("kepler", q))
        y = cross(q, p)
        dz.append(y - z)
        z = y
    x, y = dz
    return 2 * (x * y).sum((0, 2)) / ((x * x + y * y).sum((0, 2)))


if __name__ == "__main__":
    with open("probe.csv", "x") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow("h,a,b,seed,probe,pred,static".split(","))
        q, p = coarse("kepler", *initial(FIRST))
        for h in STEPS:
            for a, b in PAIRS:
                pilot = probe(q, p, h, a, b)
                kernel = predict("kepler", q, p, h, a, b)
                for i, value in enumerate(pilot):
                    w.writerow([h, a, b, FIRST + i, value, *kernel[i, :2]])
