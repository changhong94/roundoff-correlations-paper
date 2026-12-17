"""External arithmetic check with NumPy float32 forces, products and additions."""

import csv
import numpy as np
from phase_forecast import initial, coarse, predict, PAIRS, STEPS
from symmetry import force, invariant

FIRST = 24000


def evolve(x, v, h, a, b):
    q, p = x.astype("f"), v.astype("f")
    f = a / (a + b)
    g = invariant("kepler", x, v)
    sq = lag = old = 0.0
    acc = force("kepler", q)
    for k in range(round(4.096 / h)):
        p += np.float32(h * (1 - f if k else 0.5)) * acc
        q += np.float32(h) * p
        acc = force("kepler", q)
        p += np.float32(h * f) * acc
        z = invariant(
            "kepler",
            q.astype(float),
            p.astype(float) + h * (0.5 - f) * acc.astype(float),
        )
        inc = z - g
        sq += (inc * inc).sum(1)
        lag += (inc * old).sum(1)
        old, g = inc, z
    assert acc.dtype == np.float32
    return lag / sq


if __name__ == "__main__":
    import sys

    mode = sys.argv[1]
    assert mode in ("forecast", "actual")
    x, v = initial(FIRST)
    with open(f"native_{mode}.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["h", "a", "b", "seed", mode])
        if mode == "forecast":
            q, p = coarse("kepler", x, v)
        for h in STEPS:
            for a, b in PAIRS:
                z = (
                    predict("kepler", q, p, h, a, b)[:, 0]
                    if mode == "forecast"
                    else evolve(x, v, h, a, b)
                )
                for seed, val in enumerate(z, FIRST):
                    w.writerow([h, a, b, seed, val])
