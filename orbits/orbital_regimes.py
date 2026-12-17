"""Change only the speed of each initial particle relative to its escape speed."""

import csv
import sys
import numpy as np
from phase_forecast import initial, coarse, predict
from symmetry import rounded, force, invariant

FIRST = 23000
SPEEDS = (0.6, 0.95, 1.05, 1.5, 2.0)
GRID = (0.001, 0.002, 0.004)


def start(speed):
    q, p = initial(FIRST)
    escape = np.sqrt(2 / np.sqrt((q * q).sum(-1, keepdims=True) + 0.25))
    return q, rounded(p * speed * escape / np.linalg.norm(p, axis=-1, keepdims=True))


def trial(q, p, h):
    g = invariant("kepler", q, p)
    acc = force("kepler", q)
    old = sq = lag = 0.0
    for i in range(round(4.096 / h)):
        p = rounded(p + h * (2 / 3 if i else 0.5) * acc)
        q = rounded(q + h * p)
        acc = force("kepler", q)
        p = rounded(p + h / 3 * acc)
        z = invariant("kepler", q, p + h / 6 * acc)
        diff = z - g
        lag += (old * diff).sum(1)
        sq += (diff * diff).sum(1)
        g, old = z, diff
    return lag / sq


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("forecast", "actual")
    with open(f"speed_{mode}.csv", "x") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["speed", "h", "seed", mode])
        for speed in SPEEDS:
            q, p = start(speed)
            if mode == "forecast":
                x, v = coarse("kepler", q, p)
            for h in GRID:
                values = (
                    predict("kepler", x, v, h, 1, 2)[:, 0]
                    if mode == "forecast"
                    else trial(q, p, h)
                )
                for i, value in enumerate(values, FIRST):
                    w.writerow([speed, h, i, value])
