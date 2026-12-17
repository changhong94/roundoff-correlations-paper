"""Paired orbit strata, variable mesh perturbation, and alternative compositions."""

import csv
import sys
import numpy as np
from phase_forecast import initial
from symmetry import invariant, force, rounded

FIRST = 16000
TRIALS = 60
METHODS = ("verlet", "jitter", "dkd", "yoshida", "minimum_norm")
W = 1 / (2 - 2 ** (1 / 3))
L = 0.1931833275037836
COEFFICIENTS = {
    "verlet": (0.5, [("D", 1.0)]),
    "jitter": (0.5, [("D", 1.0)]),
    "dkd": (0.5, [("K", 1.0)]),
    "yoshida": (
        W / 2,
        [("D", W), ("K", (1 - W) / 2), ("D", 1 - 2 * W), ("K", (1 - W) / 2), ("D", W)],
    ),
    "minimum_norm": (L, [("D", 0.5), ("K", 1 - 2 * L), ("D", 0.5)]),
}


def step(q, p, kind, c, cast=rounded):
    if kind == "D":
        return cast(q + c * p), p
    return q, cast(p + c * force("kepler", q))


def run(method, h, a, b, output, first=FIRST):
    q, p = initial(first, TRIALS)
    energy = (p * p).sum(2) / 2 - 1 / np.sqrt((q * q).sum(2) + 0.25)
    outward = (q * p).sum(2) >= 0
    start = invariant("kepler", q, p)
    g = start
    f = a / (a + b)
    count = round(4.096 / h)
    edge, stages = COEFFICIENTS[method]
    kind = "D" if method == "dkd" else "K"
    grid = np.full((count, TRIALS, 1, 1), h)
    if method == "jitter":
        grid *= np.random.default_rng(21).uniform(0.9, 1.1, grid.shape)
        grid *= 4.096 / grid.sum(axis=0)
    lag = sq = shared = prev = old = xx = yy = 0.0
    for i, t in enumerate(grid):
        left = (grid[i - 1] + t) * edge * (1 - f) if i else t * edge
        right = (t + grid[(i + 1) % count]) * edge * f
        q, p = step(q, p, kind, left)
        o = invariant("kepler", q, p) - g
        for op, c in stages:
            q, p = step(q, p, op, c * t)
        m = invariant("kepler", q, p)
        q, p = step(q, p, kind, right)
        # Read the charge at the integer time, without modifying the stored state.
        z = invariant("kepler", *step(q, p, kind, t * edge - right, lambda x: x))
        inc = z - g
        lag += inc * prev
        sq += inc * inc
        shared += o * old
        if i:
            xx += old * old
            yy += o * o
        old = z - m
        g, prev = z, inc
    for j in range(TRIALS):
        for k in range(16):
            output.writerow(
                [
                    method,
                    h,
                    a,
                    b,
                    first + j,
                    k,
                    energy[j, k],
                    int(outward[j, k]),
                    sq[j, k],
                    lag[j, k],
                    shared[j, k],
                    xx[j, k],
                    yy[j, k],
                ]
            )


if __name__ == "__main__":
    method = METHODS[int(sys.argv[1])]
    with open("mechanism_" + method + ".csv", "x") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            "method,h,a,b,seed,orbit,energy,outward,sq,lag,shared,xx,yy".split(",")
        )
        for h in (0.001, 0.004):
            for a, b in [(1, 2), (1, 1), (1, 3)]:
                run(method, h, a, b, w)
                stream.flush()
