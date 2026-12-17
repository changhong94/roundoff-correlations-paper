import csv
import sys
import numpy as np
from phase_forecast import FIRST, BATCH, PAIRS, STEPS, SYSTEMS, initial
from symmetry import force, rounded, invariant


def evaluate(name, h, a, b, first=FIRST):
    q, p = initial(first)
    f = a / (a + b)
    z = invariant(name, q, p)
    acc = force(name, q)
    sq = np.zeros(BATCH)
    lag = sq.copy()
    same = sq.copy()
    prev = np.zeros_like(z)
    prior = np.zeros((3, *z.shape))
    for i in range(round(4.096 / h)):
        p = rounded(p + (h * (1 - f) if i else h / 2) * acc)
        o = invariant(name, q, p)
        q = rounded(q + h * p)
        d = invariant(name, q, p)
        acc = force(name, q)
        p = rounded(p + h * f * acc)
        g = invariant(name, q, p + h * (0.5 - f) * acc)
        parts = np.stack([o - z, d - o, g - d])
        delta = g - z
        sq += (delta**2).sum(1)
        lag += (delta * prev).sum(1)
        same += (parts * prior).sum((0, 2))
        prior, prev, z = parts, delta, g
    return np.stack([lag / sq, same / sq], axis=1)


if __name__ == "__main__":
    second = sys.argv[1] == "second"
    first = 17000 if second else FIRST
    name = "kepler" if second else SYSTEMS[int(sys.argv[1])]
    suffix = "_second" if second else ""
    with open("out_" + name + suffix + ".csv", "x", buffering=1) as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow("system,h,a,b,seed,rho,same".split(","))
        for h in STEPS:
            for a, b in PAIRS:
                for seed, row in enumerate(evaluate(name, h, a, b, first), first):
                    w.writerow([name, h, a, b, seed, *row])
