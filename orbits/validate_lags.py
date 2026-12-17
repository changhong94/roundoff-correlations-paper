import csv
import numpy as np
from phase_forecast import initial
from lag_forecast import FIRST, GRID, LAGS
from symmetry import rounded, force, invariant


def measure(h):
    q, p = initial(FIRST)
    f = 1 / 3
    g = invariant("kepler", q, p)
    acc = force("kepler", q)
    inc = []
    for i in range(round(4.096 / h)):
        p = rounded(p + h * (1 - f if i else 0.5) * acc)
        q = rounded(q + h * p)
        acc = force("kepler", q)
        p = rounded(p + h * f * acc)
        last = g
        g = invariant("kepler", q, p + h * (0.5 - f) * acc)
        inc.append(g - last)
    z = np.stack(inc)
    norm = lambda x: x.sum((0, 2))
    q0 = norm(z * z)
    corr = [norm(z[k:] * z[:-k]) / q0 for k in LAGS]
    block = z.reshape(-1, 64, 60, 16).sum(1)
    return np.stack([*corr, norm(block * block) / q0], axis=1)


if __name__ == "__main__":
    with open("lags_true.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["h", "seed", *[f"lag{l}" for l in LAGS], "vr64"])
        for h in GRID:
            for i, row in enumerate(measure(h), FIRST):
                w.writerow([h, i, *row])
