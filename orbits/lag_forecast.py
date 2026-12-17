"""Multi-lag extrapolation of the local linear phase model."""

import csv
import numpy as np
from phase_forecast import initial, kernel, coarse
from symmetry import force

FIRST = 22000
GRID = (0.001, 0.002, 0.004)
LAGS = (1, 2, 4, 8, 16, 32, 63)


def forecast(q, p, h):
    # Split 1:2; the two partial kicks have base phase hF/(3u).
    t = (q * q).sum(-1, keepdims=True) + 0.25
    jerk = -p / t**1.5 + 3 * q * (q * p).sum(-1, keepdims=True) / t**2.5
    u = abs(np.spacing(p.astype("f")).astype(float))
    v = abs(np.spacing(q.astype("f")).astype(float))
    x = h * h * jerk / (3 * u)
    y = h * h * force("kepler", q) / v
    s = (q[..., ::-1] * u) ** 2
    d = (p[..., ::-1] * v) ** 2

    def cov(k):
        value = s * (
            kernel(2, 2, k * x)
            + kernel(1, 1, k * x)
            + kernel(2, 1, (k + 1) * x)
            + kernel(1, 2, (k - 1) * x)
        ) + d * kernel(1, 1, k * y)
        return value.sum((0, 2, 3))

    variance = cov(0)
    corr = np.stack([cov(k) / variance for k in range(1, 64)], axis=1)
    vr = 1 + 2 * (corr * (1 - np.arange(1, 64) / 64)).sum(1)
    return np.column_stack((corr[:, np.array(LAGS) - 1], vr))


if __name__ == "__main__":
    q, p = coarse("kepler", *initial(FIRST))
    with open("lags_pred.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["h", "seed", *[f"lag{l}" for l in LAGS], "vr64"])
        for h in GRID:
            for i, values in enumerate(forecast(q, p, h), FIRST):
                w.writerow([h, i, *values])
