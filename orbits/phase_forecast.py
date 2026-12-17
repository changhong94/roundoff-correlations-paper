"""Forecast lag-one angular momentum increments from a coarse FP64 orbit."""

import math
import csv
import numpy as np
from symmetry import force, rounded

SYSTEMS = ("kepler", "harmonic", "quartic")
PAIRS = ((1, 1), (1, 2), (1, 3), (2, 3), (3, 5))
STEPS = (0.0005, 0.001, 0.002, 0.004, 0.008, 0.016)
FIRST = 19000
BATCH = 60


def initial(first=FIRST, count=BATCH):
    return rounded(
        np.stack(
            [
                np.random.default_rng(s).normal(size=(2, 16, 2))
                for s in range(first, first + count)
            ],
            axis=1,
        )
    )


def kernel(m, n, d):
    g = math.gcd(m, n)
    x = ((m + n) / (2 * g) + (m * n / g) * d) % 1
    return (1 - 6 * x * (1 - x)) * g * g / (m * n)


def rk4(name, q, p, h):
    a = force(name, q)
    b = force(name, q + h * p / 2)
    c = force(name, q + h * p / 2 + h * h * a / 4)
    d = force(name, q + h * p + h * h * b / 2)
    return q + h * p + h * h * (a + b + c) / 6, p + h * (a + 2 * b + 2 * c + d) / 6


def coarse(name, q, p, interval=0.032):
    samples = []
    for _ in range(round(4.096 / interval)):
        samples.append(rk4(name, q, p, interval / 2))
        q, p = rk4(name, q, p, interval)
    return np.array(samples).swapaxes(0, 1)


def predict(name, q, p, h, a, b):
    acceleration = force(name, q)
    if name == "kepler":
        t = (q * q).sum(-1, keepdims=True) + 0.25
        jerk = -p / t**1.5 + 3 * q * (q * p).sum(-1, keepdims=True) / t**2.5
    elif name == "harmonic":
        jerk = -p
    elif name == "quartic":
        jerk = -(q * q).sum(-1, keepdims=True) * p - 2 * q * (q * p).sum(
            -1, keepdims=True
        )
    else:
        raise ValueError(name)
    spacing = lambda v: abs(np.spacing(v.astype("f")).astype(float))
    u, v = spacing(p), spacing(q)
    s = (q[..., ::-1] * u) ** 2
    d = (p[..., ::-1] * v) ** 2
    x = h * h * jerk / ((a + b) * u)
    y = h * h * acceleration / v
    total = lambda z: z.sum(axis=(0, 2, 3))
    shared = kernel(a, b, 0)
    power = total(s * (2 + 2 * kernel(b, a, x)) + d)
    lag = total(
        s * (kernel(b, b, x) + kernel(a, a, x) + shared + kernel(b, a, 2 * x))
        + d * kernel(1, 1, y)
    )
    same = total(s * (kernel(b, b, x) + kernel(a, a, x)) + d * kernel(1, 1, y))
    return np.stack(
        [lag / power, total(s) * shared / total(2 * s + d), same / power], axis=1
    )


if __name__ == "__main__":
    with open("forecast.csv", "x") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow("system,h,a,b,seed,pred,static,same".split(","))
        for system in SYSTEMS:
            q, p = coarse(system, *initial())
            for h in STEPS:
                for a, b in PAIRS:
                    for seed, row in enumerate(predict(system, q, p, h, a, b), FIRST):
                        w.writerow([system, h, a, b, seed, *row])
