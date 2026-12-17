"""Equal-step composition checks, not equal-time performance comparisons."""

import csv
import sys
import numpy as np
from warm import state, setup, charge
from orbit_tests import COEFFICIENTS


def run(method, a, b):
    q, p = map(np.stack, zip(*(state(32, s) for s in range(18000, 18030))))
    dev = setup(q, p, "fp32")
    last = charge(*dev.snapshot())
    h = 0.001
    f = a / (a + b)
    edge, stages = COEFFICIENTS[method]
    boundary = "D" if method == "dkd" else "K"

    def apply(op, c):
        if op == "K":
            for u, v in zip(dev.v, dev.a):
                u.add_(v, alpha=c)
        else:
            for u, v in zip(dev.q, dev.v):
                u.add_(v, alpha=c)
            dev.a = dev.evaluate()

    sq = lag = previous = 0.0
    for j in range(1024):
        apply(boundary, h * edge * (2 * (1 - f) if j else 1))
        for op, c in stages:
            apply(op, h * c)
        apply(boundary, h * edge * 2 * f)
        x, p = dev.snapshot()
        if boundary == "D":
            x += h * edge * (1 - 2 * f) * p
        else:
            p += h * edge * (1 - 2 * f) * dev.download(dev.a)
        current = charge(x, p)
        y = current - last
        sq += (abs(y) ** 2).sum((1, 2))
        lag += (y.conj() * previous).real.sum((1, 2))
        last, previous = current, y
    with open(f"composition_{method}_{a}_{b}.csv", "x") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["method", "a", "b", "seed", "rho"])
        for seed, value in enumerate(lag / sq, 18000):
            writer.writerow([method, a, b, seed, value])
    print(method, a, b, (lag / sq).mean(), flush=True)


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        name, b = spec.split(":")
        run(name, 1, int(b))
