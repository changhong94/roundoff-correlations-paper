"""FP32 storage, FP64 force and diagnostics. Thirty independent replicas per arm."""

import csv
import numpy as np
from scale_split import PAIRS


def force(name, q):
    if name == "chain":
        r = np.roll(q, -1, axis=1) - q
        tension = r + 0.25 * r**3
        return tension - np.roll(tension, 1, axis=1)
    if name == "harmonic":
        return -q
    if name == "quartic":
        return -q * (q * q).sum(axis=-1, keepdims=True)
    if name == "kepler":
        return -q / ((q * q).sum(axis=-1, keepdims=True) + 0.25) ** 1.5
    raise ValueError(name)


def invariant(name, q, p):
    if name == "chain":
        return p.sum(axis=1)
    return q[:, :, 0] * p[:, :, 1] - q[:, :, 1] * p[:, :, 0]


def weights(name, q, p):
    # u^2 / 12 for a uniform phase in each local binade.
    spacing = lambda x: np.spacing(x.astype(np.float32)).astype(float) ** 2 / 12
    if name == "chain":
        return spacing(p).sum(axis=(1, 2)), np.zeros(len(q))
    return (
        (q[:, :, ::-1] ** 2 * spacing(p)).sum(axis=(1, 2)),
        (p[:, :, ::-1] ** 2 * spacing(q)).sum(axis=(1, 2)),
    )


def rounded(x):
    return x.astype(np.float32).astype(float)


def simulate(name, a, b, steps=4096, h=0.001, first=12000):
    seeds = range(first, first + 30)
    q, p = np.stack(
        [
            np.random.default_rng(s).normal(size=(2, 16, 1 if name == "chain" else 2))
            for s in seeds
        ],
        axis=1,
    )
    q, p = rounded(q), rounded(p)
    f = a / (a + b)
    acc = force(name, q)
    last = invariant(name, q, p)
    S = D = 0
    series = []
    opening = []
    closing = []
    for k in range(steps):
        if k % 16 == 0:
            s, d = weights(name, q, p)
            S, D = S + s, D + d
        if not k or b:
            p = rounded(p + h * (1 - f if k else 0.5) * acc)
        opening.append(invariant(name, q, p) - last)
        q = rounded(q + h * p)
        acc = force(name, q)
        middle = invariant(name, q, p)
        p = rounded(p + h * f * acc)
        g = invariant(name, q, p + h * (0.5 - f) * acc)
        closing.append(g - middle)
        series.append(g - last)
        last = g
    z = np.stack(series)
    sq = (z * z).sum(axis=(0, 2))
    lag = (z[1:] * z[:-1]).sum(axis=(0, 2))
    blocks = z.reshape(-1, 64, 30, z.shape[-1]).sum(axis=1)
    x, y = np.array(closing[:-1]), np.array(opening[1:])
    inner = lambda a, b: (a * b).sum(axis=(0, 2))
    parts = np.stack([opening, z - np.array(opening) - np.array(closing), closing])
    contributions = np.array([inner(r[:-1], t[1:]) / sq for r in parts for t in parts])
    np.testing.assert_allclose(contributions.sum(axis=0), lag / sq, atol=1e-12)
    xy = inner(x, y)
    xx, yy = inner(x, x), inner(y, y)
    for j, seed in enumerate(seeds):
        yield [
            name,
            seed,
            a,
            b,
            lag[j] / sq[j],
            sq[j],
            (blocks[:, j] ** 2).sum(),
            S[j] / (2 * S[j] + D[j]),
            h,
            xx[j],
            yy[j],
            xy[j],
            *contributions[:, j],
        ]


def locked(steps=256):
    # H = (p1^2+p2^2)/2 - F(q1-q2). Opposing constant forces.
    p = np.array([1.5, 3.0])
    u = 2.0**-23
    history = [p.sum()]
    for _ in range(steps):
        for _ in range(2):
            p = rounded(p + np.array([0.75 * u, -0.75 * u]))
        history.append(p.sum())
    return np.diff(history)


if __name__ == "__main__":
    with open("symmetry.csv", "x", buffering=1) as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            "system,seed,a,b,rho,sq,block,weight,h,xx,yy,xy,oo,od,oc,do,dd,dc,co,cd,cc".split(
                ","
            )
        )
        for name in ("chain", "harmonic", "quartic", "kepler"):
            for a, b in PAIRS:
                w.writerows(simulate(name, a, b))
                print(name, a, b, flush=True)
    np.testing.assert_array_equal(locked(), np.full(256, 2.0**-22))
