"""Streaming Gauss increments. Device FP32 evolution, FP64 diagnostics."""

import csv
import sys
import numpy as np
from warm import state, setup, charge

PAIRS = [(1, 1), (1, 2), (1, 3), (2, 3), (3, 5), (513, 511), (1, 0)]


def study(backend, n, batch, steps, indices, first=11000, pool=None):
    assert steps % 64 == 0 and backend in ("cuda32", "fp32")
    seeds = range(first, first + batch)
    states = (
        pool.starmap(state, [(n, s) for s in seeds])
        if pool
        else (state(n, s) for s in seeds)
    )
    q, v = map(np.stack, zip(*states))
    del states
    h = 0.001
    for index in indices:
        a, b = PAIRS[index]
        f = a / (a + b)
        dev = setup(q, v, backend)
        if backend == "cuda32":
            import torch

            def sample(c):
                def download(pair):
                    return torch.complex(pair[0].double(), pair[1].double())

                x = download(dev.q)
                p = download(dev.v)
                if c:
                    p = p + c * download(dev.a)
                z = x.reshape(batch, -1, n).mH @ p.reshape(batch, -1, n)
                return z - z.mH

            def dot(x, y):
                return (x.conj() * y).real.sum(dim=(1, 2))

            host = lambda x: x.cpu().numpy()
        else:

            def sample(c):
                x, p = dev.snapshot()
                if c:
                    p += c * dev.download(dev.a)
                return charge(x, p)

            def dot(x, y):
                return (x.conj() * y).real.sum(axis=(1, 2))

            host = np.asarray
        last = sample(0)
        x, p = dev.snapshot()
        np.testing.assert_allclose(host(last), charge(x, p), atol=1e-12)
        old = block = last * 0
        sq = lag = blocks = 0
        for step in range(steps):
            for x, p, acc in zip(dev.q, dev.v, dev.a):
                if not step or b:
                    p.add_(acc, alpha=h * (1 - f) if step else h / 2)
                x.add_(p, alpha=h)
            dev.a = dev.evaluate()
            for p, acc in zip(dev.v, dev.a):
                p.add_(acc, alpha=h * f)
            g = sample(h * (0.5 - f))
            inc = g - last
            sq = sq + dot(inc, inc)
            lag = lag + dot(inc, old)
            block = block + inc
            if (step + 1) % 64 == 0:
                blocks = blocks + dot(block, block)
                block = block * 0
            old, last = inc, g
        rows = np.stack([host(x) for x in (lag / sq, sq, blocks)], axis=1)
        assert np.isfinite(rows).all()
        suffix = "" if first == 11000 else f"_{first}"
        with open(f"largekick_{backend}_{n}_{index}{suffix}.csv", "x") as stream:
            w = csv.writer(stream, lineterminator="\n")
            w.writerow("seed,n,steps,a,b,rho,sq,block".split(","))
            for s, row in zip(seeds, rows):
                w.writerow([s, n, steps, a, b, *row])
        print(n, a, b, rows[:, 0].mean(), flush=True)


if __name__ == "__main__":
    backend, n, batch, steps, *indices = sys.argv[1:]
    study(
        backend,
        int(n),
        int(batch),
        int(steps),
        list(map(int, indices)) or range(len(PAIRS)),
    )
