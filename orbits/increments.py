"""Resolve the discrete Gauss defect along each actual kick and drift."""

import csv
import sys
import numpy as np
from ensemble import initial, gram_force, comm, Device


def charge(q, p):
    return comm(q, p).sum(axis=0)


def trace(mode, n, seed, steps=4096):
    dt = 0.001
    half = dt / 2
    q = initial(n, seed)
    v = np.zeros_like(q)
    if mode == "cpu":
        a = gram_force(q)
    else:
        if mode.startswith("cuda"):
            from cuda_audit import CudaAudit

            dev = CudaAudit(q, mode)
        else:
            dev = Device(q, mode)
        q, v = dev.snapshot()
        a = dev.download(dev.a)
    increments = np.empty((steps, 4, n, n), complex)
    end = np.empty((steps, n, n), complex)
    for i in range(steps):
        if mode == "cpu":
            mid = v + half * a
            y = q + dt * mid
            b = gram_force(y)
            p = mid + half * b
        else:
            for speed, f in zip(dev.v, dev.a):
                speed.add_(f, alpha=half)
            mid = dev.download(dev.v)
            for x, speed in zip(dev.q, dev.v):
                x.add_(speed, alpha=dt)
            dev.a = dev.evaluate()
            for speed, f in zip(dev.v, dev.a):
                speed.add_(f, alpha=half)
            y, p = dev.snapshot()
            b = dev.download(dev.a)
        # The FP64 audit has a floor for the CPU trajectory. Long double
        # makes the decomposition independent of the integration precision.
        x0, x1, u0, u1, m, f0, f1 = [
            arr.astype(np.clongdouble if mode in ("cpu", "cuda64") else np.complex128)
            for arr in (q, y, v, p, mid, a, b)
        ]
        increments[i] = [
            half * (charge(x0, f0) + charge(x1, f1)),
            charge(x0, (m - u0) - half * f0),
            charge((x1 - x0) - dt * m, m),
            charge(x1, (u1 - m) - half * f1),
        ]
        end[i] = charge(x1, u1)
        q, v, a = y, p, b
    return increments, end


def analyze(mode, seed, writer):
    pieces, end = trace(mode, 8, seed)
    inc = pieces.sum(axis=1)
    residual = np.linalg.norm(inc.sum(axis=0) - end[-1]) / np.linalg.norm(end[-1])
    if residual > 0.01:
        raise ValueError(residual)
    # Split force error from update errors; retain covariance cross terms.
    flat = inc.reshape(len(inc), -1)
    data = {
        "closure": residual,
        "total_sq": np.vdot(inc, inc).real,
        "end_sq": np.vdot(end[-1], end[-1]).real,
    }
    for j, name in enumerate(("force", "kick1", "drift", "kick2")):
        value = pieces[:, j]
        data[name] = np.vdot(value, inc).real / data["total_sq"]
        data[name + "_sq"] = np.vdot(value, value).real
        data[name + "_end_sq"] = np.linalg.norm(value.sum(axis=0)) ** 2
    previous = pieces[:-1, 3]
    following = pieces[1:, 1]
    data["adjacent_kicks"] = np.vdot(previous, following).real / data["total_sq"]
    data["kick_cosine"] = np.vdot(previous, following).real / (
        np.linalg.norm(previous) * np.linalg.norm(following)
    )
    for lag in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        data[f"ac{lag}"] = np.vdot(flat[lag:], flat[:-lag]).real / data["total_sq"]
    for size in (1, 4, 16, 64, 256, 1024):
        block = flat.reshape(-1, size, flat.shape[1]).sum(axis=1)
        data[f"variance_ratio{size}"] = np.vdot(block, block).real / data["total_sq"]
    for name, value in data.items():
        writer.writerow([mode, seed, name, value])


if __name__ == "__main__":
    mode = sys.argv[1]
    with open(f"increments_{mode}.csv", "x", buffering=1) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mode", "seed", "metric", "value"])
        for seed in range(2000, 2030):
            analyze(mode, seed, writer)
