"""FP32 storage, FP64 force and diagnostics. Thirty independent replicas per arm."""

import csv
import numpy as np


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



def rounded(x):
    return x.astype(np.float32).astype(float)
