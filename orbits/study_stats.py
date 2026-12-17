"""Seed-level statistics; repeat resampling across matched trajectories only."""

from pathlib import Path
import numpy as np
import csv



def read(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf8")


def ci(x):
    x = np.asarray(x)
    if x.size == 1:
        return (x.item(), "", "")
    indices = np.random.default_rng(612).integers(0, len(x), (10000, len(x)))
    return (x.mean(), *np.percentile(x[indices].mean(axis=1), [2.5, 97.5]))


