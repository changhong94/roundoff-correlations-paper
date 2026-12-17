"""Batched NPU trajectories with host FP64 measurements."""

import csv
import sys
import time

import numpy as np
from ensemble import Device, diagnostics, initial
from block_force import batched_force
import torch


class Batch(Device):
    def evaluate(self):
        return batched_force(self.q)


def trajectory(n, seeds, dt, steps, interval, scale=1.0):
    name = f"grid_{n}_{seeds[0]}_{dt}_{steps}_{scale}.csv"
    q = np.stack([initial(n, seed) for seed in seeds]) * scale
    device = Batch(q, "fp32")
    start = time.monotonic()
    with open(name, "x", buffering=1) as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow("seed,step,t,energy,drift,g,r,seconds".split(","))
        for step in range(steps + 1):
            if step:
                device.step(dt)
            if step % 100 == 0:
                torch.npu.synchronize()
            if step % interval:
                continue
            x, v = device.snapshot()
            if not step:
                from ensemble import gram_force

                ref = gram_force(x[0])
                err = np.linalg.norm(
                    device.download(device.a)[0] - ref
                ) / np.linalg.norm(ref)
                if not err < 1e-5:
                    raise ValueError(err)
                base = [diagnostics(a, b)[0] for a, b in zip(x, v)]
            for seed, a, b, h0 in zip(seeds, x, v, base):
                h, g, r = diagnostics(a, b)
                if not np.isfinite(h):
                    raise ValueError("diverged")
                w.writerow(
                    [
                        seed,
                        step,
                        dt * step,
                        h,
                        h / h0 - 1,
                        g,
                        r,
                        time.monotonic() - start,
                    ]
                )


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        n, first, batch, dt, steps, interval, scale = spec.split(":")
        trajectory(
            int(n),
            range(int(first), int(first) + int(batch)),
            float(dt),
            int(steps),
            int(interval),
            float(scale),
        )
