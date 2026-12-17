"""Nonzero constrained velocities and paired physics / cost measurements."""

import csv
import sys
import time
import numpy as np
from ensemble import initial
from constraints import project_velocity
from controls import charge, norm2, measure, compensated_add


def state(n, seed, ratio=2.0):
    q = initial(n, seed)
    v = initial(n, seed + 100000)
    for x in (q, v):
        x -= np.trace(x, axis1=1, axis2=2)[:, None, None] * np.eye(n) / n
    v = project_velocity(q, v)
    potential = measure(q[None], np.zeros_like(q)[None])[0][0]
    v *= np.sqrt(2 * ratio * potential) / np.linalg.norm(v)
    assert np.linalg.norm(charge(q[None], v[None])) / potential**0.75 < 1e-9
    return q, v


def setup(q, v, backend):
    if backend.startswith("cuda"):
        from cuda_audit import CudaAudit

        dev = CudaAudit(q, backend)
        import torch

        dev.torch = torch
    else:
        from batch_study import Batch

        dev = Batch(q, "fp32")
    for dest, src in zip(dev.v, (v.real, v.imag)):
        dest.copy_(dev.torch.as_tensor(src, device=dest.device, dtype=dest.dtype))
    return dev


def run(
    backend, n, policy, steps, repeat, interval, batch, first, schedule=None, dt=0.001
):
    seeds = range(first, first + batch)
    q, v = map(np.stack, zip(*(state(n, s) for s in seeds)))
    dev = setup(q, v, backend)
    q, v = dev.snapshot()
    h0 = measure(q, v)[0]
    scale = h0**0.75
    last = charge(q, v)
    initial_g = np.sqrt(norm2(last)) / scale
    merged = policy in ("joint", "merged", "matched") or policy.isdigit()
    predictive = policy == "joint"
    assert merged or policy in ("kahan", "kdk")
    assert steps % interval == 0 and steps % 100 == 0 and (steps // 100) % interval == 0
    if merged:
        for p, f in zip(dev.v, dev.a):
            p.add_(f, alpha=(dt / 2))
    if policy == "kahan":
        cq, cv = ([dev.torch.zeros_like(x) for x in pair] for pair in (dev.q, dev.v))
    counts = np.zeros(batch, int)
    diffusion = np.zeros(batch)
    peak = np.zeros(batch)
    sq = np.zeros(batch)
    overruns = np.zeros(batch)
    spectra = []
    name = f"warm_{backend}_{n}_{policy}_{repeat}"
    if dt != 0.001:
        name += f"_dt{dt}"
    dev.snapshot()
    with open(name + ".csv", "x", buffering=1) as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            "seed,step,g0,g,peak,rms,over,count,drift,kfrac,r2,kurt,angular,seconds".split(
                ","
            )
        )
        start = time.perf_counter()
        for step in range(interval, steps + 1, interval):
            for _ in range(interval):
                if policy == "kahan":
                    for i in range(2):
                        compensated_add(dev.v[i], (dt / 2) * dev.a[i], cv[i])
                        compensated_add(dev.q[i], dt * dev.v[i], cq[i])
                    dev.a = dev.evaluate()
                    for i in range(2):
                        compensated_add(dev.v[i], (dt / 2) * dev.a[i], cv[i])
                elif merged:
                    for x, p in zip(dev.q, dev.v):
                        x.add_(p, alpha=dt)
                    dev.a = dev.evaluate()
                    for p, f in zip(dev.v, dev.a):
                        p.add_(f, alpha=dt)
                else:
                    dev.step(dt)
            q, v = dev.snapshot()
            if merged:
                offset = (dt / 2) * dev.download(dev.a)
                v -= offset
            current = charge(q, v)
            g = np.sqrt(norm2(current)) / scale
            peak = np.maximum(peak, g)
            sq += g * g
            overruns += g > 3e-7
            mask = np.zeros(batch, bool)
            if predictive:
                diffusion = 0.8 * diffusion + 0.2 * norm2(current - last) / scale**2
                last = current
                mask = g + np.sqrt(diffusion) >= 3e-7
            elif policy == "matched":
                mask = (step * (schedule + 1) // steps > counts) & (counts < schedule)
            elif policy.isdigit() and step % int(policy) == 0:
                mask[:] = True
            if mask.any():
                counts += mask
                for j in np.flatnonzero(mask):
                    v[j] = (project_velocity(q[j], v[j]) + offset[j]).astype(
                        np.complex64
                    ) - offset[j]
                if predictive:
                    last[mask] = charge(q[mask], v[mask])
                stored = v + offset
                for dest, src in zip(dev.v, (stored.real, stored.imag)):
                    dest.copy_(
                        dev.torch.as_tensor(src, device=dest.device, dtype=dest.dtype)
                    )
            if step % (steps // 100) == 0:
                h, k, r, s = measure(q, v)
                z = q.reshape(batch, 9, -1) @ v.reshape(batch, 9, -1).conj().swapaxes(
                    1, 2
                )
                angular = np.sqrt(norm2(z.real - z.real.swapaxes(1, 2))) / scale
                if step > steps // 2:
                    e = np.linalg.eigvalsh(q)
                    spectra.append(e - e.mean(axis=-1, keepdims=True))
                elapsed = time.perf_counter() - start
                for j, seed in enumerate(seeds):
                    w.writerow(
                        [
                            seed,
                            step,
                            initial_g[j],
                            g[j],
                            peak[j],
                            np.sqrt(sq[j] * interval / step),
                            overruns[j] * interval / step,
                            counts[j],
                            h[j] / h0[j] - 1,
                            k[j] / h[j],
                            r[j],
                            s[j],
                            angular[j],
                            elapsed,
                        ]
                    )
    if policy == "matched":
        assert np.array_equal(counts, schedule)
    np.savez_compressed(
        name + ".npz", eigenvalues=np.sort(np.stack(spectra, axis=1).reshape(batch, -1))
    )
    print(name, elapsed, counts.mean(), peak.max(), flush=True)
    return counts


if __name__ == "__main__":
    backend, n, steps, interval, batch, first, rounds, *policies = sys.argv[1:]
    n, steps, interval, batch, first, rounds = map(
        int, (n, steps, interval, batch, first, rounds)
    )
    schedule = None
    for i in range(rounds):
        for policy in policies[i:] + policies[:i]:
            counts = run(backend, n, policy, steps, i, interval, batch, first, schedule)
            if policy == "joint":
                schedule = counts
