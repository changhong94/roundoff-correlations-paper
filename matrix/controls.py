"""Held-out ensemble. Sample all policies on the same ten-step grid."""

import csv
import sys
import time

import numpy as np
from constraints import project_velocity
from ensemble import initial, comm, diagnostics


def norm2(x):
    return (x.real**2 + x.imag**2).sum(axis=tuple(range(1, x.ndim)))


def charge(q, v):
    return comm(q, v).sum(axis=1)


def force(q):
    batch, _, n, _ = q.shape
    x = q.reshape(batch, 9 * n, n)
    h = x.conj().swapaxes(1, 2)
    products = (x @ h).reshape(batch, 9, n, 9, n)
    c = (products - products.transpose(0, 3, 2, 1, 4)).reshape(batch, 9 * n, 9 * n)
    y = (h @ c).reshape(batch, n, 9, n).transpose(0, 2, 1, 3)
    return -y - y.conj().swapaxes(-2, -1)


def measure(q, v):
    kinetic = norm2(v) / 2
    potential = -(q.conj() * force(q)).real.sum(axis=(1, 2, 3)) / 4
    eig = np.linalg.eigvalsh(q)
    centered = eig - eig.mean(axis=-1, keepdims=True)
    m2 = (centered**2).mean(axis=(1, 2))
    m4 = (centered**4).mean(axis=(1, 2))
    return kinetic + potential, kinetic, m2, m4 / m2**2


def compensated_add(value, increment, carry):
    corrected = increment - carry
    updated = value + corrected
    carry.copy_((updated - value) - corrected)
    value.copy_(updated)


def run(policy, steps=20000, validation=False):
    period = policy.removeprefix("fixedmerged")
    if policy not in {
        "cpu",
        "none",
        "adaptive",
        "restore",
        "predict",
        "merged",
        "joint",
        "kahan",
    }:
        if not period.isdigit() or int(period) <= 0 or int(period) % 10:
            raise ValueError("Unknown policy or invalid projection interval")
    merged = policy in ("merged", "joint") or policy.startswith("fixedmerged")
    interval = policy.removeprefix("fixedmerged")
    predictive = policy in ("predict", "joint")
    seeds = range(5000, 5030) if validation else range(3000, 3030)
    if steps == 1000000:
        seeds = range(1000, 1030)
    stem = "holdout_" + policy if validation else policy
    spectra = []
    if steps == 1000000:
        stem = "million_" + policy
    q = np.stack([initial(16 if validation else 8, s) for s in seeds])
    v = np.zeros_like(q)
    if policy == "cpu":
        acc = force(q)
    else:
        from batch_study import Batch

        dev = Batch(q, "fp32")
        q, v = dev.snapshot()
        if policy == "kahan":
            cq = [dev.torch.zeros_like(p) for p in dev.q]
            cv = [dev.torch.zeros_like(p) for p in dev.v]
        if merged:
            for speed, a in zip(dev.v, dev.a):
                speed.add_(a, alpha=0.0005)
    h0 = measure(q, v)[0]
    assert np.isclose(h0[0], diagnostics(q[0], v[0])[0], rtol=1e-12)
    # A dimensionless fixed budget under X -> cX, V -> c^2 V.
    scale = h0**0.75
    budget = 3e-7
    # Track squared ten-step innovations including adjacent kick covariance.
    last_charge = np.zeros_like(q[:, 0])
    diffusion = np.zeros(len(q))
    peak = np.zeros(len(q))
    sumsq = peak.copy()
    counts = peak.copy()
    overs = peak.copy()
    start = time.monotonic()
    with open(f"obs_{stem}.csv", "x", buffering=1) as stats, open(
        f"events_{stem}.csv", "x"
    ) as events:
        report = csv.writer(stats, lineterminator="\n")
        event = csv.writer(events, lineterminator="\n")
        report.writerow(
            "seed,step,drift,k_over_h,radius2,kurtosis,g,peak,rms,over_fraction,count,seconds".split(
                ","
            )
        )
        event.writerow(
            "seed,step,pre,exact,stored,deltaH_exact,deltaH_cast,loss_pred".split(",")
        )
        for step in range(10, steps + 1, 10):
            if policy == "cpu":
                for _ in range(10):
                    v += 0.0005 * acc
                    q += 0.001 * v
                    acc = force(q)
                    v += 0.0005 * acc
            elif policy == "kahan":
                for _ in range(10):
                    for i in range(2):
                        compensated_add(dev.v[i], 0.0005 * dev.a[i], cv[i])
                        compensated_add(dev.q[i], 0.001 * dev.v[i], cq[i])
                    dev.a = dev.evaluate()
                    for i in range(2):
                        compensated_add(dev.v[i], 0.0005 * dev.a[i], cv[i])
                q, v = dev.snapshot()
            elif merged:
                for _ in range(10):
                    for x, p in zip(dev.q, dev.v):
                        x.add_(p, alpha=0.001)
                    dev.a = dev.evaluate()
                    for p, a in zip(dev.v, dev.a):
                        p.add_(a, alpha=0.001)
                q, v = dev.snapshot()
                offset = 0.0005 * dev.download(dev.a)
                v -= offset
            else:
                for _ in range(10):
                    dev.step(0.001)
                q, v = dev.snapshot()
            current = charge(q, v)
            g = np.sqrt(norm2(current)) / scale
            if predictive:
                innovation = norm2(current - last_charge) / scale**2
                diffusion = 0.8 * diffusion + 0.2 * innovation
                last_charge = current
            peak = np.maximum(peak, g)
            sumsq += g * g
            overs += g > budget
            selected = np.zeros(len(q), bool)
            if interval.isdigit() and step % int(interval) == 0:
                selected[:] = True
            elif policy in ("adaptive", "restore"):
                selected = g >= budget
            elif predictive:
                # Reserve one RMS increment before the next inspection.
                selected = g + np.sqrt(diffusion) >= budget
            if selected.any():
                idx = np.flatnonzero(selected)
                old = v[idx]
                fixed = np.stack([project_velocity(q[i], v[i]) for i in idx])
                if policy == "restore":
                    fixed *= np.sqrt(norm2(old) / norm2(fixed))[:, None, None, None]
                if merged:
                    v[idx] = (fixed + offset[idx]).astype(np.complex64) - offset[idx]
                else:
                    v[idx] = fixed.astype(np.complex64)
                if predictive:
                    last_charge[idx] = charge(q[idx], v[idx])
                counts[idx] += 1
                for row in zip(
                    np.array(seeds)[idx],
                    g[idx],
                    np.sqrt(norm2(charge(q[idx], fixed))) / scale[idx],
                    np.sqrt(norm2(charge(q[idx], v[idx]))) / scale[idx],
                    (norm2(fixed) - norm2(old)) / (2 * h0[idx]),
                    (norm2(v[idx]) - norm2(fixed)) / (2 * h0[idx]),
                    norm2(fixed - old) / (2 * h0[idx]),
                ):
                    event.writerow([row[0], step, *row[1:]])
                # Keep the positions and cached accelerations bitwise unchanged.
                stored = v + offset if merged else v
                for dest, src in zip(dev.v, (stored.real, stored.imag)):
                    dest.copy_(
                        dev.torch.tensor(src, dtype=dest.dtype, device=dev.device)
                    )
            if step % (steps // 100) == 0:
                h, k, r, s = measure(q, v)
                if validation and steps == 20000 and step > steps // 2:
                    e = np.linalg.eigvalsh(q)
                    spectra.append(e - e.mean(axis=-1, keepdims=True))
                for i, seed in enumerate(seeds):
                    report.writerow(
                        [
                            seed,
                            step,
                            h[i] / h0[i] - 1,
                            k[i] / h[i],
                            r[i],
                            s[i],
                            g[i],
                            peak[i],
                            np.sqrt(sumsq[i] * 10 / step),
                            overs[i] * 10 / step,
                            int(counts[i]),
                            time.monotonic() - start,
                        ]
                    )

    if validation and steps == 20000:
        ordered = np.stack(spectra, axis=1).reshape(len(q), -1)
        np.savez_compressed(
            "spectrum_" + policy + ".npz", eigenvalues=np.sort(ordered, axis=1)
        )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name.startswith("million_"):
            run(name.removeprefix("million_"), steps=1000000, validation=True)
        else:
            run(name.removeprefix("holdout_"), validation=name.startswith("holdout_"))
