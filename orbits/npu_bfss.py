"""Single-device FP32 BFSS smoke test against the NumPy complex128 reference."""
import argparse
import time

import numpy as np
import torch
import torch_npu

from cpu_bfss import adjoint, comm, energy, force


def multiply(a, b):
    ar, ai = a
    br, bi = b
    return ar @ br - ai @ bi, ar @ bi + ai @ br


def acceleration(x):
    # Flatten the nine directions into a single tall matrix. Its Gram
    # matrix contains all X_i X_j blocks since X_j is Hermitian.
    n = x[0].shape[-1]
    real, imag = (part.reshape(9 * n, n) for part in x)
    products = multiply((real, imag), (real.T, -imag.T))
    blocks = [part.reshape(9, n, 9, n) for part in products]
    # Each column block j contains [X_i,X_j]. Left multiplication by
    # the horizontal stack of X_i sums X_i [X_i,X_j] over i.
    brackets = [(part - part.transpose(0, 2)).reshape(9 * n, 9 * n)
                for part in blocks]
    result = multiply((real.T, -imag.T), brackets)
    r, s = (part.reshape(n, 9, n).transpose(0, 1) for part in result)
    return -(r + r.transpose(1, 2)), s.transpose(1, 2) - s


def download(pair):
    real, imag = (part.cpu().numpy().astype(np.float64) for part in pair)
    return real + 1j * imag


def check(n, steps, dt, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(9, n, n)) + 1j * rng.normal(size=(9, n, n))
    x = (z + adjoint(z)) / np.sqrt(2 * n)
    v = np.zeros_like(x)
    initial = energy(x, v)
    state = tuple(torch.tensor(p, device='npu:0', dtype=torch.float32)
                  for p in (x.real, x.imag))
    velocity = tuple(torch.zeros_like(p) for p in state)
    a = force(x)
    acc = acceleration(state)
    error = np.linalg.norm(download(acc) - a) / np.linalg.norm(a)
    half = dt / 2
    times = []
    for _ in range(steps + 2):
        start = time.perf_counter()
        for p, speed, f in zip(state, velocity, acc):
            speed.add_(f, alpha=half)
            p.add_(speed, alpha=dt)
        acc = acceleration(state)
        for speed, f in zip(velocity, acc):
            speed.add_(f, alpha=half)
        torch.npu.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    actual, speed = download(state), download(velocity)
    for _ in range(steps + 2):
        v += half * a
        x += dt * v
        a = force(x)
        v += half * a
    dx = np.linalg.norm(actual - x) / np.linalg.norm(x)
    dv = np.linalg.norm(speed - v) / max(np.linalg.norm(v), 1e-30)
    drift = abs(energy(actual, speed) / initial - 1)
    gauss = np.linalg.norm(comm(actual, speed).sum(axis=0))
    median, p95 = np.percentile(times[2:], [50, 95])
    print(f'N={n} steps={steps}+2 median_ms={median:.4f} p95_ms={p95:.4f} '
          f'force_rel={error:.3e} x_rel={dx:.3e} v_rel={dv:.3e} '
          f'energy_drift={drift:.3e} gauss_norm={gauss:.3e}', flush=True)
    if not np.isfinite([error, dx, dv, drift, gauss]).all() or error > 1e-5 or max(dx, dv) > 1e-4:
        raise RuntimeError('FP32 short-trajectory check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', nargs='+', type=int, default=[16, 32, 64])
    parser.add_argument('--steps', type=int, default=100)
    if (args := parser.parse_args()).steps < 1 or min(args.n) < 2:
        parser.error('Require n >= 2 and steps >= 1')
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0),
          'hf32', torch.npu.matmul.allow_hf32, flush=True)
    with torch.no_grad():
        for size in args.n:
            check(size, args.steps, 0.001, 42)
