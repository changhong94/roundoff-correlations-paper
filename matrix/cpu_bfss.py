"""Classical bosonic BFSS in temporal gauge, with unit coupling."""
import argparse
import time
import numpy as np


def adjoint(a):
    return a.conj().swapaxes(-1, -2)


def comm(a, b):
    return a @ b - b @ a


def force(x):
    """Accumulate both forces for each unordered pair of Hermitian matrices."""
    result = np.zeros_like(x)
    for i in range(len(x) - 1):
        others = x[i + 1:]
        product = x[i] @ others
        bracket = product - adjoint(product)
        # The bracket is anti-Hermitian, so [Y,C] = YC + (YC)†.
        left = (others @ bracket).sum(axis=0)
        right = x[i] @ bracket
        result[i] += left + adjoint(left)
        result[i + 1:] -= right + adjoint(right)
    return result


def energy(x, v):
    potential = sum(np.linalg.norm(comm(a, b)) ** 2
                    for i, a in enumerate(x) for b in x[i + 1:])
    return (np.linalg.norm(v) ** 2 + potential) / 2


def run(n, steps, dt, seed):
    rng = np.random.default_rng(seed)
    shape = (9, n, n)
    z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    x = (z + adjoint(z)) / np.sqrt(2 * n)
    v = np.zeros_like(x)
    initial = energy(x, v)
    acceleration = force(x)
    if n <= 32:
        direct = np.stack([sum(comm(b, comm(a, b)) for b in x) for a in x])
        np.testing.assert_allclose(acceleration, direct, atol=1e-11, rtol=1e-12)

    times = []
    for _ in range(steps + 2):
        start = time.perf_counter()
        v += (dt / 2) * acceleration
        x += dt * v
        acceleration = force(x)
        v += (dt / 2) * acceleration
        times.append(1000 * (time.perf_counter() - start))

    drift = abs(energy(x, v) / initial - 1)
    gauss = np.linalg.norm(comm(x, v).sum(axis=0))
    median, p95 = np.percentile(times[2:], [50, 95])
    print(f"N={n} steps={steps}+2 median_ms={median:.4f} p95_ms={p95:.4f} "
          f"relative_energy_drift={drift:.3e} gauss_norm={gauss:.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.n < 2 or args.steps < 1 or not 0 < args.dt < np.inf:
        parser.error("Require n >= 2, steps >= 1 and finite dt > 0")
    run(args.n, args.steps, args.dt, args.seed)
