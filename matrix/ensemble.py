"""Matched trajectories for the classical bosonic BFSS experiment."""
import argparse
import csv
import time
import numpy as np
from cpu_bfss import adjoint, energy, comm, force


def initial(n, seed):
    rng = np.random.default_rng(seed)
    shape = (9, n, n)
    z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return (z + adjoint(z)) / np.sqrt(2*n)


def gram_force(x):
    n = x.shape[-1]
    a = x.reshape(9*n, n)
    h = a.conj().T
    blocks = (a @ h).reshape(9, n, 9, n)
    c = blocks - blocks.transpose(2, 1, 0, 3)
    y = (h @ c.reshape(9*n, 9*n)).reshape(n, 9, n).transpose(1, 0, 2)
    return -y - adjoint(y)


def diagnostics(x, v):
    g = np.linalg.norm(comm(x, v).sum(axis=0))
    scale = np.linalg.norm(x) * np.linalg.norm(v)
    return energy(x, v), g, g / scale if scale else 0


def cpu_steps(q, dt):
    v = np.zeros_like(q)
    a = gram_force(q)
    np.testing.assert_allclose(a, force(q), atol=1e-11)
    while True:
        yield q, v
        v += (dt/2)*a
        q += dt*v
        a = gram_force(q)
        v += (dt/2)*a


def record(args):
    if args.mode not in ('cpu', 'fp32', 'hf32', 'fp16', 'bf16'):
        raise ValueError('unsupported precision mode')
    if args.n < 2 or not 0 < args.dt <= args.end or not np.isfinite(args.end):
        raise ValueError('require N >= 2 and finite 0 < dt <= end')
    q = initial(args.n, args.seed)
    steps = round(args.end / args.dt)
    stride = max(1, steps // 100)
    iterator = cpu_steps(q, args.dt) if args.mode == 'cpu' else device_steps(q, args)
    start = time.perf_counter()
    with open(args.output, 'x', buffering=1) as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('step,time,energy,drift,gauss,relative,seconds'.split(','))
        for i in range(steps + 1):
            state = next(iterator)
            if i % stride == 0 or i == steps:
                x, v = state if args.mode == 'cpu' else state.snapshot()
                h, g, relative = diagnostics(x, v)
                if i == 0:
                    h0 = h
                writer.writerow([i, i*args.dt, h, h/h0-1, g, relative, time.perf_counter()-start])
                if not np.isfinite(h):
                    raise FloatingPointError('nonfinite energy')


class Device:
    def __init__(self, q, mode, rank=0):
        import torch
        import torch_npu
        from npu_bfss import acceleration, download
        torch.npu.set_device(rank)
        self.device = f'npu:{rank}'
        torch.npu.matmul.allow_hf32 = mode == 'hf32'
        self.torch = torch
        self.dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(mode, torch.float32)
        self.acceleration = acceleration
        self.download = download
        self.load(q, np.zeros_like(q))

    def load(self, q, v):
        def upload(z):
            return tuple(self.torch.tensor(p, device=self.device, dtype=self.torch.float32)
                         for p in (z.real, z.imag))
        self.q, self.v = upload(q), upload(v)
        self.a = self.evaluate()

    def evaluate(self):
        parts = self.acceleration(tuple(p.to(self.dtype) for p in self.q))
        return tuple(p.float() for p in parts)

    def snapshot(self):
        return self.download(self.q), self.download(self.v)

    def step(self, dt):
        for q, v, a in zip(self.q, self.v, self.a):
            v.add_(a, alpha=dt/2)
            q.add_(v, alpha=dt)
        self.a = self.evaluate()
        for v, a in zip(self.v, self.a):
            v.add_(a, alpha=dt/2)


def device_steps(q, args):
    state = Device(q, args.mode)
    i = 0
    while True:
        yield state
        state.step(args.dt)
        i += 1
        if i % 100 == 0:
            state.torch.npu.synchronize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode')
    parser.add_argument('n', type=int)
    parser.add_argument('seed', type=int)
    parser.add_argument('dt', type=float)
    parser.add_argument('end', type=float)
    parser.add_argument('output')
    record(parser.parse_args())
