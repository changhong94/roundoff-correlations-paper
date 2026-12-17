"""Eager backend for per-step audits. Keep dynamics on the GPU."""

import torch
from ensemble import Device
from block_force import batched_force


class CudaAudit(Device):
    def __init__(self, q, mode):
        torch.backends.cuda.matmul.allow_tf32 = False
        dtype = {"cuda32": torch.float32, "cuda64": torch.float64}[mode]
        self.q = [torch.tensor(x, dtype=dtype, device="cuda") for x in (q.real, q.imag)]
        self.v = [torch.zeros_like(x) for x in self.q]
        self.a = self.evaluate()

    def evaluate(self):
        if self.q[0].ndim == 3:
            return tuple(x[0] for x in batched_force([x[None] for x in self.q]))
        return batched_force(self.q)

    @staticmethod
    def download(pair):
        return pair[0].cpu().double().numpy() + 1j * pair[1].cpu().double().numpy()
