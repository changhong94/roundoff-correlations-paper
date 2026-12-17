"""Rank-512 throughput probe. Synthetic state, no scientific observations."""
import json
import statistics
import sys
import time

import numpy as np
from ensemble import initial

def probe(device):
    n = 512
    x = initial(n, 42)[None].astype('complex64')
    if device == 'cpu':
        from controls import force
        q, v = x.copy(), np.zeros_like(x)
        a = force(q)
        def step():
            nonlocal a
            v[:] += .0005*a
            q[:] += .001*v
            a = force(q)
            v[:] += .0005*a
        sync = lambda: None
        block, repeats = 1, 3
        valid = lambda: np.isfinite(q).all()
        label = 'CPU NumPy '+np.__version__
    else:
        import torch
        from block_force import batched_force
        if device == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.set_stream(torch.cuda.Stream())
        elif device == 'npu':
            import torch_npu
            torch.npu.matmul.allow_hf32 = False
        else:
            raise ValueError(device)
        backend = getattr(torch, device)
        label = backend.get_device_name(0)+' torch '+str(torch.__version__)
        q = [torch.tensor(y, device=device) for y in (x.real,x.imag)]
        v = [torch.zeros_like(y) for y in q]
        a = batched_force(q)
        def step():
            for y,z,w in zip(q,v,a):
                z.add_(w,alpha=.0005)
                y.add_(z,alpha=.001)
            for z,w,new in zip(v,a,batched_force(q)):
                w.copy_(new)
                z.add_(w,alpha=.0005)
        sync = backend.synchronize
        block, repeats = 256, 9
        valid = lambda: all(np.isfinite(y.cpu().numpy()).all() for y in q)
        for _ in range(32):
            step()
        if device=='cuda':
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(16):
                    step()
            step = graph.replay
    def sweep():
        for _ in range(block//16 if device=='cuda' else block):
            step()
        sync()
    sweep()
    durations = []
    for _ in range(repeats):
        tic = time.perf_counter()
        sweep()
        durations.append((time.perf_counter()-tic)*1000/block)
    if not valid():
        raise ValueError('Non-finite final state')
    print(json.dumps(dict(device=device,label=label,rank=n,batch=1,block=block,
                          ms_per_step=durations,median_ms=statistics.median(durations))))

if __name__=='__main__':
    probe(sys.argv[1])
