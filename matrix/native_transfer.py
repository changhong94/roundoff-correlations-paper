"""Native accelerator transfer. Arguments backend, rank, first seed, optional arms."""
import csv
import sys
import time
import numpy as np
import torch
from block_force import batched_force
from controls import charge, measure, norm2


def run(device,n,first,arm):
    tic = time.monotonic()
    h = .001
    f = {'equal':.5,'split':1/3,'merged':1.,'ref':.5}[arm]
    dtype = torch.float64 if arm=='ref' else torch.float32
    data = np.load(f'init{n}_{first}.npz')
    x,p = [data[k].astype('complex128') for k in ('q','v')]
    initial = charge(x,p)
    cal = first==41000
    end = 4096 if cal else (100000 if n==16 else 16384)
    def upload(x):
        return [torch.tensor(y,device=device,dtype=dtype) for y in (x.real,x.imag)]
    def host(x):
        return x[0].cpu().double().numpy()+1j*x[1].cpu().double().numpy()
    q,v = upload(x),upload(p)
    a = batched_force(q)
    def step(i):
        for y,z,w in zip(q,v,a):
            if i==1 or f!=1:
                z.add_(w,alpha=h/2 if i==1 else h*(1-f))
            y.add_(z,alpha=h)
        for z,w,new in zip(v,a,batched_force(q)):
            w.copy_(new)
            z.add_(w,alpha=h*f)
    prev = initial
    with open(f'{device}_{n}_{first}_{arm}.csv','x') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['seed','step','g2','block','m2','kurt','kinetic','energy'])
        for t in range(16,end+1,16):
            if device=='cuda' and t>=32:
                if t==32:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        for _ in range(16):
                            step(2)
                graph.replay()
            else:
                for i in range(t-15,t+1):
                    step(i)
            if (cal and t%64==0) or (not cal and t in [4096,16384,32768,65536,100000]):
                xx,pp = host(q),host(v)+h*(.5-f)*host(a)
                g = charge(xx,pp)
                e,k,m,r = measure(xx,pp)
                rows = np.stack([norm2(g-initial),norm2(g-prev),m,r,k/e,e],axis=1)
                if not np.isfinite(rows).all():
                    raise FloatingPointError(t)
                writer.writerows((first+j,t,*row) for j,row in enumerate(rows))
                prev = g
                out.flush()
    print(device,n,arm,round(time.monotonic()-tic,2),flush=True)


if __name__=='__main__':
    device,n,first,*arms = sys.argv[1:]
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_stream(torch.cuda.Stream())
    elif device=='npu':
        import torch_npu
        torch.npu.set_device(0)
        torch.npu.matmul.allow_hf32 = False
    print(torch.__version__,np.__version__,flush=True)
    for arm in arms or ['equal','split','merged']:
        run(device,int(n),int(first),arm)
