"""Independent CPU complex64 implementation, four-seed chunks."""
from pathlib import Path
import csv
import multiprocessing as mp
import sys
import time
import numpy as np
from controls import charge, force, measure, norm2


def compute(job):
    path,arm,start,end = job
    data = np.load(path)
    q,v = (data[k][start:start+4].copy() for k in ('q','v'))
    initial = charge(q.astype('D'),v.astype('D'))
    a = force(q)
    f = {'equal':.5,'split':1/3,'merged':1.}[arm]
    prev = initial
    rows = []
    for t in range(1,end+1):
        if t==1 or f!=1:
            v += (.0005 if t==1 else .001*(1-f))*a
        q += .001*v
        a = force(q)
        v += (.001*f)*a
        if t in (4096,16384,32768,65536,100000):
            x = q.astype('D')
            p = v.astype('D')+.001*(.5-f)*a.astype('D')
            g = charge(x,p)
            e,k,m,r = measure(x,p)
            for j,row in enumerate(np.stack([norm2(g-initial),norm2(g-prev),m,r,k/e,e],axis=1)):
                rows.append((42000+start+j,t,*row))
            prev = g
            if not start:
                print(arm,t,flush=True)
    return rows


if __name__=='__main__':
    end = int(sys.argv[2]) if len(sys.argv)>2 else 16384
    if end not in (16384,100000):
        raise ValueError('Expected 16384 or 100000')
    with mp.Pool(8) as pool:
        for arm in ['equal','split','merged']:
            tic = time.monotonic()
            parts = pool.map(compute,[(sys.argv[1],arm,i,end) for i in range(0,32,4)])
            with Path(f'results/native/cpu_16_42000_{arm}.csv').open('x') as out:
                w = csv.writer(out,lineterminator='\n')
                w.writerow(['seed','step','g2','block','m2','kurt','kinetic','energy'])
                w.writerows(sorted(sum(parts,[]),key=lambda r:(r[1],r[0])))
            print(arm,round(time.monotonic()-tic,3),flush=True)
