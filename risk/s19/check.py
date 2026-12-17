from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent
a=np.load(r/'archive.npz')
rng=np.random.default_rng(551216)
for i in [4,1,0,2,3]:
 for k in (0,1):
  p,y=(a['P'][i],a['Y'][i]) if not k else (np.loadtxt(r/f'r-128-{i}').reshape(2,160,30,5)[1],np.loadtxt(r/f'r-0-{i}').reshape(2,160,30,3)[1,:,:,0])
  for drop in [False,True]:
   z=abs(p[64:]-y[64:,:,None])[:,(np.arange(30)%5!=0)| (not drop)].mean(1)
   print(['chain','rotor','ring','field','Kepler'][i],k,int(drop),z.mean(0).round(6),end=' ')
   for j in [1,3]:
    d=z[:,4]-z[:,j];q=np.quantile(rng.choice(d,(20000,96)).mean(1),[.025,.975])
    print((np.r_[d.mean(),q]*1000).round(4),end=' ')
   print()
