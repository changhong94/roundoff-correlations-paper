from itertools import combinations,product
from fractions import Fraction as F
from pathlib import Path as P
import numpy as np
# Exhaust the conditional samples of one stratum after two pilot draws.
N=14
x=[(F(i-6,50),F((i*7)%9-4,30)) for i in range(N)]
U,W=map(sum,zip(*x))
B,s=F(4),F(-1,8)
# Additional two observed points have zero contributions.
dense=(s*B+U)/(B+W)
assert abs(dense)<=1 and B+W>=B/2
V=sum((a-U/N)**2+(b-W/N)**2 for a,b in x)/(N-1)
for r in [1,2,4,12,14]:
 e=[];p=[]
 for c in combinations(x,r):
  a,b=[sum(t)*N/r for t in zip(*c)]
  e.append((a-U)**2+(b-W)**2)
  p.append(((s*B+a)/max(B/2,B+b)-dense)**2)
 var=N*N*(F(1,r)-F(1,N))*V
 assert sum(e)/len(e)==var and sum(p)/len(p)<=8*var/B**2
print('finite population check passed')
for v in [(7,1,3,4),(1,1,1,1),(0,1,2,3)]:
 r=[2]*4
 for _ in range(7):
  j=max(range(4),key=lambda i:F(v[i],r[i]*(r[i]+1)))
  r[j]+=1
 cost=lambda t:sum(F(a,b) for a,b in zip(v,t))
 assert cost(r)==min(cost(t) for t in product(range(2,10),repeat=4) if sum(t)==15)
print('allocation check passed')
for path in [P('.'),P('follow')]:
 for i in range(5):
  X=np.loadtxt(path/f'pred-2-{i}').reshape(160,30,4)
  r=X[:,:,3]
  assert (r.sum(1)==60).all() and r.min()>=0 and r.max()<=14
  a,s,e=r.copy(),X[:,:,1],X[:,:,2]
  y=np.loadtxt(path/f'obs--1-{i}')[:,0].reshape(160,30)
  assert np.isfinite(X).all() and np.isfinite(y).all()
  q=np.where(abs(X[:,:,0]-s)>3*e,X[:,:,0],s)
  if path.name=='follow':
   assert (r!=1).all() and (q[r==0]==s[r==0]).all()
   rad=np.sort(np.max(abs(q[:64]-y[:64]),1))[61]
   mask=abs(q[64:]-s[64:])>2*rad
   assert np.all(abs(q[64:]-y[64:])[mask]<abs(s[64:]-y[64:])[mask])
   print(i,'stopped',sum((r==0).flatten()),'full',int((q!=s).sum()),'certified',mask.sum())
