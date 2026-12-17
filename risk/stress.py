import numpy as np, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
D=np.load('history.npz')
s,d,y,f=[D[k] for k in ('s','d','y','f')]
def stats(d,s,y,f):
 return np.stack([d*d,d*(y-s),d*(f-s)],-1).reshape(5,-1,6,5,3).mean(3)
h=stats(d,s,y,f)
def slope(m):return (m[...,1:]/m[...,:1]).clip(0,1)
def diff(m,l):
 a,b=l[...,0],l[...,1]
 return ((a-b)*((a+b)*m[...,0]-2*m[...,1])).mean(-1)*1e6
for root in ['','transfer/']:
 def read(k):return np.stack([np.loadtxt(root+k+str(i)) for i in range(5)])
 u=read('pred-3-');S=u[:,:,1];X=u[:,:,0]-S;Y=read('obs--1-')[:,:,0];F=read('pred-512-')[:,:,0]
 t=stats(X,S,Y,F)
 l=slope(h.mean(1));print(root,'fixed',diff(t.mean(1),l))
 rng=np.random.default_rng(20261216)
 def draw(a):
  n=len(a);return (rng.multinomial(n,[1/n]*n,20000)/n@a.reshape(n,-1)).reshape(-1,6,3)
 z=np.array([diff(draw(b),slope(draw(a))) for a,b in zip(h,t)])
 for v in [z.mean(0),z[1:].mean(0),*z]:print('refit',v.mean(),np.quantile(v,[.025,.975]))
 for k in range(2):
  loso=np.array([slope(np.delete(h,i,0).mean((0,1)))[:,k] for i in range(5)])
  err=S+(np.repeat(loso,5,1)[:,None,:]*X.reshape(5,-1,30)).reshape(5,-1)-Y
  print('LOSO',k,(err**2).mean(1)*1e6,(err**2).mean()*1e6)
# Train-only baseline: choose by system using leave-one-seed-out cell means vs historical adaptive and static.
hm=(y.sum(1,keepdims=True)-y)/(y.shape[1]-1)
for opts in [[hm,D['ad'],s],[hm,s+d,s]]:
 losses=np.array([np.mean((r-y)**2,(1,2)) for r in opts])
 ix=losses.argmin(0)
 U=np.stack([np.loadtxt('pred-3-'+str(i)) for i in range(5)]).reshape(5,-1,30,4)
 A=np.stack([np.loadtxt('pred-2-'+str(i)) for i in range(5)]).reshape(U.shape)
 Y=np.stack([np.loadtxt('obs--1-'+str(i)) for i in range(5)]).reshape(5,-1,30,3)[...,0]
 S=U[...,1];X=U[...,0]-S
 ad=np.where(abs(A[...,0]-S)>3*A[...,2],A[...,0],S)
 pred=np.choose(ix[:,None,None],[y.mean(1)[:,None,:],ad if opts[1] is not None and np.array_equal(opts[1],D['ad']) else U[...,0],S])
 direct=S+np.repeat(l[...,0],5,1)[:,None,:]*X
 e=((pred-Y)**2-(direct-Y)**2).mean(2)*1e6
 b=np.array([rng.multinomial(256,[1/256]*256,20000)@row/256 for row in e]).mean(0)
 print('cheap',ix,((pred-Y)**2).mean()*1e6,e.mean(),np.quantile(b,[.025,.975]))
