import numpy as np
p=np.random.default_rng(20261216).normal(size=(4096,3))
g=np.array([.2,-.12,.08])
B=np.array([0.,0.,.35])
def norm2(x):return (x*x).sum(axis=-1,keepdims=True)
def rot(x,rel=False):
    t=B/np.sqrt(1+norm2(x)) if rel else B
    return x+np.cross(x+np.cross(x,t),2*t/(1+norm2(t)))
def rms(x):return np.sqrt(norm2(x).mean())
print("map,before,after,third,best_constant_after")
for name,M,d,constant in [
 ('Boris',rot,g,True),('parallel',rot,B,True),
 ('reflection',lambda x:x*[1,1,-1],g,True),
 ('relativistic',lambda x:rot(x,True),g,False),
 ('normalize',lambda x:x/np.sqrt(norm2(x)),g,False)]:
    target=M(p+d/2)+d/2
    diff=target-M(p)
    errors=[rms(M(p+f*d)+(1-f)*d-target) for f in (1,0,1/3)]
    residual=rms(diff-diff.mean(axis=0))
    if constant:assert rms(diff-(d+M(d))/2)<1e-14 and residual<1e-12
    else:assert residual>.001
    print(name,*errors,residual,sep=',')
