from predict import *
from symmetry import invariant
def J(q,p):return invariant('kepler',q,p)
def stat(x):
 return (x[:-1]*x[1:]).sum((0,2))/(x*x).sum((0,2))
def cross(q,p):return q[...,0]*p[...,1]-q[...,1]*p[...,0]
def disc(x,w):
 i=np.argsort(x)
 x=x[i];w=w[i]/w.sum()
 c=w.cumsum()
 return max((c-x).max(),(x-c+w).max())
def diag(h):
 q,p=initial(731064,16)
 F=force('kepler',q)
 f=1/3
 series=[];terms=[];ph=[]
 def read(q,p,pr):
  return np.stack([J(q,pr),J(q.astype('f'),pr.astype('f')),J(q.astype(np.longdouble),p.astype(np.longdouble)),J(q,p),J(q,pr).astype('f'),J(q,p).astype('f')])
 series.append(read(q,p,p))
 for j in range(round(4.096/h)):
  po=rounded(p+(h*(1-f) if j else h/2)*F)
  qn=rounded(q+h*po)
  F=force('kepler',qn)
  pc=rounded(po+h*f*F)
  nxt=rounded(pc+h*(1-f)*F)
  u,v,w=[abs(np.spacing(x.astype('f')).astype(float)) for x in (po,pc,nxt)]
  t=(qn*qn).sum(-1,keepdims=True)+.25
  jerk=-po/t**1.5+3*qn*(qn*po).sum(-1,keepdims=True)/t**2.5
  ph.append(np.array([(h*f*F/u)%1,(qn[...,::-1]*u)**2,(u==v)&(v==w),(h*h*jerk/(3*u))%1]))
  # residuals per coordinate, lift actual stored values to float64
  sign=np.array([-1,1])
  terms.append(np.array([sign*q[...,::-1]*(po-p-(h*(1-f) if j else h/2)*force('kepler',q)), -sign*po[...,::-1]*(qn-q-h*po),sign*qn[...,::-1]*(pc-po-h*f*F)]))
  q,p=qn,pc
  series.append(read(q,p,p+h*(.5-f)*F))
 d=np.diff(np.array(series),axis=0)
 raw,low,ext,direct,only,last=[stat(np.array(y,float)) for y in d.swapaxes(0,1)]
 for idx in [0,1,4]:
  ref=d[:,2]; dd=d[:,idx]-ref; bound=2*np.sqrt((dd**2).sum((0,2))/(ref**2).sum((0,2)))
  print("bound",idx,float(bound.max()),int((abs(ext)>bound).sum()))
  assert np.all(abs(stat(d[:,idx])-stat(ref))<=bound+1e-14)
 z=np.array(d[:,0],float)
 centered=stat(z-z.mean(0))
 print('h',h,'raw low ext direct centered only last',*[x.mean() for x in (raw,low,ext,direct,centered,only,last)],'max diff',*[abs(x-raw).max() for x in (low,ext,direct,centered,only,last)])
 x,w,g,r=np.array(ph[:-1]).swapaxes(0,1).reshape(4,-1)
 mask=g>0
 print('spacing changed weight',w[~mask].sum()/w.sum(),'D',disc(x[mask],w[mask]))
 ds=[]
 for j in range(8):
  k=mask&(np.floor(r*8)==j)
  ds.append((disc(x[k],w[k]),w[k].sum()/w[mask].sum()))
 print('strata D,max,weighted',max(v for v,_ in ds),sum(v*s for v,s in ds))
 e=np.round(x[mask])-x[mask];b=np.round(2*x[mask])-2*x[mask]
 print('12Eab',12*np.average(e*b,weights=w[mask]),'ties',np.sum((x[mask]*4%1)==0))
 t=np.array(terms)
 O,D,C=t.swapaxes(0,1)
 N=len(t)
 product=lambda a,b:12*(a*b).sum((0,2,3))/(32*N)
 B=product(O,O)+product(D,D)+product(C,C)
 H=product(C[:-1],O[1:])
 P=sum(product(a[:-1],a[1:]) for a in [O,D,C])
 M=product(O[:-1],C[1:])
 W=2*product(O,C)
 actual0=12*(z*z).sum((0,2))/(32*N)
 actual1=12*(z[:-1]*z[1:]).sum((0,2))/(32*N)
 # measure diagonal coordinate cross-stage kick/drift separately
 K=O+C
 full=K+D
 cross0=actual0-product(full,full)
 cross1=actual1-product(full[:-1],full[1:])
 bp,hp,pp,mp,wp=np.load('prediction.npy')[pairs.index((h,1,2)),5:,64:80]
 unit=bp+wp
 for name,a in [('power',actual0-unit),('lag',actual1-hp-pp-mp),('B',B-bp),('H',H-hp),('P',P-pp),('M',M-mp),('W',W-wp),('cross0',cross0),('cross1',cross1),('kd0',actual0-cross0-B-W),('kd1',actual1-cross1-H-P-M)]:
  print(name,round((a/unit).mean(),7),round(abs(a/unit).mean(),7))
if __name__=='__main__':
 for h in [.001,.002,.004]:diag(h)
