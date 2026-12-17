from predict import *
from diagnostic import disc
for h in [.001,.002,.004]:
 q,p=initial(731064,16)
 F=force('kepler',q)
 rows=[]
 for j in range(round(4.096/h)-1):
  f=1/3
  po=rounded(p+(h*(1-f) if j else h/2)*F)
  q=rounded(q+h*po)
  F=force('kepler',q)
  p=rounded(po+h*f*F)
  nxt=rounded(p+h*(1-f)*F)
  u,v,w=[abs(np.spacing(x.astype('f')).astype(float)) for x in (po,p,nxt)]
  rows.append(np.array([(h*f*F/u)%1,(q[...,::-1]*u)**2,(u==v)&(v==w),u]))
 a,b=map(lambda s:np.asarray(s).swapaxes(0,1).reshape(4,-1),[rows[:-1],rows[1:]])
 k=(a[2]*b[2]>0)&(a[3]==b[3])
 x,y,W=a[0,k],b[0,k],a[1,k]
 delta=(y-x)%1
 dmax=[]
 for i in range(32):
  l=np.floor(delta*32)==i
  dmax.append((disc(x[l],W[l]),W[l].sum()/W.sum()))
 print(h,'retained',W.sum()/a[1].sum(),'meanD',sum(d*w for d,w in dmax),'maxD',max(d for d,w in dmax))
 for m,n in [(1,1),(2,2),(2,1)]:
  v=12*(np.round(m*x)-m*x)*(np.round(n*y)-n*y)
  print(m,n,'real and conditional surrogate',np.average(v,weights=W),np.average(kernel(m,n,delta),weights=W))
