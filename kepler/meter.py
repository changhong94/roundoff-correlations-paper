from predict import *
from diagnostic import J
print('mantissa bits including hidden bit',np.finfo(np.longdouble).nmant+1)
for h in [.001,.002,.004]:
 q,p=initial(731064,16);F=force('kepler',q);f=1/3
 a=[]
 for j in range(round(4.096/h)+1):
  pr=p if not j else p+h*(.5-f)*F
  a.append([J(q,pr),J(q,pr).astype('f'),J(q.astype('f'),pr.astype('f'))])
  if j==round(4.096/h):break
  p=rounded(p+(h*(1-f) if j else h/2)*F)
  q=rounded(q+h*p); F=force('kepler',q)
  p=rounded(p+h*f*F)
 z,s,l=np.diff(a,axis=0).swapaxes(0,1)
 def L(x,y):return (x[:-1]*y[1:]).sum((0,2))
 for m in [s,l]:
  v=m-z
  power=(m*m).sum((0,2))
  A=L(z,z)/power; B=(L(z,v)+L(v,z))/power; C=L(v,v)/power
  assert np.allclose(A+B+C,L(m,m)/power,atol=1e-12,rtol=0)
  print(h,'store' if m is s else 'low',*[float(x.mean()) for x in (A,B,C,A+B+C)])
