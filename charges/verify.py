import numpy as np,subprocess,io,csv
q,p,x,v=np.loadtxt(io.BytesIO(subprocess.check_output(['./initial'])))
def rhs(z):
 x,v=z
 return np.array([v,np.sin(x[None,:]-x[:,None]).mean(1)])
def rk(z,h):
 a=rhs(z);b=rhs(z+h*a/2);c=rhs(z+h*b/2);d=rhs(z+h*c)
 return z+h*(a+2*b+2*c+d)/6
def K(x):
 r=x%1
 return 1-6*r*(1-r)
z=np.array([x,v]);n=d=0
for i in range(128):
 x,v=rk(z,.016);z=rk(z,.032)
 j=(np.cos(x[None,:]-x[:,None])*(v[None,:]-v[:,None])).mean(1)
 u=np.spacing(abs(v).astype('f')).astype(float)
 t=.0005**2*j/u/3
 n+=sum(u*u*(K(t)+K(2*t)-.25+.5*K(1.5+4*t)))
 d+=sum(u*u*(2+K(1.5+2*t)))
target=float(list(csv.DictReader(open('hp.csv')))[1]['phase'])
print('HMF',n/d,target)
assert abs(n/d-target)<1e-9
for T,tag in [(np.float32,'fp'),(np.float64,'mix')]:
 h=.000125
 s=np.array([1+(ord(a)-65)/8 for a in list(csv.DictReader(open('hp0.csv')))[2]['scale']])
 A=(h*s).astype(T);D=(h/s).astype(T)
 X=q.astype(T);P=p.astype(T);last=sum(p);b=0
 for i in range(32768):
  r=np.roll(X,-1)-X;f=r*(1+r*r);f-=np.roll(f,1)
  P=(P+A*f if i else s.astype(T)*(P+T(h/2)*f)).astype('f').astype(T)
  X=(X+D*P).astype('f').astype(T)
  if i%8==7:
   m=sum(P/s);b+=(m-last)**2;last=m
 target=float(list(csv.DictReader(open(tag+'0.csv')))[2]['r8'])
 print(tag,b/32768,target)
 assert abs(b/32768/target-1)<1e-10
