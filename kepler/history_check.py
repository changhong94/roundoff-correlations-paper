from pathlib import Path
import sys,csv
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from phase_forecast import *
for first,file in [(19000,'out_kepler.csv'),(17000,'out_kepler_second.csv')]:
 rows=list(csv.DictReader(open(root/'history'/file)))
 obs={(float(r['h']),int(r['a']),int(r['b']),int(r['seed'])):float(r['rho']) for r in rows}
 q,p=coarse('kepler',*initial(first))
 t=(q*q).sum(-1,keepdims=True)+.25
 F=-q/t**1.5
 J=-(p+3*q*(q*p).sum(-1,keepdims=True)/(-t))/t**1.5
 u,v=[np.abs(np.spacing(r.astype('f')).astype(float)) for r in [p,q]]
 S,D=(q[...,::-1]*u)**2,(p[...,::-1]*v)**2
 T=lambda z:z.sum((0,2,3))
 base=T(2*S+D)
 def K(m,n,d):
  g=math.gcd(m,n)
  r=np.abs(((m+n)/(2*g)+m*n/g*d+.5)%1-.5)
  return (1-6*r+6*r*r)*g**2/(m*n)
 errors=[]
 for h in STEPS:
  for a,b in PAIRS:
   y=np.array([obs[h,a,b,i] for i in range(first,first+60)])
   x=h*h*J/((a+b)*u)
   shared=T(S)*K(a,b,0)
   same=T(S*(K(a,a,x)+K(b,b,x))+D*K(1,1,h*h*F/v))
   mixed=T(S*K(b,a,2*x))
   power=base+2*T(S*K(b,a,x))
   num=shared+same+mixed
   estimates=np.array([shared/base,(shared+same)/base,num/base,(shared+same)/power,num/power])
   errors.append(estimates-y)
   if (h,a,b)==(.001,1,2):print(first,'primary',estimates.mean(1),y.mean())
 E=np.array(errors)
 print('static, same+shared, no denom correction, no mixed numerator, full')
 print('cell MAE',abs(E.mean(2)).mean(0),'seed MAE',abs(E).mean((0,2)))
 print('1:2 cell MAE',abs(E[1::5].mean(2)).mean(0))
 w=np.random.default_rng(4901).multinomial(60,[1/60]*60,10000).T/60
 m=abs(E@w).mean(0)
 print('paired cell MAE gap 95%',np.quantile(m[:-1]-m[-1],[.025,.975],axis=1))
 np.save(str(first),E)
