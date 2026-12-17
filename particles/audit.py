import numpy as np
data=np.loadtxt('sample.txt')
def accel(q):
 r=q[None,:,:]-q[:,None,:]
 t=(r*r).sum(-1)+.25
 return (r/(len(q)*t**1.5)[:,:,None]).sum(1)
def rk(q,p,h):
 a=accel(q)
 b=accel(q+h*p/2)
 c=accel(q+h*p/2+h*h*a/4)
 d=accel(q+h*p+h*h*b/2)
 return q+h*p+h*h*(a+b+c)/6,p+h*(a+2*b+2*c+d)/6
def kernel(m,n,d):
 g=np.gcd(m,n)
 z=np.mod((m+n)/(2*g)+m*n/g*d,1)
 return (1-6*z*(1-z))*g*g/(m*n)
for n in [8,32,64]:
 s=data[data[:,0]==n];q,p=s[:,1:3],s[:,3:5]
 assert (s==s.astype('f')).all()
 H=[]
 for step in range(128):
  u,v=rk(q,p,.016)
  r=u[None,:,:]-u[:,None,:];w=v[None,:,:]-v[:,None,:]
  t=(r*r).sum(2)[:,:,None]+.25
  jerk=((w-3*r*(r*w).sum(2)[:,:,None]/t)/(n*t**1.5)).sum(1)
  H.append([u,v,accel(u),jerk])
  q,p=rk(q,p,.032)
 q,p,F,J=np.array(H).transpose(1,0,2,3)
 u=abs(np.spacing(p.astype('f'))).astype(float);v=abs(np.spacing(q.astype('f'))).astype(float)
 S=(q[:,:,::-1]*u)**2;D=(p[:,:,::-1]*v)**2
 a=np.genfromtxt(('n64-pred' if n==64 else 'hold')+'.csv',delimiter=',',names=True)
 if n!=64:a=a[a['n']==n]
 errors=[]
 for row in a[:30]:
  h,i,j=row['h'],int(row['a']),int(row['b'])
  x=h*h*J/((i+j)*u);y=h*h*F/v
  cov=(S*(kernel(i,i,x)+kernel(j,j,x)+kernel(i,j,0)+kernel(j,i,2*x))+D*kernel(1,1,y)).sum()
  var=(S*(2+2*kernel(j,i,x))+D).sum()
  errors.append(abs(cov/var-row['phase']))
 print('N',n,'30 forecasts, max difference',max(errors))
 assert max(errors)<1e-8
 # Independent production-stencil test using ordered pair updates and NumPy FP32 arrays.
 if n==64:
  q,p=s[:,1:3].astype('f'),s[:,3:5].astype('f')
  def force(q):
   x=q[None,:,:]-q[:,None,:];r=(x*x).sum(2)+np.float32(.25)
   a=x*(np.float32(1)/(n*r*np.sqrt(r)))[:,:,None]
   return np.add.accumulate(a,axis=1,dtype=np.float32)[:,-1,:]
  def charge(q,p):
   a,b=q.astype(float),p.astype(float)
   return sum(a[:,0]*b[:,1]-a[:,1]*b[:,0])
  for h0 in [.001,.016]:
   q,p=s[:,1:3].astype('f'),s[:,3:5].astype('f')
   h=np.float32(h0);f=force(q);values=[charge(q,p)]
   for j in range(round(4.096/h0)):
    p+=h*np.float32(2/3 if j else .5)*f
    q+=h*p;f=force(q);p+=h*np.float32(1/3)*f;values.append(charge(q,p))
   dz=np.diff(values);lag=dz[1:]@dz[:-1]/(dz@dz)
   obs=np.genfromtxt('n64-out.csv',names=True,delimiter=',')
   err=abs(lag-obs[(obs['h']==h0)&(obs['a']==1)&(obs['b']==2)]['lag'][0])
   print(h0,'native lag discrepancy',err)
   assert err<1e-10
