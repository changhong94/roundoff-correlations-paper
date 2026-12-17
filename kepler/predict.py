from phase_forecast import *
pairs=[(h,a,b) for h in STEPS for a,b in PAIRS]
if __name__=='__main__':
 allp=[]
 for start in range(731000,731160,32):
  q,p=coarse('kepler',*initial(start,32))
  t=(q*q).sum(-1,keepdims=True)+.25
  F=-q/t**1.5
  J=-p/t**1.5+3*q*(q*p).sum(-1,keepdims=True)/t**2.5
  u,v=[np.abs(np.spacing(r.astype('f')).astype(float)) for r in [p,q]]
  S,D=(q[...,::-1]*u)**2,(p[...,::-1]*v)**2
  T=lambda z:z.mean((0,2,3))
  B=T(2*S+D)
  block=[]
  for h,a,b in pairs:
   x=h*h*J/((a+b)*u)
   H=T(S)*kernel(a,b,0)
   P=T(S*(kernel(a,a,x)+kernel(b,b,x))+D*kernel(1,1,h*h*F/v))
   M=T(S*kernel(b,a,2*x))
   W=2*T(S*kernel(b,a,x))
   block.append(np.array([H/B,(H+P)/B,(H+P+M)/B,(H+P)/(B+W),(H+P+M)/(B+W),B,H,P,M,W]))
  allp.append(block)
 np.save('prediction',np.concatenate(allp,axis=2))
