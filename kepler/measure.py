from predict import *
from symmetry import invariant
def run(first,n):
 out=[]
 for h,a,b in pairs:
  q,p=initial(first,n)
  f=a/(a+b)
  F=force('kepler',q)
  z=invariant('kepler',q,p)
  prev=0;lag=sq=0
  for j in range(round(4.096/h)):
   p=rounded(p+(h*(1-f) if j else h/2)*F)
   q=rounded(q+h*p)
   F=force('kepler',q)
   p=rounded(p+h*f*F)
   new=invariant('kepler',q,p+h*(.5-f)*F)
   d=new-z
   lag=lag+(d*prev).sum(1)
   sq=sq+(d*d).sum(1)
   prev,z=d,new
  out.append(lag/sq)
 return np.array(out)
cal=run(731000,64)
np.save('cal',cal)
est=np.load('prediction.npy')[:,4]
r=np.sort(abs(est[:,:64]-cal).max(0))[61]
np.save('radius',r)
print(r,flush=True)
np.save('test',run(731064,96))
