from fractions import Fraction as F
from math import gcd
from itertools import product
def e(x):return (x+F(1,2))//1-x
def calc(m,n,d):
 cuts={F(0),F(1)}|{F(2*j+1,2*m) for j in range(m)}|{(F(2*j+1,2*n)-d)%1 for j in range(n)}
 xs=sorted(cuts)
 result=F(0)
 for x,y in zip(xs,xs[1:]):
  w=y-x;t=(x+y)/2
  result+=12*w*e(m*t)*e(n*(t+d))+m*n*w**3
 g=gcd(m,n);z=(F(m+n,2*g)+F(m*n,g)*d)%1
 model=F(g*g,m*n)*(1-6*z*(1-z))
 assert result==model,(m,n,d)
 return len(xs)-1,result
if __name__=='__main__':
 for d in map(F,['0','1/8','1/4','1/2','-1/7','1/3','1/17']):
  for m,n in [*product(range(1,13),repeat=2),(513,511)]:
   print(m,n,d,*calc(m,n,d))
