from fractions import Fraction as F
from pathlib import Path
seen=set()
for line in Path('kernel.txt').read_text().splitlines():
 m,n,d,k,y=map(F,line.split())
 seen.add((m,n,d))
 cuts={F(0),F(1)}
 for a,b in [(m,0),(n,d)]:
  for j in range(-int(a),2*int(a)):
   t=(j+F(1,2))/a-b
   if 0<t<1:cuts.add(t)
 xs=sorted(cuts)
 assert len(xs)==k+1
 def f(t):return (round(m*t)-m*t)*(round(n*(t+d))-n*(t+d))
 total=sum((b-a)*(8*f((3*a+b)/4)-4*f((a+b)/2)+8*f((a+3*b)/4)) for a,b in zip(xs,xs[1:]))
 assert total==y
assert len(seen)==1015
print('1015 OK')
