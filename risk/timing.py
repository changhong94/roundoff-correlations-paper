from analyze import *
t=np.loadtxt('wall')
assert len(t)==1400
for j,k in enumerate(['direct','densefit','adaptive','switch','dense','static','raw']):
 z=t[t[:,3]==j]
 vals=[]
 for i in range(5):
  a=z[z[:,0]==i]
  for row in a:assert abs(row[5]-p[k][i,int(row[2])-32].sum())<1e-9
  vals.append(np.mean([np.median(a[a[:,2]==i,4]) for i in range(32,40)]))
 print(k,np.round(vals,4),np.mean(vals))
