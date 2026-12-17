import numpy as np,csv
R=np.random.default_rng(309);I=R.integers(0,48,(20000,48))
def read(s):return np.genfromtxt(s+'.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
def ci(x,y):
 v=x[I].mean(1)/y[I].mean(1)
 return [x.mean()/y.mean(),*np.quantile(v,[.025,.975,.005,.995])]
P=read('gp5').reshape(48,2,5);T=read('gt5').reshape(48,2,5)
print('Toda',[(q,abs(P[q].mean(0)-T['obs'].mean(0)).mean(),abs(P[q]-T['obs']).mean(),sum((P[q].mean(0)*T['obs'].mean(0)>0).flatten())) for q in ('phase','static','probe')])
with open('gated.csv','w') as out:
 w=csv.writer(out);w.writerow('model h gate diff metric base ratio lo95 hi95 lo99 hi99'.split())
 for m in range(5):
  p=read('gp'+str(m)).reshape(48,5)
  v=read('gt'+str(m)).reshape(48,5,5)
  t=np.sort(v,axis=2,order='mode')
  assert np.all(t['mode']==np.arange(5)) and np.all(t['h']==p['h'][:,:,None]) and np.all(t['seed']==p['seed'][:,:,None])
  print('model',m,'active',np.round(p['gate'].mean(0),3),'diff',np.round(p['diff'].mean(0),3))
  print('median times',np.median(p['ms_pilot']),np.median(p['ms_choose']),np.median(t['ms'][:,:,0],axis=0).round(2),np.median(t['ms'][:,:,3]/t['ms'][:,:,0]))
  for key in ['r8','r64','dx']:
   q=t[key];assert np.array_equal(q[:,:,0],q[:,:,4])
   for j in range(6):
    if j==5:y=q.mean(1);z=p.flatten();h=-1.
    else:y=q[:,j,:];z=p[:,j];h=p[0,j]['h']
    for u in range(3):
     a=ci(y[:,3],y[:,u]);w.writerow([m,h,z['gate'].mean(),z['diff'].mean(),key,u,*a])
   if key=='r8':print('vs spacing by h',(q[:,:,3].mean(0)/q[:,:,1].mean(0)).round(3))
   print(key,*(np.round(ci(y[:,3],y[:,u])[:1]+ci(y[:,3],y[:,u])[-2:],4) for u in range(3)))
