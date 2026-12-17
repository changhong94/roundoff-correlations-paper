import csv,numpy as np
R=np.random.default_rng(99422);I=R.integers(0,128,(20000,128))
def ci(x,y=None):
 a,b=x.mean(),x[I].mean(1)
 if y is not None:a/=y.mean();b/=y[I].mean(1)
 return [a,*np.quantile(b,[.025,.975,.0125,.9875,.00625,.99375])]
def read(f):return np.genfromtxt(f+'.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
P,T=read('hp').reshape(128,2,5),read('ht').reshape(128,2,5)
for k in ('seed','h','model','index'):assert np.array_equal(P[k],T[k])
for j in [0,1]:
 print('HMF', P[0,j,1]['h'],P[:,j,1]['phase'].mean(),ci(T[:,j,1]['obs'])[:3])
with open('holdout.csv','w') as out:
 w=csv.writer(out);w.writerow('model arithmetic h metric base ratio lo95 hi95 lo975 hi975 lo9875 hi9875'.split())
 for m in (0,1):
  p=read('hp'+str(m)).reshape(128,4,5)
  for mode in ['mix','fp']:
   t=read(mode+str(m)).reshape(128,4,5)
   for k in ['seed','h','id']:assert np.array_equal(p[k],t[k])
   for k in ['r8','r64','dx','dround']:
    y=t[k];assert np.array_equal(y[:,:,0],y[:,:,1])
    for h in range(4):
     for b,name in [(0,'identity'),(3,'spacing'),(4,'global')]:
      a=ci(y[:,h,2],y[:,h,b]);w.writerow([m,mode,p[0,h,0]['h'],k,name,*a])
      if (h==0 and name!='global') or (k=='r8' and name=='spacing'):
       print(m,mode,p[0,h,0]['h'],k,name,np.round(a[:3]+a[-2:],4))

