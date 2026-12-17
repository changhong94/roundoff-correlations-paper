import numpy as np,csv,sys
R=np.random.default_rng(276501)
I=R.integers(0,64,(20000,64))
def read(f,n):
 v=np.genfromtxt(f+'.csv',names=True,delimiter=',',dtype=None,encoding='utf8').reshape(64,-1,n)
 for k in v.dtype.names:
  if k!='scale':assert np.isfinite(v[k]).all()
 assert np.all(v['index' if 'index' in v.dtype.names else 'id']==np.arange(n))
 assert (v['seed']==v['seed'][0,0,0]+np.arange(64)[:,None,None]).all()
 return v
def ci(x,y=None):
 u=x.mean();v=x[I].mean(1)
 if y is not None:u/=y.mean();v/=y[I].mean(1)
 return '%.5g [%.5g,%.5g]'%(u,*np.quantile(v,[.025,.975]))
def both(p,t,m,n):
 a=read(p+str(m),n);b=read(t+str(m),n)
 for k in ['h','seed','model']:assert np.array_equal(a[k],b[k])
 return a,b
def pick(q,s):return np.take_along_axis(q,s[:,:,None],2)[:,:,0]
if sys.argv[1]=='transfer':
 with open('cross.csv','w') as f:
  w=csv.writer(f);w.writerow('m h split static phase probe obs lo hi sign_hit'.split())
  for m in range(4):
   p,t=both('p','t',m,5)
   y=t['obs'];Y=y.mean(0)
   loss=abs(y-p['phase']).mean((1,2))
   print('model',m)
   for k in ['static','phase','probe']:
    v=p[k];V=v.mean(0);l=abs(y-v).mean((1,2))
    print(k,'%.6g %.6g'%(abs(V-Y).mean(),l.mean()),(V*Y>0).sum(),ci(loss-l))
   for j,i in np.ndindex((6,5)):
    a=p[0,j,i];l,h=np.quantile(y[:,j,i][I].mean(1),[.025,.975])
    hit=int(p[:,j,i]['phase'].mean()*Y[j,i]>0)
    w.writerow([m,a['h'],['1:1','1:2','1:3','2:3','3:5'][i],*[p[:,j,i][k].mean() for k in ['static','phase','probe']],Y[j,i],l,h,hit])
   print('1:2 pred/obs',p['phase'].mean(0)[:,1].round(4),Y[:,1].round(4))
elif sys.argv[1]=='stage':
 for m in range(4):
  p,t=both('sp','st',m,6);sel=p['rate'].argmin(2)
  print('model',m,np.bincount(sel.flatten(),minlength=6),'negative',np.sum(p['rate']<0))
  for k in ['m4','m32','dx']:
   y=t[k];x=pick(y,sel);best=y.mean((0,1)).argmin()
   print(k,'best',best,'selected vs eq,third,MN,best',*[ci(x.mean(1),y[:,:,i].mean(1)) for i in [0,1,5,best]])
   if k=='m4':print('vs best',np.round(x.mean(0)/y[:,:,best].mean(0),3))
elif sys.argv[1]=='units':
 for m in [0,1]:
  p,t=both('up','ut',m,12)
  print('model',m,'median pilot,screen,1 and 8 runs',np.median(p['pilot_ms']),np.median(p['screen_ms']),np.median(t['ms'][:,:,0]),np.median(t['ms'][:,:,:8].sum(2)))
  for k in ['r8','r64','dx']:
   y=t[k];assert (y[:,:,0]==y[:,:,8]).all()
   x=y[:,:,9];best=y[:,:,:8].mean((0,1)).argmin()
   print(k,'best',best,'vs identity,static,global,best',*[ci(x.mean(1),y[:,:,i].mean(1))for i in [0,10,11,best]])
   print('vs identity',np.round(x.mean(0)/y[:,:,0].mean(0),3),'vs static',np.round(x.mean(0)/y[:,:,10].mean(0),3),'geomean',np.exp(np.log(x/y[:,:,10]).mean()))
  print('choice counts',np.bincount([ord(c)-65 for s in p['scale'][:,:,9].flatten() for c in s]))
  print('fixed rate forecast/obs',np.round(p['pred'][:,:,:8].mean(0)/t['r8'][:,:,:8].mean(0),2))

