import numpy as np,csv
def read(f):
 a=np.genfromtxt(f+'.csv',names=True,delimiter=',')
 for k in a.dtype.names:assert np.isfinite(a[k]).all()
 return a
rng=np.random.default_rng(762512)
def ci(x,den=None):
 def agg(a):
  return a.mean(),a[I].mean(1)
 u,v=agg(x)
 if den is not None:
  c,d=agg(den);u/=c;v/=d
 return '%.5f [%.5f, %.5f]'%(u,*np.quantile(v,[.025,.975]))
p=read('forecast');t=read('target')
for k in ['n','seed','h','a','b']:assert np.array_equal(p[k],t[k])
assert len(set(zip(*[p[k] for k in ('n','seed','h','a','b')])))==3840
with open('cells.csv','w') as out:
 w=csv.writer(out);w.writerow('n h a b static phase probe obs lo hi sign_hit blockrate'.split())
 for n in [8,32]:
  print('N',n)
  I=rng.integers(0,64,(20000,64))
  T=t[t['n']==n].reshape(64,30);P=p[p['n']==n].reshape(64,30)
  y=T['lag'];Y=y.mean(0)
  losses={}
  for k in ['base','phase','probe']:
   x=P[k];d=np.abs(x-y).mean(1);losses[k]=d
   print(k,'cell/seed MAE, signs',np.abs(x.mean(0)-Y).mean(),d.mean(),sum(Y*x.mean(0)>0))
  for k in ['base','probe']:
   v=losses['phase']-losses[k];print('paired vs',k,ci(v),sum(v<0))
  for j,c in enumerate(P[0]):
   lo,hi=np.quantile(y[:,j][I].mean(1),[.025,.975])
   hit=int(Y[j]*P['phase'][:,j].mean()>0)
   row=[n,c['h'],int(c['a']),int(c['b']),*[P[k][:,j].mean() for k in ['base','phase','probe']],Y[j],lo,hi,hit,T['block'][:,j].mean()]
   w.writerow(row)
   if j%5==1 or not hit:print('cell',*(round(a,5) for a in row[:-1]))
  rates=P['rate'].reshape(64,6,5);b=T['block'].reshape(64,6,5)
  choice=rates.argmin(2)
  pred=np.take_along_axis(b,choice[...,None],axis=2).squeeze(-1)
  print('choices',np.bincount(choice.flatten(),minlength=5),'negative rates',(rates<0).sum())
  print('mean rate by split',b.mean((0,1)))
  print('selected vs 1:1,1:2',ci(pred.mean(1),b[:,:,0].mean(1)),ci(pred.mean(1),b[:,:,1].mean(1)))
  print('rate ratios by h 1:2/eq, selected/1:2',b.mean(0)[:,1]/b.mean(0)[:,0],pred.mean(0)/b.mean(0)[:,1])
a=read('la');I=rng.integers(0,128,(20000,128))
assert len(set(zip(a['seed'],a['gamma'],a['mode'])))==1152
for gamma in [1,16,64]:
 A=[np.sort(a[(a['gamma']==gamma)&(a['mode']==m)],order='seed') for m in range(3)]
 print('LA',gamma,'touched',A[0]['active'].mean(),'temps',[round(q['temp'].mean(),6) for q in A],'ms',[round(np.median(q['ms']),3) for q in A])
 for k in ['block','terminal']:
  x,y,z=[q[k] for q in A]
  print(k,'split/eq',ci(y,x),'sel/eq',ci(z,x),'split/sel',ci(y,z))
b=read('time')
with open('timing.csv','w') as o:
 w=csv.writer(o);w.writerow('n h cells phase_ms probe_ms target_ms target_over_phase ratio_q25 ratio_q75'.split())
 for n in [8,32,64]:
  for g in range(13):
   q=b[(b['n']==n)&(b['grid']==g)]
   assert len(q)==7
   ratio=q['target_ms']/q['phase_ms']
   row=[n,q[0]['h'],int(q[0]['k']),*[np.median(q[k+'_ms']) for k in ['phase','probe','target']],*np.quantile(ratio,[.5,.25,.75])]
   w.writerow(row)
   if g in [0,1,2,3,4,5,11,12]:print('cost',*(round(v,4) for v in row))

