exec(open('score.py').read().split("p=read('forecast')")[0])
def perf(p,t):
 for k in ['n','seed','h','a','b']:assert np.array_equal(p[k],t[k])
 for n in [8,32]:
  global I
  I=rng.integers(0,64,(20000,64))
  P=p[p['n']==n].reshape(64,30);T=t[t['n']==n].reshape(64,30);y=T['lag'];Y=y.mean(0)
  losses={}
  for k in ['base','phase','probe']:
   x=P[k];d=abs(x-y).mean(1);losses[k]=d
   print(n,k,'cell/seed/signs',round(abs(x.mean(0)-Y).mean(),6),round(d.mean(),6),sum(Y*x.mean(0)>0))
  for k in ['base','probe']:
   v=losses['phase']-losses[k];print('paired vs',k,ci(v),sum(v<0))
  for j in np.where(P['phase'].mean(0)*Y<=0)[0]:
   print('miss',P[0,j]['h'],P[0,j]['a'],P[0,j]['b'],P['phase'].mean(0)[j],ci(y[:,j]))
  for j in (6,11,16):print('1:2',P[0,j]['h'],P['phase'].mean(0)[j],ci(y[:,j]))
for k in ['phase','base','rate']:assert np.array_equal(read('interior')[k],read('forecast')[k])
perf(read('interior'),read('target'))
perf(read('hold'),read('hold-target'))
p=read('stagepred').reshape(64,6,6);t=read('stageout').reshape(64,6,6)
for k in ['seed','h','method']:assert np.array_equal(p[k],t[k])
assert np.all(p['method']==np.arange(6))
print('nonpositive',sum(p['rate'].flatten()<=0))
a=p['rate'].argmin(2);I=rng.integers(0,64,(20000,64))
def pick(x,a):return np.take_along_axis(x,a[...,None],2).squeeze(2)
print('stage cost pilot, reduce all, targets all',np.median(p[:,0,0]['pilot_ms']),np.median(p['reduce_ms'].sum((1,2))),np.median(t['ms'].sum((1,2))))
with open('stage-summary.csv','w') as f:
 w=csv.writer(f);w.writerow('h method times_selected mean_rate mean_obs mean_dx mean_dE'.split())
 for j in range(6):
  h=p[0,j,0]['h']
  for k in range(6):w.writerow([h,k,sum(a[:,j]==k),p[:,j,k]['rate'].mean(),*[t[:,j,k][v].mean() for v in ['obs','qerr','energy']]])
  u=pick(t['obs'],a)[:,j];y=t['obs'][:,j,:];print('h',h,'counts',np.bincount(a[:,j],minlength=6),'best',y.mean(0).argmin(),'vs eq',ci(u,y[:,0]),'vs MN',ci(u,y[:,5]),'vs best',ci(u,y[:,y.mean(0).argmin()]))
  print('ratios pred/obs',np.round(p[:,j,:]['rate'].mean(0)/y.mean(0),3))
for k in ['obs','qerr','energy']:
 v=t[k];x=pick(v,a).mean(1);best=t['obs'].mean((0,1)).argmin()
 print(k,'means',v.mean((0,1)), 'best fixed J',best, 'vs eq',ci(x,v[:,:,0].mean(1)), 'vs MN',ci(x,v[:,:,5].mean(1)), 'vs best',ci(x,v[:,:,best].mean(1)))
b=read('interior-time')
with open('final-cost.csv','w') as out:
 w=csv.writer(out);w.writerow('n h cells phase_ms probe_ms target_ms ratio q25 q75'.split())
 for n in [8,32,64]:
  for g in range(13):
   v=b[(b['n']==n)&(b['grid']==g)];r=v['target_ms']/v['phase_ms'];assert len(r)==7
   row=[n,v[0]['h'],v[0]['k'],*[np.median(v[k+'_ms']) for k in ('phase','probe','target')],*np.quantile(r,[.5,.25,.75])]
   w.writerow(row)
   if g==12:print('full timing',row)
  print('timing ratios',[round(np.median((v:=b[(b['n']==n)&(b['grid']==g)])['target_ms']/v['phase_ms']),2) for g in range(12)])

