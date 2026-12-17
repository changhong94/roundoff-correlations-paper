exec(open('score.py').read().split("p=read('forecast')")[0])
a=read('n64-pred').reshape(32,30);b=read('n64-out').reshape(32,30)
for k in ['seed','a','b','h']:assert np.array_equal(a[k],b[k])
assert np.all(a['seed']==np.arange(87000,87032)[:,None])
I=rng.integers(0,32,(20000,32));y=b['lag'];Y=y.mean(0)
d=abs(y-a['phase']).mean(1)
for k in ('phase','base','probe','prefix'):
 x=(a if k!='prefix' else b)[k]
 loss=abs(y-x).mean(1)
 print(k,'cell / seed / signs',abs(Y-x.mean(0)).mean(),loss.mean(),sum(Y*x.mean(0)>0),ci(d-loss),sum(d<loss))
for j in range(30):
 if j%5==1 or Y[j]*a['phase'][:,j].mean()<0:print(a[0,j],ci(y[:,j]))
with open('full-grid.csv','w') as f:
 w=csv.writer(f);w.writerow(['seed_group','N','h','a','b','phase','static','interior_probe','obs','lo','hi','correct_sign'])
 for fid,tid,ns,seed in [('interior','target',[8,32],83000),('hold','hold-target',[8,32],84000),('n64-pred','n64-out',[64],87000)]:
  p=read(fid);t=read(tid)
  for n in ns:
   if n==64:P,T=a,b
   else:P,T=p[p['n']==n].reshape(-1,30),t[t['n']==n].reshape(-1,30)
   count=len(P)
   I=rng.integers(0,count,(20000,count))
   for j in range(30):
    obs=T['lag'][:,j];u=obs.mean();l,h=np.quantile(obs[I].mean(1),[.025,.975])
    w.writerow([seed,n,*[P[0,j][k] for k in ('h','a','b')],*[P[k][:,j].mean() for k in ('phase','base','probe')],u,l,h,int(u*P['phase'][:,j].mean()>0)])
