exec(open('score.py').read().split("p=read('forecast')")[0])
prec=read('prec').reshape(2,64,6,3,3)
for j,n in enumerate([8,32]):
 P=read('sp'+str(n)).reshape(64,6,6);T=read('st'+str(n)).reshape(64,6,6)
 I=rng.integers(0,64,(20000,64))
 for k in ['seed','h','method']: assert np.array_equal(P[k],T[k])
 assert np.all(P['seed']==np.arange(86000,86064)[:,None,None])
 assert np.all(T['method']==np.arange(6))
 B=prec[j]
 assert (B['seed']==T['seed'][:,:,:,None][:,:,:3,:]).all()
 for x,y in [('rate','obs'),('dx','qerr'),('energy','energy')]:
  err=abs(B[x][:,:,:,1]-T[y][:,:,[0,1,5]]).max();print(x,n,'independent max',err)
  assert err<1e-18
 a=P['rate'].argmin(2)
 print('selected',np.bincount(a.flatten(),minlength=6),'negative',(P['rate']<=0).sum())
 for key in ('obs','qerr','energy'):
  v=T[key];select=np.take_along_axis(v,a[...,None],2).squeeze(-1).mean(1)
  print(key,'sel/eq,1:3rd,MN',*[ci(select,v[:,:,k].mean(1)) for k in [0,1,5]])
 print('median all36',np.median(P['pilot_ms'][:,0,0]+P['reduce_ms'].sum((1,2))),np.median(T['ms'].sum((1,2))))
 for m in range(3):
  for k in ('rate','dx','energy','vs_double'):
   if m==0 and k in ('rate','vs_double'):continue
   v=B[k][:,:,:,m].mean(1)
   print(n,m,k,'w=1/3 vs eq,MN',ci(v[:,1],v[:,0]),ci(v[:,1],v[:,2]))
  if m:
   for k in ['rate','dx','vs_double','energy']:
    q=B[k][:,:,:,m].mean(0)
    print(m,k,'vs MN by h',np.round(q[:,1]/q[:,2],3))
for n in [8,32]:
 P=read('sp'+str(n)).reshape(64,6,6)
 T=read('st'+str(n)).reshape(64,6,6)
 for j in range(6):
  rates=P[:,j]['rate'].mean(0);obs=T[:,j]['obs'].mean(0)
  print(n,j,rates.argmin(),obs.argmin(), 'J vs MN predicted, observed', round(rates[1]/rates[5],3),round(obs[1]/obs[5],3))
