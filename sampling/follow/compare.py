from score import *
z=loss['joint']
for key in ('static','regular','uniform','gateU','alloc'):
 d=z-loss[key]
 print('system99',key,np.quantile(np.einsum('ijk,ik->ij',w,d),[.005,.995],axis=1))
 print('wins', (d<0).sum(1),'ties',(d==0).sum(1))
for j in range(5):
 print(j,'distr',np.unique(a[j,:,:,3],return_counts=True))
 for k in ('joint','gateU','static','uniform'):
  assert (np.isfinite(p[k])).all()
