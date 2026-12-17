from analyze import *
# Independent scalar fit including direct projection, both panels
hist=np.load('history.npz')
for target,weight in [('f',T),('y',L)]:
 for i in range(5):
  for j in range(6):
   a=hist['d'][i,:,j*5:j*5+5].flatten();b=(hist[target]-hist['s'])[i,:,j*5:j*5+5].flatten()
   assert abs(np.clip(np.linalg.lstsq(a[:,None],b,rcond=None)[0][0],0,1)-weight[i,j])<1e-12
print('fits checked')
for k in [p['raw'],p['direct'],p['densefit']]:
 assert np.isfinite(k).all()
e=f-y
for x in [d,f-s,d-(f-s)]:
 v=x*e*1e6
 print('cross',v.mean(),CI(v.mean(2))[0],v.mean((1,2)))
for i in ['densefit','direct']:
 print(i, 'risk at history by empirical target', ((hist['s']+hist['d']*ex(T if i=='densefit' else L)-hist['y'])**2).mean())
print('winner margin CIs')
h=(((s+d-y)**2-(s-y)**2).reshape(5,-1,6,5)).mean(-1)
ci=np.quantile(np.einsum('ikl,ilj->ikj',w,h),[.025,.975],axis=1)
print(((ci[0]*ci[1])<=0).sum())
