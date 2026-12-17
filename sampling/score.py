import numpy as np
names=['chain','rotor','ring','field','Kepler']
def forecasts(m):
 return np.stack([np.loadtxt(f'pred-{m}-{j}').reshape(160,30,4) for j in range(5)])
def gate(z):return np.where(abs(z[:,:, :,0]-z[:,:,:,1])>3*z[:,:,:,2],z[:,:,:,0],z[:,:,:,1])
a=forecasts(2);b=forecasts(1);c=forecasts(3)
for x in (a,b,c):assert (x[:,:,:,3].sum(2)==60).all()
u=forecasts(128)[:,:,:,0];assert np.allclose(c[:,:,:,0],u,rtol=0,atol=1e-14)
p={'static':a[:,:,:,1],'regular':forecasts(129)[:,:,:,0],'uniform':u,'equalHT':b[:,:,:,0],'alloc':a[:,:,:,0],'gateU':gate(c),'gateHT':gate(b),'joint':gate(a),'dense':forecasts(512)[:,:,:,0]}
y=np.stack([np.loadtxt(f'obs--1-{j}').reshape(160,30,3)[:,:,0] for j in range(5)])
assert np.isfinite(y).all()
rng=np.random.default_rng(52153)
w=rng.multinomial(160,[1/160]*160,(5,20000))/160
loss={k:np.abs(t-y).mean(2) for k,t in p.items()}
np.set_printoptions(precision=7,suppress=True)
for k,t in p.items():
 d=loss['joint']-loss[k]
 draws=np.einsum('ijk,ik->ij',w,d)
 print(k,loss[k].mean(1),loss[k].mean(),'net',d.mean(),np.quantile(draws.mean(0),[.025,.975]))
 if k in ['static','uniform','gateU','gateHT','alloc','regular']:
  print('bounds',np.quantile(draws,[.005,.995] if k=='uniform' else [.025,.975],axis=1))
 print('dense err',abs(t-p['dense']).mean((1,2)))
 if k in ['joint','static','uniform','gateU']:
  e=abs(t-y)
  r=np.sort(e[:,:64].max(2))[:,61]
  ok=abs(t[:,64:])>r[:,None,None]
  print('rad',r,'coverage',(e[:,64:].max(2)<=r[:,None]).sum(1),'issued',ok.sum((1,2)),'err',((t[:,64:]*y[:,64:]<=0)&ok).sum((1,2)))
use=p['joint']!=p['static']
counts=32*(2+a[:,:,:,3])
print('full selections',use.sum((1,2)), 'min,max',counts.min(),counts.max())
print('n by system',np.percentile(counts,[10,50,90],axis=(1,2)))
print('FULL median', [np.median(x[k]) for x,k in zip(counts,use)])
print('unequal')
for k in ['static','uniform','gateU','joint']:
 print(k,abs(p[k]-y).reshape(5,160,6,5)[:,:,:,1:].mean((1,2,3)))
