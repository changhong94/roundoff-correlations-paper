from fit import moment
import numpy as np
L,T,C,Z,M=np.loadtxt('params').reshape(5,5,6)
params=np.load('matched.npz')
def ex(v):return np.repeat(v,5,1)[:,None,:]
def data(k,n):return np.stack([np.loadtxt(k+str(i)).reshape(256,30,n) for i in range(5)])
u=data('pred-3-',4);a=data('pred-2-',4)
y=data('obs--1-',3)[...,0]
f=data('pred-512-',4)[...,0]
s=u[...,1];d=u[...,0]-s
assert np.isfinite(y).all()
assert np.all(u[...,3]==2) and (a[...,3].sum(2)==60).all()
def gate(z):return np.where(abs(z[...,0]-s)>3*z[...,2],z[...,0],s)
p={'static':s,'raw':s+d,'switch':gate(u),'adaptive':gate(a),'dense':f,'densefit':s+d*ex(T),'direct':s+d*ex(L),'cellfit':s+d*params['slope'][:,None,:],'historymean':params['mean'][:,None,:]+s*0,'tunedgate':s+np.where(abs(d)>ex(params['threshold'])*u[...,2],d,0)}
w=np.random.default_rng(54139).multinomial(256,[1/256]*256,(5,20000))/256
def CI(x):
 b=np.einsum('ijk,ik->ij',w,x)
 return np.quantile(b.mean(0),[.025,.975]),np.quantile(b,[.005,.995],axis=1)
def results():
 np.set_printoptions(precision=7,suppress=True)
 print('frozen direct, densefit')
 print(L);print(T)
 print('costs (MSE x 1e6, MAE, direct minus comparator, paired CI x 1e6)')
 losses={k:np.mean((x-y)**2,2)*1e6 for k,x in p.items()}
 for k,l in losses.items():
  diff=losses['direct']-l;ci,sub=CI(diff)
  print(k,l.mean(1).round(4),l.mean(),abs(p[k]-y).mean(),diff.mean(),ci)
  if k in ['densefit','switch','adaptive','cellfit']:print('intervals',sub)
 print('by group raw vs static train vs test',((L>.5)==(moment((s+d-y)**2)<moment((s-y)**2))).sum())
 print('predicted signed cross and observed x1e6',C*1e6,moment(d*(f-y))*1e6)
 print('signs',(C*moment(d*(f-y))>0).sum())
 for k in ['adaptive','direct','switch','densefit']:
  print(k,'MAE by system',abs(p[k]-y).mean((1,2)), 'loss against dense',1e6*((p[k]-f)**2).mean())
 for k in ['switch','densefit','adaptive']:
  x=p['direct'];r=p[k];print('decomposition vs',k)
  for t in [(x-f)**2-(r-f)**2,2*(x-r)*(f-y),(x-y)**2-(r-y)**2]:
   print(t.mean()*1e6,CI(t.mean(2)*1e6)[0])
 print('mean residual estimate',1e6*moment((p['direct']-y)**2).mean(1))
if __name__=='__main__':results()
