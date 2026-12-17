import numpy as np
p=np.loadtxt('forecasts.csv',delimiter=',').reshape(4,160,30,10)[:,64:]
y=np.loadtxt('test.csv',delimiter=',').reshape(4,96,30,25)
assert np.array_equal(y[:,:,:,:5],p[:,:,:,:5])
r=np.loadtxt('radius.txt')
assert np.isfinite(y).all() and np.isfinite(p).all()
for m,label in enumerate(['chain','rotor','ring','field']):
 print(label)
 z=y[m,:,:,10];a=p[m,:,:,5:];f=a[:,:,4]
 for mask in [np.ones(30,bool),p[m,0,:,3]!=p[m,0,:,4]]:
  e=a[:,mask]-z[:,mask,None];loss=abs(e).mean(1)
  print('seed',loss.mean(0),'cell',abs(e.mean(0)).mean(0))
  for baseline in [1,0]:
   d=loss[:,4]-loss[:,baseline]
   ci=np.quantile(np.random.default_rng(4901).choice(d,(20000,96)).mean(1),[.00625,.99375])
   print('diff vs',baseline,d.mean(),ci,sum(d<0))
 for t in [r[m],.12459889493020751]:
  ok=abs(f)>t;wrong=f*z<=0
  print('radius',t,'covered',sum(abs(f-z).max(1)<=t),'calls',ok.sum(),'wrong',(ok&wrong).sum(),'any',(ok&wrong).any(1).sum(),'raw',wrong.sum())
 ref=y[m,:,:,5]
 for j in [10,15,20]:
  u,b,A,B,C=y[m,:,:,j:j+5].transpose(2,0,1)
  assert (abs(u-ref)<=b+1.e-13).all() and abs(A+B+C-u).max()<1.e-10
  print('read',j,'mae',abs(u-ref).mean(),'max',abs(u-ref).max(),'certified',(abs(ref)>b).sum(),'flips',(u*ref<0).sum(),'mean flips',(u.mean(0)*ref.mean(0)<0).sum(),'A B C',A.mean(),B.mean(),C.mean(),'mean',u.mean())
  print('1:2 h=.001',u[:,6].mean(),A[:,6].mean(),B[:,6].mean(),C[:,6].mean())
