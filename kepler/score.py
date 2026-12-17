from predict import *
p=np.load('prediction.npy')[:,:5,64:]; y=np.load('test.npy')
e=p-y[:,None]
r=float(np.load('radius.npy'))
for mask in (np.ones(30,bool),np.array([a!=b for _,a,b in pairs])):
 d=e[mask]
 loss=abs(d).mean(0)
 print('cell',abs(d.mean(2)).mean(0),'seed',loss.mean(1),'sign',((p[mask].mean(2)*y[mask].mean(1)[:,None])>0).sum(0))
 delta=loss[4]-loss[1]
 print('delta',delta.mean(),np.quantile(np.random.default_rng(4901).choice(delta,(20000,96)).mean(1),[.025,.975]),(delta<0).sum())
f=p[:,4]
ok=abs(f)>r
print('R',r,'cover',sum(abs(f-y).max(0)<=r),'calls',ok.sum(),'wrong',((f*y<=0)&ok).sum(),'any error',((f*y<=0)&ok).any(0).sum(),'all errors', (f*y<=0).sum())
