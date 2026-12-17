import numpy as np
D=np.load('history.npz')
s,d,y,f=[D[k] for k in ('s','d','y','f')]
def moment(x):return x.reshape(len(x),-1,6,5).mean((1,3))
def coef(x):return np.clip(moment(d*(x-s))/moment(d**2),0,1)
if __name__=='__main__':
 for val in [f,y]:
  l=coef(val);print(l)
  pred=s+d*np.repeat(l,5,1)[:,None,:]
  print('rmse',np.sqrt(moment((pred-y)**2).mean(1)), 'mae',abs(pred-y).mean((1,2)))
 print('switch',np.sqrt(moment((D['sw']-y)**2).mean(1)),abs(D['sw']-y).mean((1,2)))
 print('cross',moment(d*(f-y)))
