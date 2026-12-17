import numpy as np
def load(s):return np.loadtxt(s+'.csv',delimiter=',')
p=load('forecasts').reshape(4,160,30,10)
y=np.concatenate([load('cal').reshape(4,64,30,25),load('test').reshape(4,96,30,25)],axis=1)
v=load('alternate').reshape(4,3,30,2)
print('alternate',abs(v[:,:,:,0]-p[:,:,:,9][:,[0,64,159]]).max(),abs(v[:,:,:,1]-y[:,:,:,10][:,[0,64,159]]).max())
assert abs(v[:,:,:,0]-p[:,:,:,9][:,[0,64,159]]).max()<1e-10
assert abs(v[:,:,:,1]-y[:,:,:,10][:,[0,64,159]]).max()<1e-7
for m,r in enumerate(np.loadtxt('radius.txt')):
 f=p[m,64:,:,9]
 for j in [10,15,20]:
  z=y[m,64:,:,j]
  print(m,j,'old radius coverage',sum(abs(z-f).max(1)<=r),'wrong signs',((abs(f)>r)&(z*f<=0)).sum(),'recalibrated radius',np.sort(abs(y[m,:64,:,j]-p[m,:64,:,9]).max(1))[61])
