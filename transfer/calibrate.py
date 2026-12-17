import numpy as np
p=np.loadtxt('forecasts.csv',delimiter=',').reshape(4,160,30,-1)[:,:64]
y=np.loadtxt('cal.csv',delimiter=',').reshape(4,64,30,-1)
assert np.array_equal(p[:,:,:,:5],y[:,:,:,:5])
r=np.sort(abs(p[:,:,:,9]-y[:,:,:,10]).max(2),axis=1)[:,61]
np.savetxt('radius.txt',r)
print('radii',r)
