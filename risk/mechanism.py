from analyze import *
np.set_printoptions(precision=6,suppress=True)
components=[]
for i in range(5):
 t=np.fromfile('rep'+str(i)).reshape(256,32,2,30,8)
 assert np.allclose(t[:,0,0,:,1],p['adaptive'][i],atol=1e-13,rtol=0)
 assert np.allclose(t[:,0,1,:,1],p['switch'][i],atol=1e-13,rtol=0)
 assert np.allclose(t[:,:,:,:,0],f[i,:,None,None,:],atol=1e-13,rtol=0)
 assert np.max(abs(t[...,1]-t[...,0]-t[...,2:6].sum(-1)))<1e-12
 A=t[:,:,0];B=t[:,:,1]
 m=(f[i]-y[i])[:,None,:]
 dense=(A[...,1]-A[...,0])**2-(B[...,1]-B[...,0])**2
 net=(A[...,1]-y[i,:,None,:])**2-(B[...,1]-y[i,:,None,:])**2
 x=2*m[...,None]*(A-B)[...,2:7]
 assert np.max(abs(x[...,:4].sum(-1)+dense-net))<1e-12
 cross=net-dense
 print('clipped',t[...,7].sum(),'cross sd across permutations',cross.mean((0,2)).std()*1e6)
 components.append(np.concatenate((dense[...,None],cross[...,None],net[...,None],x),axis=-1).mean(2)*1e6)
Z=np.array(components)
print('dense cross net stop linear ratio gate oracle')
for idx in [Z[:,:,0],Z.mean(2)]:
 print('by model',idx.mean(1));print('overall',idx.mean((0,1)))
 for j in range(8):
  print(j, CI(idx[:,:,j])[0])
np.save('decomp',Z)
