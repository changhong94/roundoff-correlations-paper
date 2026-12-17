from fit import *
# mean squared loss minimizer over convex segment, per system x step
with open('params','w') as out:
 for k in (coef(y),coef(f),moment(d*(f-y)),moment(d*d),moment((f-y)**2)):
  np.savetxt(out,k)
# strong label-matched controls
slope=np.clip((d*(y-s)).mean(1)/(d*d).mean(1),0,1)
residuals=[slope,y.mean(1)]
threshold=np.array([0.,.5,1.,1.5,2.,2.5,3.,3.5,4.,5.,6.,np.inf])
lab=np.array([moment((np.where(abs(d)>t*D['se'],d,0)+s-y)**2) for t in threshold])
np.savez('matched.npz',slope=slope,mean=y.mean(1),threshold=threshold[lab.argmin(0)])
