from analyze import *
def report():
 A=moment(d*(y-s));Q=moment(d*d)
 print('predswitch',np.sum(L>.5),'actual raw preferred',np.sum(2*A>Q),'matches',np.sum((L>.5)==(2*A>Q)))
 print('cross signs positive, matches',(moment(d*(f-y))>0).sum(),((moment(d*(f-y))>0)==(C>0)).sum())
 print('dense slope winner matches',np.sum((T>.5)==(2*A>Q)))
 print('group margins observed x1e6',np.round((2*A-Q)*1e6,2))
 print('cross mean',moment(d*(f-y)).mean())
 print('actual direct-v-densefit historical forecast by model',1e6*((L**2-T**2)*Z-2*(L-T)*moment(d*(y-s))).mean(1))
 train=np.load('history.npz')
 pred_gain=(L**2-T**2)*Z-2*(L-T)*moment(train['d']*(train['y']-train['s']))
 print('train risk diff',pred_gain.mean(1)*1e6)
 print('raw or static',np.mean((s+d*ex(L>.5)-y)**2)*1e6)
 for k in ['densefit','adaptive','switch','raw']:
  b=((p['direct']-y)**2-(p[k]-y)**2).mean(2)*1e6
  print(k,'per-system',b.mean(1),'aggregate',b.mean(),CI(b)[0], 'w/o chain',b[1:].mean(),np.quantile(np.einsum('ijk,ik->ij',w[1:],b[1:]).mean(0),[.025,.975]))
  e=(abs(p['direct']-y)-abs(p[k]-y)).mean(2)
  print('mae',e.mean(),CI(e)[0])
if __name__=='__main__':report()
