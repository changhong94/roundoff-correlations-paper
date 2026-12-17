from analyze import *
np.set_printoptions(precision=7,suppress=True)
for k,x in p.items():
 print(k,((x-y)**2).mean()*1e6,abs(x-y).mean())
for k in ['densefit','adaptive','switch','raw']:
 a=p['direct'];b=p[k]
 for v in [(a-f)**2-(b-f)**2,2*(a-b)*(f-y),(a-y)**2-(b-y)**2]:
  z=v.mean(2)*1e6
  print(k,z.mean(),CI(z)[0], 'by group',z.mean(1),'w/o chain',z[1:].mean(),np.quantile(np.einsum('ijk,ik->ij',w[1:],z[1:]).mean(0),[.025,.975]))
a=moment(d*(y-s));q=moment(d*d)
print('correct winner',(2*a>q).sum(),np.sum((L>.5)==(2*a>q)),np.sum((T>.5)==(2*a>q)))
print('sign cross', (moment(d*(f-y))>0).sum(),((moment(d*(f-y))>0)==(C>0)).sum())
