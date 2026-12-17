from score import *
for m in range(5):
 f=p['joint'][m];s=p['static'][m];v=y[m]
 r=np.sort(abs(f[:64]-v[:64]).max(1))[61]
 call=abs(f[64:]-s[64:])>2*r
 better=abs(f[64:]-v[64:])<abs(s[64:]-v[64:])
 l=abs(f-v).mean(1)-abs(s-v).mean(1)
 print(names[m],call.sum(),(call&~better).sum(),'paired q',np.sort(l[:64])[61],np.sum(l[64:]<0),'stopped',np.sum(a[m,:,:,3]==0))
