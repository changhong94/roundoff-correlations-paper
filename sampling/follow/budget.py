from score import *
x=np.loadtxt('timed')
schedule=[]
for i in range(5):
 tab={}
 for m in [0,103,128,105,106,2,3,129]:
  t=x[(x[:,0]==i)&(x[:,3]==m)]
  tt=np.array([np.median(t[t[:,2]==j,4]) for j in range(16)])
  tab[m]=tt.reshape(2,8).mean(1)
  if m in [1,2,3,128]:
   for j in t[t[:,2]>=8]:
    assert abs(p[{1:'gateHT',2:'joint',3:'gateU',128:'uniform'}[m]][i,int(j[2])-8].sum()-j[5])<1e-10
 print(names[i],{m:np.round(t,4).tolist() for m,t in tab.items()})
 ordered=sorted([103,128,105,106],key=lambda m:tab[m][0])
 target=tab[2][0]
 target=np.clip(target,tab[ordered[0]][0],tab[ordered[-1]][0])
 for m,n in zip(ordered,ordered[1:]):
  if tab[m][0]<=target<=tab[n][0]:break
 w=(target-tab[m][0])/(tab[n][0]-tab[m][0])
 def err(k):return abs(forecasts(k)[i,:,:,0]-y[i]).mean(1)
 cmp=err(m)*(1-w)+err(n)*w
 schedule.append([tab[2][1],(1-w)*tab[m][1]+w*tab[n][1],cmp.mean(),loss['joint'][i].mean()])
 print('matched',m,n,w,schedule[-1])
print('matched aggregate',np.mean(schedule,0))
