from analyze import *
import csv
with open('weights.csv','w') as f0:
 out=csv.writer(f0)
 out.writerow(['system','step','direct_weight','dense_fit_weight','historical_cross_moment','decision_raw_vs_static','held_out_raw_minus_static_MSE','held_out_direct_minus_dense_fit_MSE'])
 dif=moment((s+d-y)**2-(s-y)**2)
 gap=moment((p['direct']-y)**2-(p['densefit']-y)**2)
 for i,name in enumerate(['Chain','Rotors','Ring','Field','Kepler']):
  for j in range(6):out.writerow([name,.0005*2**j,L[i,j],T[i,j],C[i,j],'raw' if L[i,j]>.5 else 'static',dif[i,j],gap[i,j]])
