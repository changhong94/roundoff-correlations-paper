"""S18 accounting from S12 and S15, milliseconds per grid."""
target=sum([9.48,238.35,17.64,26.82,8.41])/5
raw,dense,online=7.89,15.15,7.91
grids=5*160
print('target ms',target,'input seconds',grids*(raw+target)/1000,grids*(raw+dense)/1000)
print('break-even grids',grids*(raw+target)/(target-online))
