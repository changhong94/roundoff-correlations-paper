"""Paired resampling. The same seed is never counted twice within a device."""
import csv
import numpy as np
from native_forecasts import ROOT, ARMS, read, rates

FIELDS = ('m2','kurt','kinetic')
SHORT = [4096,16384]
LONG = SHORT+[32768,65536,100000]


def draw(n):
    return np.random.default_rng(12900+n).integers(n,size=(20000,n))


def ci(x,family=1):
    return np.quantile(x,[.025/family,1-.025/family])


def stat(x,y=None,family=1):
    idx = draw(len(x))
    obs,sample = x.mean(),x[idx].mean(1)
    if y is not None:
        obs /= y.mean()
        sample /= y[idx].mean(1)
    return [obs,*ci(sample,family)]


def compare(dev,n):
    count = 32 if n==16 else 16
    times = LONG if n==16 and dev!='cpu' else SHORT
    ref = read('cuda',n,42000,'ref',LONG if n==16 else SHORT,count)
    base = read(dev,n,42000,'equal',times,count)
    for arm in ARMS:
        data = read(dev,n,42000,arm,times,count)
        for j,t in enumerate(times):
            row = [dev,n,arm,t]
            x = data[j]['g2']
            err = ['']*3
            if t==100000:
                a = rates(dev,arm)*t
                err = [a.mean()/x.mean()-1,*ci(a[draw(16)].mean(1)/x[draw(32)].mean(1)-1)]
            yield row+['g2',*stat(x),*stat(x,base[j]['g2']),*err]
            for name in FIELDS:
                y = data[j][name]-ref[j][name]
                b = base[j][name]-ref[j][name]
                yield row+[name,*stat(abs(y)),*stat(abs(y),abs(b),3),*stat(y)]


if __name__=='__main__':
    with (ROOT/'summary.csv').open('w') as stream:
        w = csv.writer(stream,lineterminator='\n')
        w.writerow(['device','rank','arm','step','field','mean','lo','hi','ratio','rlo','rhi',
                    'signed_or_forecast','slo','shi'])
        for dev,ranks in [('cuda',[16,32,64,128]),('npu',[16,32]),('cpu',[16])]:
            for n in ranks:
                w.writerows(compare(dev,n))

