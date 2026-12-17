"""Compute paired rank-16 Gauss ratios directly from three CPU CSVs."""
import csv
from pathlib import Path
import sys
import numpy as np
from native_stats import SHORT, LONG, stat

def summarize(folder, end):
    steps = {16384:SHORT, 100000:LONG}[end]
    arms = {}
    for arm in ('equal','split','merged'):
        path = folder / f'cpu_16_42000_{arm}.csv'
        records = np.genfromtxt(path,delimiter=',',names=True)
        if not all(np.isfinite(records[key]).all() for key in records.dtype.names):
            raise ValueError('Nonfinite data in '+str(path))
        np.testing.assert_array_equal(records['seed'],np.tile(np.arange(42000,42032),len(steps)))
        np.testing.assert_array_equal(records['step'],np.repeat(steps,32))
        arms[arm] = records['g2'].reshape(len(steps),32)
    for i,t in enumerate(steps):
        for arm,values in arms.items():
            yield [t,arm,values[i].mean(),*stat(values[i],arms['equal'][i])]

if __name__=='__main__':
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['step','arm','mean','ratio','rlo','rhi'])
    w.writerows(summarize(Path(sys.argv[1]),int(sys.argv[2])))
