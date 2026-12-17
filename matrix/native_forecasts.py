from pathlib import Path
import numpy as np
import csv

ROOT = Path(__file__).resolve().parent/'results/native'
ARMS = ('equal','split','merged')


def read(device,n,first,arm,steps,count):
    records = np.genfromtxt(ROOT/f'{device}_{n}_{first}_{arm}.csv',names=True,delimiter=',')
    np.testing.assert_array_equal(records['seed'],np.tile(np.arange(first,first+count),len(steps)))
    np.testing.assert_array_equal(records['step'],np.repeat(steps,count))
    return records.reshape(-1,count)


def rates(device,arm):
    return read(device,16,41000,arm,range(64,4097,64),16)['block'].mean(0)/64


if __name__ == '__main__':
    with (ROOT/'forecast.csv').open('x') as stream:
        w = csv.writer(stream,lineterminator='\n')
        w.writerow(['device','arm','g2_100000','vs_equal'])
        for dev in ('cuda','npu'):
            for arm in ARMS:
                x = rates(dev,arm).mean()
                w.writerow([dev,arm,x*100000,x/rates(dev,'equal').mean()])
