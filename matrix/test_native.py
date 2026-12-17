"""Cross-check the reductions without reading local executable code from archives."""
import csv
import unittest
from statistics import mean
import numpy as np
from native_forecasts import ROOT, ARMS


def rows(name):
    with (ROOT/name).open() as stream:
        return list(csv.DictReader(stream))


class Native(unittest.TestCase):
    def test_freeze(self):
        for r in rows('forecast.csv'):
            record = rows(f"{r['device']}_16_41000_{r['arm']}.csv")
            self.assertEqual(len(record),16*64)
            # Nonoverlapping 64-step increments add in the rate estimator.
            prediction = mean(float(x['block']) for x in record)*100000/64
            self.assertAlmostEqual(prediction/float(r['g2_100000']),1,places=12)

    def test_ratios(self):
        summary = rows('summary.csv')
        keyed = {}
        for r in summary:
            k = r['device'],r['rank'],r['step'],r['arm'],r['field']
            self.assertNotIn(k,keyed)
            keyed[k] = float(r['ratio'])
        self.assertEqual(len(keyed), (3*5+4*2)*3*4)
        for device,ranks in [('cuda',[16,32,64,128]),('npu',[16,32]),('cpu',[16])]:
            for rank in ranks:
                def table(dev,arm):
                    data = rows(f'{dev}_{rank}_42000_{arm}.csv')
                    return {(r['step'],r['seed']):r for r in data}
                ref = table('cuda','ref')
                base = table(device,'equal')
                for arm in ARMS:
                    current = table(device,arm)
                    self.assertEqual(set(base),set(current))
                    for step in {k[0] for k in base}:
                        for field in ['g2','kinetic','kurt','m2']:
                            def total(tab):
                                return sum(abs(float(r[field])-(float(ref[k][field])
                                    if field!='g2' else 0.0)) for k,r in tab.items() if k[0]==step)
                            self.assertAlmostEqual(total(current)/total(base),
                                keyed[device,str(rank),step,arm,field],places=11)

