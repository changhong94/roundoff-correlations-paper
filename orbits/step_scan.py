"""Independent fixed-duration sensitivity check after observing serial correlation."""

import csv
from symmetry import simulate, PAIRS

if __name__ == "__main__":
    with open("sensitivity.csv", "x") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            "system,seed,a,b,rho,sq,block,weight,h,xx,yy,xy,oo,od,oc,do,dd,dc,co,cd,cc".split(
                ","
            )
        )
        for name in ("chain", "harmonic", "quartic", "kepler"):
            for h in (0.001, 0.004, 0.016):
                for a, b in PAIRS:
                    w.writerows(simulate(name, a, b, round(4.096 / h), h, 13000))
