import sys
import csv
from composition_forecast import FIRST, ARMS, GRID
from orbit_tests import run

if __name__ == "__main__":
    method = ARMS[int(sys.argv[1])]
    with open("validate_" + method + ".csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "method,h,a,b,seed,orbit,energy,outward,sq,lag,shared,xx,yy".split(",")
        )
        for h in GRID:
            for b in (1, 2, 3):
                run(method, h, 1, b, w, FIRST)
