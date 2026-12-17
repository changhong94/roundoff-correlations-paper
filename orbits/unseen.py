"""External grid stress test. No model parameters are estimated from observations."""

import csv
import sys
import numpy as np
from phase_forecast import coarse, initial, predict
from validate_phase import evaluate

FIRST = 25000
COUNTS = (3200, 1600, 1280, 960, 800)
SPLITS = ((2, 5), (3, 4), (1, 7), (4, 7))


def run(mode):
    if mode == "forecast":
        q, p = coarse("kepler", *initial(FIRST))
    elif mode != "outcome":
        raise ValueError(mode)
    with open(f"unseen_{mode}.csv", "x") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(
            ["steps", "a", "b", "seed"]
            + (["phase", "static"] if mode == "forecast" else ["obs"])
        )
        for count in COUNTS:
            h = 4.096 / count
            for a, b in SPLITS:
                vals = (
                    predict("kepler", q, p, h, a, b)[:, :2]
                    if mode == "forecast"
                    else evaluate("kepler", h, a, b, FIRST)[:, :1]
                )
                if not np.isfinite(vals).all():
                    raise ArithmeticError("nonfinite")
                for i, row in enumerate(vals, FIRST):
                    w.writerow([count, a, b, i, *row])


if __name__ == "__main__":
    run(sys.argv[1])
