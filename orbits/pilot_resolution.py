"""Post-hoc sensitivity to pilot quadrature and the two phase terms."""

import csv
import numpy as np
from phase_forecast import initial, coarse, predict, STEPS, PAIRS
from orbit_stats import read, ROOT


def main():
    obs = read(ROOT / "out_kepler.csv").reshape(30, 60)
    fine = read(ROOT / "forecast.csv")
    fine = fine[fine["system"] == "kepler"].reshape(30, 60)
    with (ROOT / "resolution.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["nodes", "mae", "seed_mae", "signs", "primary", "same_primary"])
        for n in (32, 64, 128, 256):
            q, p = coarse("kepler", *initial(), interval=4.096 / n)
            est = np.array(
                [predict("kepler", q, p, h, a, b) for h in STEPS for a, b in PAIRS]
            )
            if n == 128:
                np.testing.assert_allclose(
                    est[:, :, 0], fine["pred"], atol=1e-11, rtol=0
                )
            error = est[:, :, 0] - obs["rho"]
            w.writerow(
                [
                    n,
                    abs(error.mean(1)).mean(),
                    abs(error).mean(),
                    sum(est[:, :, 0].mean(1) * obs["rho"].mean(1) > 0),
                    est[6, :, 0].mean(),
                    est[6, :, 2].mean(),
                ]
            )


if __name__ == "__main__":
    main()
