"""Aggregate independent seeds, never treating components as replicates."""

from pathlib import Path
import csv
import math
import numpy as np
from study_stats import ci, read
from scale_split import PAIRS

ROOT = Path(__file__).parent / "results/universal"
SIZES = [
    ("fp32", 32, 30, 1024),
    ("cuda32", 64, 30, 1024),
    ("cuda32", 128, 12, 512),
    ("cuda32", 256, 12, 512),
    ("cuda32", 512, 4, 256),
]


def theory(a, b):
    if b == 0:
        return 0.0
    assert math.gcd(a, b) == 1
    return (1.0 if (a * b) % 2 else -0.5) / (a * b)


def main():
    with (ROOT / "summary.csv").open("w") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(
            "case,h,steps,seeds,a,b,R,rho,lo,hi,predicted,ratio,ratio_lo,ratio_hi,cosine,cos_lo,cos_hi,shared,remainder".split(
                ","
            )
        )

        def group(name, h, steps, arms, first, count):
            for (a, b), z in zip(PAIRS, arms, strict=True):
                assert len(z) == count and np.all(z["a"] == a) and np.all(z["b"] == b)
                np.testing.assert_array_equal(
                    z["seed"], np.arange(first, first + count)
                )
                rho = z["rho"]
                ratio = z["block"] / arms[0]["block"]
                assert np.isfinite(rho + ratio).all()
                extra = [""] * 5
                weight = 1 / 3
                if "xy" in z.dtype.names:
                    weight = z["weight"].mean()
                    if b:
                        cosine = ci(z["xy"] / np.sqrt(z["xx"] * z["yy"]))
                        shared = z["co"].mean()
                        extra = [*cosine, shared, rho.mean() - shared]
                w.writerow(
                    [
                        name,
                        h,
                        steps,
                        count,
                        a,
                        b,
                        theory(a, b),
                        *ci(rho),
                        weight * theory(a, b),
                        *ci(ratio),
                        *extra,
                    ]
                )

        for mode, n, count, steps in SIZES:
            arms = [
                read(ROOT / f"largekick_{mode}_{n}_{i}.csv") for i in range(len(PAIRS))
            ]
            assert all(np.all((z["n"] == n) & (z["steps"] == steps)) for z in arms)
            group(f"bfss{n}", 0.001, steps, arms, 11000, count)
        for filename, first in [("symmetry", 12000), ("sensitivity", 13000)]:
            data = read(ROOT / (filename + ".csv"))
            assert len(data) == (840 if first == 12000 else 2520)
            for arms in data.reshape(-1, 7, 30):
                h = arms["h"][0, 0]
                name = arms["system"][0, 0]
                assert np.all(arms["system"] == name) and np.all(arms["h"] == h)
                group(
                    name if first == 12000 else name + "_scan",
                    h,
                    round(4.096 / h),
                    arms,
                    first,
                    30,
                )

    summary = read(ROOT / "summary.csv")
    with (ROOT.parent.parent / "paper/matrix.csv").open("w") as file:
        writer = csv.writer(file, lineterminator="\n")
        for _, n, count, steps in SIZES:
            rows = summary[summary["case"] == f"bfss{n}"]
            writer.writerow([n, count, steps, *[f"{v:.4f}" for v in rows["rho"][:5]]])


if __name__ == "__main__":
    main()
