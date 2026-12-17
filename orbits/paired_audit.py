"""Second reduction: match by full keys, independently of the archived row order."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results/orbits"


def keyed(file, name=None):
    rows = {}
    with (ROOT / file).open() as stream:
        for r in csv.DictReader(stream):
            if name and r["system"] != name:
                continue
            k = (
                int(r.get("steps") or round(4.096 / float(r["h"]))),
                int(r["a"]),
                int(r["b"]),
                int(r["seed"]),
            )
            if k in rows:
                raise ValueError(f"Duplicate key {k}")
            rows[k] = r
    return rows


def compare(name):
    if name == "unseen":
        pred = keyed("unseen_forecast.csv")
        obs = keyed("unseen_outcome.csv")
        first = 25000
        steps = (3200, 1600, 1280, 960, 800)
        splits = ((2, 5), (3, 4), (1, 7), (4, 7))
        key, y = "phase", "obs"
    else:
        second = name == "kepler_second"
        pred = keyed("probe.csv") if second else keyed("forecast.csv", name)
        obs = keyed("out_" + name + ".csv")
        first = 17000 if second else 19000
        steps = (8192, 4096, 2048, 1024, 512, 256)
        splits = ((1, 1), (1, 2), (1, 3), (2, 3), (3, 5))
        key, y = "pred", "rho"
    cells = [(n, a, b) for n in steps for a, b in splits]
    ids = [c + (s,) for c in cells for s in range(first, first + 60)]
    if set(pred) != set(ids) or set(obs) != set(ids):
        raise ValueError(f"Incomplete grid {name}")

    def get(d, col):
        return np.array([float(d[i][col]) for i in ids]).reshape(len(cells), 60)

    p, s, z = get(pred, key), get(pred, "static"), get(obs, y)
    if not np.all(np.isfinite([p, s, z])):
        raise ValueError("Nonfinite data")
    delta = (abs(p - z) - abs(s - z)).mean(axis=0)
    # Resample whole clusters with all step/split conditions intact.
    rng = np.random.default_rng(817)
    means = delta[rng.integers(0, 60, (20000, 60))].mean(1)
    avg = lambda x: x.mean(1)
    signs = avg(p) * avg(z) > 0
    low, high = np.quantile(
        z[:, rng.integers(0, 60, (10000, 60))].mean(2), [0.025, 0.975], axis=1
    )
    rows = [
        [name, *c, avg(s)[j], avg(p)[j], avg(z)[j], int(signs[j]), low[j], high[j]]
        for j, c in enumerate(cells)
    ]
    return [
        name,
        len(cells),
        signs.sum(),
        abs(avg(s - z)).mean(),
        abs(avg(p - z)).mean(),
        abs(s - z).mean(),
        abs(p - z).mean(),
        delta.mean(),
        *np.quantile(means, [0.025, 0.975]),
        (delta < 0).sum(),
    ], rows


if __name__ == "__main__":
    with (ROOT / "paired.csv").open("w") as out, (ROOT / "paired_cells.csv").open(
        "w"
    ) as detail:
        w, c = (csv.writer(f, lineterminator="\n") for f in [out, detail])
        w.writerow(
            "cohort,cells,signs,static_cell_mae,phase_cell_mae,static_seed_mae,phase_seed_mae,delta,lo,hi,seeds_improved".split(
                ","
            )
        )
        c.writerow(
            "cohort,steps,a,b,static,predicted,observed,correct_sign,lo,hi".split(",")
        )
        for name in ("kepler", "kepler_second", "harmonic", "quartic", "unseen"):
            row, rows = compare(name)
            w.writerow(row)
            c.writerows(rows)
