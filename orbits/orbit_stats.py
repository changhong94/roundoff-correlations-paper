"""All inference uses the seed, not the individual orbit or time point."""

import csv
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from study_stats import read, ci
from orbit_tests import METHODS
from scale_split import PAIRS as MATRIX_PAIRS
from phase_forecast import SYSTEMS

ROOT = Path(__file__).parent / "results/orbits"


@contextmanager
def table(name, header):
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split(","))
        yield w


def predictions():
    forecasts = read(ROOT / "forecast.csv")
    with table(
        "scores", "system,rule,signs,cells,mae,lo,hi,seed_mae,seed_lo,seed_hi"
    ) as scores, table(
        "curves", "system,h,a,b,rho,lo,hi,static,pred,probe,same"
    ) as curves:
        for name in (*SYSTEMS, "kepler_second"):
            second = name.endswith("second")
            actual = read(ROOT / f"out_{name}.csv")
            predicted = (
                read(ROOT / "probe.csv")
                if second
                else forecasts[forecasts["system"] == name]
            )
            for key in ("h", "a", "b", "seed"):
                np.testing.assert_array_equal(actual[key], predicted[key])
            y = actual["rho"].reshape(-1, 60)
            assert y.shape == (30, 60) and np.isfinite(y).all()
            seeds = 17000 if second else 19000
            assert np.all(
                actual["seed"].reshape(-1, 60) == np.arange(seeds, seeds + 60)
            )
            for i, z in enumerate(actual.reshape(-1, 60)):
                p = predicted.reshape(-1, 60)[i]
                curves.writerow(
                    [
                        name,
                        z["h"][0],
                        z["a"][0],
                        z["b"][0],
                        *ci(z["rho"]),
                        p["static"].mean(),
                        p["pred"].mean(),
                        p["probe"].mean() if second else "",
                        z["same"].mean(),
                    ]
                )
            idx = np.random.default_rng(612).integers(0, 60, (10000, 60))
            for model in (
                ["static", "pred", "probe"] if second else ["static", "pred"]
            ):
                x = predicted[model].reshape(-1, 60)
                err = x - y
                mae = abs(err.mean(1)).mean()
                boot = abs(err[:, idx].mean(2)).mean(0)
                scores.writerow(
                    [
                        name,
                        model,
                        np.sum(x.mean(1) * y.mean(1) > 0),
                        len(y),
                        mae,
                        *np.percentile(boot, [2.5, 97.5]),
                        *ci(abs(err).mean(0)),
                    ]
                )

        actual = read(ROOT / "native_actual.csv")
        pred = read(ROOT / "native_forecast.csv")
        for key in ("h", "a", "b", "seed"):
            np.testing.assert_array_equal(actual[key], pred[key])
        x, y = pred["forecast"].reshape(30, 60), actual["actual"].reshape(30, 60)
        err = x - y
        boot = abs(err[:, idx].mean(2)).mean(0)
        scores.writerow(
            [
                "native",
                "pred",
                np.sum(x.mean(1) * y.mean(1) > 0),
                len(y),
                abs(err.mean(1)).mean(),
                *np.percentile(boot, [2.5, 97.5]),
                *ci(abs(err).mean(0)),
            ]
        )
        for z, r in zip(pred.reshape(30, 60), y):
            curves.writerow(
                [
                    "native",
                    z["h"][0],
                    z["a"][0],
                    z["b"][0],
                    *ci(r),
                    "",
                    z["forecast"].mean(),
                    "",
                    "",
                ]
            )


def mechanism():
    with table(
        "strata", "method,h,a,b,stratum,n,share,rho_contribution,lo,hi,shared,cosine"
    ) as w, table("differences", "method,h,a,b,delta,lo,hi") as diffs:
        baseline = {}
        for method in METHODS:
            d = read(ROOT / f"mechanism_{method}.csv").reshape(6, 60, 16)
            assert np.all(d["seed"] == np.arange(16000, 16060)[None, :, None])
            for z in d:
                first = z[0, 0]
                key = tuple(first[k] for k in ["h", "a", "b"])
                q = z["sq"].sum(1)
                positive = z["energy"] >= 0
                outward = z["outward"] == 1
                for label, mask in [
                    ("all", np.ones_like(positive)),
                    ("bound", ~positive),
                    ("in", positive & ~outward),
                    ("out", positive & outward),
                ]:
                    contribution = lambda k: (mask * z[k]).sum(1) / q
                    cosine = (z["shared"] * mask).sum() / np.sqrt(
                        (z["xx"] * mask).sum() * (z["yy"] * mask).sum()
                    )
                    w.writerow(
                        [
                            method,
                            *key,
                            label,
                            mask.sum(),
                            contribution("sq").mean(),
                            *ci(contribution("lag")),
                            contribution("shared").mean(),
                            cosine,
                        ]
                    )
                    if label == "all":
                        if method == "verlet":
                            baseline[key] = contribution("lag")
                        diffs.writerow(
                            [method, *key, *ci(contribution("lag") - baseline[key])]
                        )


def accelerator():
    with table("methods", "method,b,rho,lo,hi") as w:
        for method in METHODS:
            if method == "jitter":
                continue
            for b in (1, 2, 3):
                z = read(ROOT / f"composition_{method}_1_{b}.csv")
                np.testing.assert_array_equal(z["seed"], np.arange(18000, 18030))
                w.writerow([method, b, *ci(z["rho"])])
    with table("replication", "n,a,b,rho,lo,hi,ratio,ratio_lo,ratio_hi") as w:
        for n in (128, 256, 512):
            for i in range(7):
                paths = sorted(ROOT.glob(f"largekick_cuda32_{n}_{i}_*.csv"))
                z = np.concatenate([read(p) for p in paths])
                np.testing.assert_array_equal(z["seed"], np.arange(14000, 14030))
                assert np.all(z["steps"] == (256 if n == 512 else 512))
                a, b = MATRIX_PAIRS[i]
                assert np.all((z["a"] == a) & (z["b"] == b) & (z["n"] == n))
                assert np.isfinite(z["rho"]).all() and np.all(z["block"] > 0)
                if not i:
                    base = z["block"]
                w.writerow(
                    [n, z["a"][0], z["b"][0], *ci(z["rho"]), *ci(z["block"] / base)]
                )

    rows = read(ROOT / "replication.csv").reshape(3, 7)
    with (ROOT.parent.parent / "paper/repeat.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        for z in rows:
            writer.writerow(
                [
                    z["n"][0],
                    *[f"{v:.5f}" for v in z["rho"][:5]],
                    *[f"{v:.4f}" for v in z["ratio"][5:]],
                ]
            )


def transfer():
    from composition_forecast import ARMS

    forecasts = read(ROOT / "stage_predictions.csv")
    with table("stages", "method,h,b,pred,rho,lo,hi,seed_mae") as w:
        for arm in ARMS:
            z = read(ROOT / f"validate_{arm}.csv").reshape(12, 60, 16)
            p = forecasts[forecasts["method"] == arm].reshape(12, 60)
            for key in ("a", "b", "seed", "h", "method"):
                assert np.all(z[key] == p[key][:, :, None])
            y = z["lag"].sum(-1) / z["sq"].sum(-1)
            for j, case in enumerate(p):
                x = case["pred"]
                w.writerow(
                    [
                        arm,
                        case["h"][0],
                        case["b"][0],
                        x.mean(),
                        *ci(y[j]),
                        abs(x - y[j]).mean(),
                    ]
                )
    with table("windows", "h,metric,pred,mean,lo,hi,delta,delta_lo,delta_hi") as w:
        a, b = [
            read(ROOT / ("lags_" + m + ".csv")).reshape(3, 60) for m in ("pred", "true")
        ]
        assert np.array_equal(a["seed"], b["seed"]) and np.array_equal(a["h"], b["h"])
        for x, y in zip(a, b):
            for key in x.dtype.names[2:]:
                w.writerow(
                    [x["h"][0], key, x[key].mean(), *ci(y[key]), *ci(y[key] - x[key])]
                )
    with table("speed", "speed,h,pred,mean,lo,hi") as w:
        a, b = [
            read(ROOT / ("speed_" + m + ".csv")).reshape(15, 60)
            for m in ("forecast", "actual")
        ]
        for k in ("speed", "h", "seed"):
            np.testing.assert_array_equal(a[k], b[k])
        for x, y in zip(a, b):
            w.writerow(
                [x["speed"][0], x["h"][0], x["forecast"].mean(), *ci(y["actual"])]
            )


if __name__ == "__main__":
    transfer()
    predictions()
    mechanism()
    accelerator()
