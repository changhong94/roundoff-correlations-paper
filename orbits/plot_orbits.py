"""Figures for the orbital experiments in the manuscript."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from orbit_stats import ROOT, read, np

PAPER = ROOT.parent.parent / "paper"
BLUE = "#135980"
GREEN = "#008474"
RED = "#bc501e"


def base():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.85), layout="constrained")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.axhline(0, color="#777777", lw=0.8)
    return fig, *axes


def forecasts():
    fig, a, b = base()
    d = read(ROOT / "curves.csv")
    z = d[(d["system"] == "kepler") & (d["a"] == 1) & (d["b"] == 2)]
    x = np.arange(len(z))
    a.plot(x, z["static"], ls="--", color=RED, label="Static model")
    a.plot(x, z["pred"], color=BLUE, lw=2, label="Phase model")
    a.errorbar(
        x,
        z["rho"],
        yerr=[z["rho"] - z["lo"], z["hi"] - z["rho"]],
        fmt="o",
        capsize=4,
        color="black",
        ms=4,
        label="Observed",
    )
    a.set(
        xticks=x,
        xticklabels=["0.5", "1", "2", "4", "8", "16"],
        xlabel="Step size × 1000",
        ylabel="Mean lag-one statistic",
        title="A   Kepler, 1:2 split",
    )
    a.legend(frameon=False, fontsize=9)
    z = read(ROOT / "speed.csv")
    for h, color in zip([0.001, 0.002, 0.004], [BLUE, GREEN, RED]):
        r = z[z["h"] == h]
        b.plot(r["speed"], r["pred"], color=color, label=f"h = {h:g}")
        b.errorbar(
            r["speed"],
            r["mean"],
            yerr=[r["mean"] - r["lo"], r["hi"] - r["mean"]],
            fmt="o",
            capsize=3,
            color=color,
            ms=3,
        )
    b.axvline(1, color="grey", lw=0.8, ls=":")
    b.legend(frameon=False, fontsize=9)
    b.set(
        title="B   Changing the initial speed",
        xlabel="Speed / escape speed",
        xticks=[0.6, 1, 1.5, 2],
    )
    fig.savefig(PAPER / "phase.png", dpi=210)
    plt.close(fig)


def stages():
    fig, a, b = base()
    z = read(ROOT / "stages.csv")
    for arm, marker, color, label in [
        ("verlet", "o", BLUE, "KDK"),
        ("dkd", "s", GREEN, "DKD"),
        ("minimum_norm", "^", RED, "Minimum norm"),
        ("yoshida", "D", "#7b5198", "Yoshida"),
    ]:
        d = z[z["method"] == arm]
        a.scatter(
            d["pred"],
            d["rho"],
            s=24,
            marker=marker,
            facecolors="none",
            edgecolors=color,
            label=label,
        )
    a.plot([-0.12, 0.92], [-0.12, 0.92], color="#555555", lw=0.8, ls="--")
    a.set(
        xlabel="Predicted mean",
        ylabel="Observed mean",
        title="A   Four compositions, 48 cells",
    )
    a.legend(frameon=False, fontsize=8)
    z = read(ROOT / "windows.csv")
    for h, color in zip([0.001, 0.002, 0.004], [BLUE, GREEN, RED]):
        d = z[(z["h"] == h) & (z["metric"] != "vr64")]
        x = [int(k[3:]) for k in d["metric"]]
        b.plot(x, d["pred"], color=color, label=f"h = {h:g}")
        b.errorbar(
            x,
            d["mean"],
            yerr=[d["mean"] - d["lo"], d["hi"] - d["mean"]],
            color=color,
            fmt="o",
            ms=3,
            capsize=3,
        )
    b.set_xscale("log", base=2)
    b.set(
        xticks=x,
        xticklabels=x,
        xlabel="Lag in steps",
        title="B   Kepler, 1:2 split",
        ylabel="Lag statistic",
    )
    b.legend(frameon=False, fontsize=9)
    fig.savefig(PAPER / "extrapolation.png", dpi=210)


if __name__ == "__main__":
    forecasts()
    stages()
