"""Local cosine, step statistic, and the substep decomposition."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from universal_stats import ROOT, read, PAIRS, theory


def draw():
    data = read(ROOT / "summary.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    colors = ["#306da3", "#bb5518", "#227965", "#844f88"]
    labels = ["Chain", "Harmonic", "Quartic", "Soft Kepler"]
    x = np.arange(5)
    for i, name in enumerate(["chain", "harmonic", "quartic", "kepler"]):
        z = data[data["case"] == name][:5]
        for ax, val, lo, hi in [
            (a, "cosine", "cos_lo", "cos_hi"),
            (b, "rho", "lo", "hi"),
        ]:
            ax.errorbar(
                x + (i - 1.5) * 0.14,
                z[val],
                yerr=[z[val] - z[lo], z[hi] - z[val]],
                fmt="o",
                ms=4,
                label=labels[i],
                color=colors[i],
                capsize=2,
            )
    for ax in (a, b):
        ax.set_xticks(x, [f"{m}:{n}" for m, n in PAIRS[:5]])
        ax.spines[["right", "top"]].set_visible(False)
        ax.axhline(0, color="gray", lw=0.8)
        ax.grid(axis="y", alpha=0.15)
    a.scatter(
        x,
        [theory(*p) for p in PAIRS[:5]],
        color="black",
        marker="_",
        s=640,
        zorder=1,
        label="Model",
    )
    a.set_title("A   Shared kick cosine")
    b.set_title("B   Full-step lag-one statistic")
    a.legend(ncol=2, frameon=False, fontsize=8, loc="upper right")
    fig.savefig(ROOT.parent.parent / "paper" / "transfer.png", dpi=200)


if __name__ == "__main__":
    draw()
