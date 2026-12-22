"""Redraw the quantitative panels from the four small CSV files."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, INK = "#245B96", "#D65713", "#142035"
COLORS = ["#465771", "#08777D", "#BA392A"]


def read(name):
    return np.genfromtxt(ROOT / "data" / f"{name}.csv", delimiter=",",
                         names=True, dtype=None, encoding="utf-8")


def panels(titles):
    fig, axes = plt.subplots(1, len(titles), figsize=(4.2 * len(titles), 3.85),
                             layout="constrained")
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=9)
    return fig, axes


def runs(ax, i, y, color):
    # Each point is a training seed. The black bar shows the mean and sample SD.
    for j, (offset, value) in enumerate(zip(np.linspace(-.22, -.02, len(y)), y)):
        marker = "D" if len(y) == 5 and j >= 3 else "o"
        ax.scatter(i + offset, value, c=color, marker=marker, s=47,
                   edgecolors="white", linewidths=.8, zorder=3)
    ax.errorbar(i + .17, y.mean(), y.std(ddof=1), fmt="_", color=INK,
                ms=10, lw=1.3, capsize=4)


def recognition():
    d = np.sort(read("Fig2"), order="seed")
    fig, (a, b) = panels(["b   Reference classifiers", "c   Coupling constraints"])
    acc = 100 * d["correct"] / d["total"]
    ref = acc[d["model"] == "reference"]
    a.scatter(range(4), ref, color=BLUE, s=38)
    a.axhline(ref.mean(), color=BLUE, lw=1, ls="--", alpha=.6)
    a.errorbar(4.25, ref.mean(), ref.std(ddof=1), fmt="D", color=INK, capsize=4)
    a.set(xticks=[0, 1, 2, 3, 4.25], xticklabels=["123", "124", "125", "126", "Mean"],
          ylabel="Full-test accuracy (%)", ylim=(96.2, 97), yticks=[96.2, 96.6, 97])
    models = ["staged_full", "reciprocal_full", "reciprocal_hidden_only", "direct_only"]
    for i, (key, col) in enumerate(zip(models, COLORS[:2] + ["#6A45AA", "#BA680C"])):
        runs(b, i, acc[d["model"] == key], col)
    b.set(xticks=range(4), xticklabels=["Staged\nfull", "Reciprocal\nfrom start",
          "Hidden\nroute only", "Direct\nroute only"], ylabel="Official-test accuracy (%)",
          ylim=(91.8, 98), yticks=[92, 94, 96, 98], xlim=(-.5, 3.5))
    return fig


def pulse():
    d, p = read("Fig3a"), read("Fig3b")
    fig, (a, b) = panels(["a   Backward task sensitivity", "b   Predicted vs. measured response"])
    for key, col, ls, marker in [("hidden", ORANGE, "--", "o"), ("output", BLUE, "-", "x")]:
        y, sd = d[key + "_mean"], d[key + "_sd"]
        a.plot(d["time"], y, ls, color=col, label=key.title())
        a.fill_between(d["time"], np.maximum(0, y - sd), y + sd, color=col, alpha=.17, lw=0)
        q = p[p["block"] == key]
        style = dict(facecolors="none", edgecolors=col) if key == "hidden" else dict(color=col)
        b.scatter(q["predicted"] * 1000, q["measured"] * 1000, marker=marker,
                  s=20, lw=.8, label=key.title() + " pulse", **style)
    a.set(xlabel="State time (model units)", ylabel="State sensitivity (RMS / coord.)",
          xlim=(0, 1.52), ylim=(0, .6), xticks=[0, .5, 1, 1.5], yticks=[0, .3, .6])
    b.plot([-85, 85], [-85, 85], ":", color=INK, lw=1, label="Equality (1:1)")
    b.set(xlabel=r"Backpropagation prediction ($10^{-3}$)",
          ylabel=r"Force pulse response ($10^{-3}$)", xlim=(-85, 85), ylim=(-85, 85),
          xticks=[-60, 0, 60], yticks=[-60, 0, 60], aspect="equal")
    for ax in (a, b):
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    return fig


def noise():
    d = np.sort(read("Fig4"), order="seed")
    fig, (a, b, c) = panels(["a   Recognition at matched heat", "b   Decision fluctuations",
                             "c   Sampled-path response"])
    labels = ["Deterministic", "Noisy training", "Noise fine-tuning"]
    for i, key in enumerate(["deterministic", "noisy", "finetune"]):
        v = d[d["model"] == key]
        if i:
            runs(a, i - 1, v["gain_pp"], COLORS[i])
            runs(b, i - 1, v["variance_change_pct"], COLORS[i])
        c.errorbar(v["response"], v["variance"], xerr=v["response_se"], yerr=v["variance_se"],
                   fmt=["s", "o", "D"][i], color=COLORS[i], mec="white", mew=.6,
                   label=labels[i], ms=6, lw=1, capsize=2)
    for ax in (a, b):
        ax.axhline(0, color="#91A2BB", lw=1, ls="--", zorder=0)
        ax.set(xticks=[0, 1], xticklabels=["Noisy\ntraining", "Noise\nfine-tuning"], xlim=(-.5, 1.5))
    a.set(ylabel="Accuracy gain (percentage points)", ylim=(-.08, 1.5), yticks=[0, .5, 1, 1.5])
    b.set(ylabel="Margin variance change (%)", ylim=(-68, 6), yticks=[-60, -30, 0])
    c.plot([0, 12], [0, 12], "--", lw=1, color="#64748B", zorder=0)
    c.axhline(2 * .5 * .0125 * 2 * 7**2, ls=":", color="#64748B")
    c.set(xlabel="Sample mean squared response", ylabel="Observed margin variance",
          xlim=(0, 12), ylim=(0, 12), xticks=[0, 6, 12], yticks=[0, 6, 12], aspect="equal")
    c.legend(loc="upper left", frameon=False, fontsize=8)
    return fig


if __name__ == "__main__":
    output = ROOT / "redrawn"
    output.mkdir(exist_ok=True)
    for name, draw in [("Fig2bc", recognition), ("Fig3", pulse), ("Fig4", noise)]:
        figure = draw()
        figure.savefig(output / f"{name}.png", dpi=220, facecolor="white")
        plt.close(figure)
    print(f"Saved three plots in {output}")
