"""Paper figures from the final run (results/full_run.csv, written by run_full.py).

    python scripts/plot_paper_figs.py   -> ../figures/{pc,pq,f1star,msm_f1}.pdf and *_linear.pdf  (next to main.tex)

Log-x figures: smooth mean over bootstraps after interpolating each bootstrap on a common log grid.
Linear-x figures: piecewise linear through the per-threshold means (fraction and measure averaged over the
bootstraps for every threshold t), as in CAiSE 2018.

Following CAiSE 2018 (Figs. 2-5): PC, PQ and F1* of the LSH step against the fraction of comparisons, and the
F1-measure of MSM against the fraction of comparisons with plain MSM as a horizontal benchmark line.
x = comparisons as a fraction of MSM's comparable pairs (log scale); every curve ends at fraction 1, i.e. MSM on
all comparable pairs. Test sets, mean over bootstraps. MSMP is drawn if its rows exist (run_final.bat runs it).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # the code folder (duplicate-detection/)
OUT = ROOT.parent / "figures"                       # next to main.tex
OUT.mkdir(exist_ok=True)

INK, INK2, GRID = "#1a1a1a", "#555555", "#e3e3e3"
# name in legend, colour, line width, line style, z-order. Ours gets the strongest colour, the thickest line, on top.
STYLE = {"idf":   ("wMSMP+",    "#b2182b", 1.7, "-", 5),
         "msmp+": ("MSMP+",     "#2166ac", 1.1, "--", 4),
         "msmp":  ("MSMP",      "#2e8b3d", 1.2, ":", 3)}
MSM_STYLE = dict(color=INK, lw=0.9, ls="-.")
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "mathtext.fontset": "cm",
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.labelcolor": INK, "pdf.fonttype": 42})

df = pd.read_csv(ROOT / "results" / "full_run.csv")
# A threshold below 1/n cannot be reached (b = 1/t bands of one row do not fit in n minhashes); the band rule
# then falls back on a single band of one row, which is not the intended threshold. Such rows are dropped.
df = df[~((df.bands == 1) & (df.rows == 1) & (df.t > 0))]
msm = df[df.method == "msm"].set_index("bootstrap")
METHODS = [m for m in ("idf", "msmp+", "msmp") if (df.method == m).any()]


def per_boot(method):
    """Each bootstrap's points of a method, ending with MSM on all comparable pairs (fraction 1)."""
    for b, g in df[df.method == method].groupby("bootstrap"):
        if not (g.t == 0).any() and b in msm.index:          # MSMP+ and ours share the plain-MSM job
            g = pd.concat([g, msm.loc[[b]].reset_index()])
        g = g[g.fraction_msm > 0].sort_values("fraction_msm").drop_duplicates("fraction_msm")
        yield g


def curve(method, col, n=300):
    """Mean over bootstraps after interpolating each bootstrap on a common log-x grid."""
    gs = list(per_boot(method))
    grid = np.logspace(np.log10(max(g.fraction_msm.min() for g in gs)), 0, n)
    return grid, np.mean([np.interp(np.log10(grid), np.log10(g.fraction_msm), g[col]) for g in gs], 0)


def points(method, col):
    """Piecewise-linear curve: per threshold t the mean over bootstraps of the fraction and of the measure
    (thresholds present in every bootstrap), ending at fraction 1 (MSM on all comparable pairs)."""
    gs = list(per_boot(method))
    d = pd.concat(gs)
    lsh = d[d.fraction_msm < 1]
    per_t = lsh.groupby("t").agg(x=("fraction_msm", "mean"), y=(col, "mean"), k=("bootstrap", "nunique"))
    per_t = per_t[per_t.k == len(gs)].sort_values("x")
    end = d[d.fraction_msm == 1]
    x = np.append(per_t.x.to_numpy(), 1.0)
    y = np.append(per_t.y.to_numpy(), end[col].mean())
    return x, y


FIGS = [("PC", "pc", "Pair completeness", 1.0, "lower right"),
        ("PQ", "pq", "Pair quality", None, "upper right"),
        ("F1_star", "f1star", r"F$_1^*$-measure", None, "upper right"),
        ("msm_F1", "msm_f1", r"F$_1$-measure of MSM", None, "lower right")]
for scale in ("log", "linear"):
    for col, name, ylabel, ymax, loc in FIGS:
        fig, ax = plt.subplots(figsize=(2.75, 2.05))   # half the LNCS text width
        top = 0
        for m in METHODS:
            label, color, lw, ls, z = STYLE[m]
            x, y = curve(m, col) if scale == "log" else points(m, col)
            ax.plot(x, y, color=color, lw=lw, ls=ls, zorder=z, label=label)
            top = max(top, y.max())
        if col == "msm_F1":
            ax.axhline(msm.msm_F1.mean(), label="MSM", zorder=2, **MSM_STYLE)
        if scale == "log":
            ax.set_xscale("log")
            ax.set_xlim(1e-4, 1)
            ax.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1]))
            ax.xaxis.set_major_formatter(FixedFormatter([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"]))
            ax.xaxis.set_minor_locator(NullLocator())
        else:
            ax.set_xlim(0, 1)
        ax.set_ylim(0, ymax or min(1.0, np.ceil(top * 1.15 * 10) / 10))
        ax.set_xlabel("Fraction of comparisons")
        ax.set_ylabel(ylabel)
        ax.grid(True, color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        leg = ax.legend(loc=loc, frameon=True, framealpha=0.95, edgecolor="none", fontsize=6.5, handlelength=2.4, borderpad=0.3, labelspacing=0.25)
        for t in leg.get_texts():
            t.set_color(INK)
        fig.tight_layout(pad=0.3)
        fname = OUT / (f"{name}.pdf" if scale == "log" else f"{name}_linear.pdf")
        fig.savefig(fname)
        plt.close(fig)
        print("wrote", fname)
print(f"methods: {METHODS}; bootstraps: {df.bootstrap.nunique()}; MSM on all pairs F1 {msm.msm_F1.mean():.3f}")
