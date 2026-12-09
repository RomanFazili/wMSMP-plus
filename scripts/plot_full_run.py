"""Figures and table of the final run (results/full_run.csv, written by run_full.py).

    python scripts/plot_full_run.py      -> results/full_run_figs.png, results/full_run_table.csv

Five panels, log x, as CAiSE 2018: PC (Fig. 2), PQ (Fig. 3), their "F1-measure" = 2PC/(1+PC) (Fig. 4),
the assignment's F1* (harmonic mean of PQ and PC), and the F1 of MSM (Fig. 5). x = comparisons as a fraction
of MSM's comparable pairs; fraction 1 = MSM on all comparable pairs (job "msm"; MSMP uses its own MSM without
cleaning). Methods are drawn if present: MSMP, MSMP+, IDF-weighted (wMSMP+, ours); plain MSM as a reference line.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ORANGE, BLUE, AQUA, GRAY, INK, INK2, GRID = "#f47230", "#257de0", "#00b894", "#8c8c8c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

df = pd.read_csv("results/full_run.csv")
df["F1_perfect"] = 2 * df.PC / (1 + df.PC)
msm = df[df.method == "msm"].set_index("bootstrap")
ALL = {"msmp": ("MSMP (SAC 2016): title model words, no cleaning", AQUA, 2.2),
       "msmp+": ("MSMP+ (CAiSE 2018): binary minhash", ORANGE, 2.2),
       "idf": ("Ours: IDF-weighted minhash", BLUE, 2.6)}
METHODS = {k: v for k, v in ALL.items() if (df.method == k).any()}


def per_boot(method):
    """Each bootstrap's LSH points of a method plus its fraction-1 point (MSM on all comparable pairs)."""
    d = df[df.method == method]
    for b, g in d.groupby("bootstrap"):
        if not (g.t == 0).any() and b in msm.index:          # MSMP+ and ours share the plain-MSM job
            g = pd.concat([g, msm.loc[[b]].reset_index()])
        g = g[g.fraction_msm > 0].sort_values("fraction_msm").drop_duplicates("fraction_msm")
        yield b, g


def curve(method, col, n=300):
    gs = list(per_boot(method))
    grid = np.logspace(np.log10(max(g.fraction_msm.min() for _, g in gs)), 0, n)
    return grid, np.mean([np.interp(np.log10(grid), np.log10(g.fraction_msm), g[col]) for _, g in gs], 0)


PANELS = [("PC", "Pair completeness (CAiSE Fig. 2)"), ("PQ", "Pair quality (CAiSE Fig. 3)"),
          ("F1_perfect", '"F1-measure" of CAiSE Fig. 4 = 2·PC/(1+PC)'),
          ("F1_star", "F1* = harmonic mean of PQ and PC (assignment)"),
          ("msm_F1", "F1-measure of MSM (CAiSE Fig. 5)")]
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
for ax, (col, title) in zip(axes.ravel(), PANELS):
    for m, (label, color, lw) in METHODS.items():
        x, y = curve(m, col)
        ax.plot(x, y, color=color, lw=lw)
    if col == "msm_F1":
        ax.axhline(msm.msm_F1.mean(), color=GRAY, lw=1.3, ls="-.")
    ax.set_xscale("log"); ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, {"PQ": 0.9, "msm_F1": 0.8}.get(col, 1.02))
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Fraction of comparisons (of MSM's comparable pairs, log scale)", color=INK2)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
nb = df.bootstrap.nunique()
lax = axes[1, 2]; lax.axis("off")
leg = [(Line2D([], [], color=c, lw=lw), lab) for lab, c, lw in METHODS.values()]
leg.append((Line2D([], [], color=GRAY, lw=1.3, ls="-."), f"MSM on all comparable pairs, CAiSE cleaning ({msm.msm_F1.mean():.3f})"))
lax.legend([h for h, _ in leg], [l for _, l in leg], loc="upper left", frameon=False, fontsize=10.5)
lax.text(0.0, 0.42, f"Test sets, mean of {nb} bootstraps (seeds 100-{99 + nb}).\n"
         "MSM parameters alpha, beta, gamma, mu, epsilon in {0, 0.1, ..., 1}\n"
         "and eta (ours) chosen on the training split of each bootstrap.\n"
         "Each curve ends at fraction 1: MSM on all comparable pairs\n"
         "(MSMP: its own MSM without cleaning).", transform=lax.transAxes, fontsize=9.5, color=INK2, va="top")
fig.tight_layout()
fig.savefig("results/full_run_figs.png", dpi=140, facecolor="white")

# table: values at fixed fractions (per bootstrap interpolation on log x), the threshold chosen on training F1,
# MSM on all pairs; paired differences of ours against each baseline
FR = (0.001, 0.005, 0.01, 0.05, 0.1)
rows = []
for m in METHODS:
    for b, g in per_boot(m):
        r = dict(method=m, bootstrap=b)
        lx = np.log10(g.fraction_msm)
        for f in FR:
            for col in ("PC", "PQ", "F1_star", "F1_perfect", "msm_F1"):
                r[f"{col}@{f:g}"] = float(np.interp(np.log10(f), lx, g[col], left=np.nan))
        lsh = g[(g.method == m) & (g.t > 0)]
        best = lsh.loc[lsh.train_F1.idxmax()]
        r.update(msm_F1_trainchosen=best.msm_F1, fraction_trainchosen=best.fraction_msm, t_trainchosen=best.t,
                 msm_F1_allpairs=g[g.fraction_msm == 1].msm_F1.iloc[0],
                 eta=lsh.eta.iloc[0] if "eta" in lsh else np.nan)
        rows.append(r)
per = pd.DataFrame(rows)
groups = {m: per[per.method == m].set_index("bootstrap").drop(columns="method") for m in METHODS}
if "idf" in groups:
    for base in [m for m in METHODS if m != "idf"]:
        groups[f"idf - {base} (paired)"] = groups["idf"] - groups[base]
table = pd.DataFrame({name: pd.concat({"mean": g.mean(), "sd": g.std(), "n_better": (g > 0).sum()}, axis=1).stack()
                      for name, g in groups.items()}).T
table.columns = [f"{m}|{s}" for m, s in table.columns]
table.to_csv("results/full_run_table.csv")
pd.set_option("display.width", 220)
key = ["PC@0.01", "PQ@0.01", "F1_star@0.001", "F1_star@0.01", "msm_F1@0.01", "msm_F1@0.05", "msm_F1_trainchosen",
       "fraction_trainchosen", "msm_F1_allpairs", "eta"]
print(table[[f"{k}|{s}" for k in key for s in ("mean", "sd")]].round(3).T.to_string())
print(f"plain MSM on all pairs: F1 {msm.msm_F1.mean():.3f} +- {msm.msm_F1.std():.3f} ({nb} bootstraps)")
print("wrote results/full_run_figs.png and results/full_run_table.csv")
