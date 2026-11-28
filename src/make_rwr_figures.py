"""Slide-ready RWR figures from results/rwr_restart_experiment.csv.
Usage (repo root): python src/make_rwr_figures.py
Writes results/fig_rwr_restart.png and results/fig_rwr_comparison.png
"""
import argparse
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREY, LIGHT = "#1f6fb2", "#6b6b6b", "#b8b8b8"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})

def main(a):
    d = pd.read_csv(f"{a.results}/rwr_restart_experiment.csv")

    # Figure 1: AUROC vs restart probability
    g = d[d.method == "RWR"].groupby("restart").auroc.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", ms=9, lw=2.5, capsize=5, color=BLUE)
    for name, ls in [("degree", "--"), ("random", ":")]:
        v = d[d.method == name].auroc.mean()
        ax.axhline(v, color=GREY, ls=ls, lw=2)
        ax.text(0.905, v + 0.004, f"{name} ({v:.2f})", ha="right", color=GREY, fontsize=13)
    ax.set_ylim(0.45, 0.72); ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_xlabel("Restart probability r"); ax.set_ylabel("AUROC (held-out SLE genes)")
    ax.set_title("RWR beats both baselines at every r", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(f"{a.results}/fig_rwr_restart.png", dpi=200); plt.close(fig)

    # Figure 2: method comparison (final RWR setting = best AUROC r)
    best = g["mean"].idxmax()
    rows = [("Random", d[d.method == "random"]), ("Degree\nonly", d[d.method == "degree"]),
            (f"RWR\n(r={best})", d[(d.method == "RWR") & (d.restart == best)])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (m, title, scale, fmt) in zip(axes, [("auroc", "AUROC", 1, "{:.2f}"),
                                                 ("recall@500", "Hidden genes found in top 500 (%)", 100, "{:.0f}%")]):
        mu = [r[1][m].mean() * scale for r in rows]; sd = [r[1][m].std() * scale for r in rows]
        ax.bar([r[0] for r in rows], mu, yerr=sd, capsize=6, color=[LIGHT, LIGHT, BLUE], width=0.6)
        for i, v in enumerate(mu):
            ax.text(i, v + sd[i] + (0.01 if scale == 1 else 0.6), fmt.format(v), ha="center", fontsize=14, fontweight="bold")
        ax.set_title(title, fontsize=15)
        ax.set_ylim(0.4, 0.78) if m == "auroc" else ax.set_ylim(0, 24)
    fig.suptitle("RWR recovers held-out SLE genes better than chance or degree", x=0.01, ha="left", fontweight="bold", fontsize=16)
    fig.tight_layout(); fig.savefig(f"{a.results}/fig_rwr_comparison.png", dpi=200); plt.close(fig)
    print("saved fig_rwr_restart.png, fig_rwr_comparison.png in", a.results)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--results", default="results"); main(p.parse_args())