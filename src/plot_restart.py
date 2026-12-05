"""Figure: RWR performance vs restart probability (mean +/- SD over splits), with baselines.
Usage (repo root): python src/plot_restart.py
"""
import argparse, os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main(a):
    d = pd.read_csv(f"{a.results}/rwr_restart_experiment.csv")
    panels = [("auroc", "AUROC"), ("auprc", "AUPRC"), ("recall@500", "Recall@500")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (m, title) in zip(axes, panels):
        g = d[d.method == "RWR"].groupby("restart")[m].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3, color="#1f6fb2", label="RWR")
        for meth, ls in [("degree", "--"), ("random", ":")]:
            ax.axhline(d[d.method == meth][m].mean(), color="gray", ls=ls, label=f"{meth} baseline")
        ax.set_xlabel("Restart probability r"); ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("RWR on STRING (score >= 700): held-out SLE gene recovery, 10 random 80/20 splits", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(a.results, exist_ok=True)
    fig.savefig(f"{a.results}/rwr_restart_plot.png", dpi=200)
    print("saved", f"{a.results}/rwr_restart_plot.png")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--results", default="results"); main(p.parse_args())