"""Recall@K and ROC curves (mean over splits) from the per-split score files:
results/rwr/per_split/rwr_split{i}.csv (required), results/gcn/per_split/gcn_split{i}.csv and
results/hybrid_gcn/per_split/hybrid_gcn_split{i}.csv (used if present). Degree and random
baselines are derived from the RWR files' 'degree' column / random scores.
Files need columns: protein_id, score, is_seed, is_test (rwr files also have degree).
Usage (repo root): python src/plot_curves.py
"""
import argparse, glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

COL = {"rwr": "#1f6fb2", "gcn": "#e08a1e", "hybrid_gcn": "#2a9d8f", "degree": "#6b6b6b", "random": "#9a9a9a"}
LAB = {"rwr": "RWR", "gcn": "Standard GCN", "hybrid_gcn": "Hybrid RWR-GCN", "degree": "Degree only", "random": "Random"}
STY = {"rwr": "-", "gcn": "-", "hybrid_gcn": "-", "degree": "--", "random": ":"}
MAIN = ("rwr", "gcn", "hybrid_gcn")
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})

def load(res, method):
    files = sorted(glob.glob(f"{res}/{method}/per_split/{method}_split*.csv"))
    return [pd.read_csv(f) for f in files]

def curves(dfs, score_col, kmax, rng=None):
    ks = np.arange(1, kmax + 1); fpr_grid = np.linspace(0, 1, 201)
    rec, tpr = [], []
    for d in dfs:
        c = d[~d.is_seed]
        s = rng.random(len(c)) if rng is not None else c[score_col].values
        y = c.is_test.values.astype(int)
        order = np.argsort(-s, kind="stable")
        rec.append(np.cumsum(y[order])[:kmax] / y.sum())
        f, t, _ = roc_curve(y, s); tpr.append(np.interp(fpr_grid, f, t))
    return ks, np.array(rec), fpr_grid, np.array(tpr)

def main(a):
    data = {m: load(a.results, m) for m in MAIN}
    data = {m: v for m, v in data.items() if v}
    if "rwr" not in data: raise SystemExit("no results/rwr/per_split/rwr_split*.csv found; run rwr.py first")
    rng = np.random.default_rng(0)
    res = {}
    for m, dfs in data.items(): res[m] = curves(dfs, "score", a.kmax)
    res["degree"] = curves(data["rwr"], "degree", a.kmax)
    res["random"] = curves(data["rwr"], None, a.kmax, rng)
    order = [m for m in MAIN + ("degree", "random") if m in res]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for m in order:
        ks, rec, *_ = res[m]; mu = rec.mean(0) * 100
        ax.plot(ks, mu, STY[m], color=COL[m], lw=3 if m in MAIN else 2, label=LAB[m])
        if m in MAIN:
            sd = rec.std(0) * 100; ax.fill_between(ks, mu - sd, mu + sd, color=COL[m], alpha=0.15)
    ax.set_xlabel("Top K genes examined"); ax.set_ylabel("Hidden SLE genes found (%)")
    ax.set_title("Hidden SLE genes recovered in the top K", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=13); fig.tight_layout()
    fig.savefig(f"{a.results}/fig_recall_at_k.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    for m in order:
        _, _, fg, tpr = res[m]
        ax.plot(fg, tpr.mean(0), STY[m], color=COL[m], lw=3 if m in MAIN else 2, label=LAB[m])
    ax.plot([0, 1], [0, 1], color="#cccccc", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (mean over splits)", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=13, loc="lower right"); fig.tight_layout()
    fig.savefig(f"{a.results}/fig_roc.png", dpi=200); plt.close(fig)
    print("saved fig_recall_at_k.png, fig_roc.png in", a.results, "| methods:", order)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--results", default="results")
    p.add_argument("--kmax", type=int, default=2000); main(p.parse_args())
