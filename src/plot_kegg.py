"""KEGG hsa05322 check as a grouped bar chart: non-seed, non-histone SLE pathway genes found in the
top K of each method's final ranking.

Reads:  results/kegg_{gcn,rwr,hybrid_gcn}.csv   (written by src/kegg_check.py)
Writes: results/comparison/figures/kegg_topk.png

Usage (repo root): python src/plot_kegg.py
"""
import argparse, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# name in results/kegg_{name}.csv -> (label, colour); order = bar order
METHODS = {"gcn": ("Standard GCN", "#127272"),
           "rwr": ("RWR", "#d98230"),
           "hybrid_gcn": ("Hybrid RWR-GCN", "#257de0")}
SET = "without histone genes"


def main(a):
    tabs = {}
    for m in METHODS:
        f = f"{a.results}/kegg_{m}.csv"
        if not os.path.exists(f): sys.exit(f"missing {f}: run src/kegg_check.py --name {m} first")
        d = pd.read_csv(f)
        tabs[m] = d[d.set == SET].set_index("K")
    ks = list(tabs["gcn"].index)
    exp = tabs["gcn"].expected_by_chance

    fig, ax = plt.subplots(figsize=(11, 5.6))
    x, w = np.arange(len(ks)), 0.26
    for j, (m, (lab, col)) in enumerate(METHODS.items()):
        h = tabs[m].loc[ks, "hits"].values
        bars = ax.bar(x + (j - 1) * w, h, w * 0.92, color=col, label=lab)
        ax.bar_label(bars, padding=3, fontsize=13, fontweight="bold", color="#1f3b3b")
    ax.set_xticks(x, [f"Top {k}" for k in ks], fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(t.hits.max() for t in tabs.values()) * 1.18)
    ax.set_yticks([])
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="x", length=0, pad=8)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=12)
    chance = ", ".join(f"{v:g}" for v in exp.values)
    fig.text(0.5, 0.02, f"Seeds and histone genes excluded. Expected by chance: {chance} genes at "
             f"top {', '.join(map(str, ks[:-1]))} and {ks[-1]}.", ha="center", fontsize=10.5, color="#333")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = f"{a.results}/comparison/figures"; os.makedirs(out, exist_ok=True)
    fig.savefig(f"{out}/kegg_topk.png", dpi=300, facecolor="white")
    print(pd.DataFrame({METHODS[m][0]: tabs[m].loc[ks, "hits"] for m in METHODS}).T.to_string())
    print(f"saved {out}/kegg_topk.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    main(p.parse_args())
