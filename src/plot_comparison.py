"""Comparison figures for RWR, standard GCN and hybrid RWR-GCN (plus degree-only and random
baselines), from the saved per-split score files. No model is retrained.

Reads:  results/rwr/per_split/rwr_split{i}.csv          (RWR scores + node degree)
        results/gcn/per_split/gcn_split{i}.csv
        results/hybrid_gcn/per_split/hybrid_gcn_split{i}.csv
Writes: results/comparison/figures/metrics_mean_sd.png   AUROC, AUPRC, Recall@500 (mean ± SD, dots = splits)
        results/comparison/figures/recall_at_k.png        Recall@K curves (mean, bands = ± SD)

Usage (repo root): python src/plot_comparison.py
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation import evaluate, METRICS                      # noqa: E402

# label, colour, line style; order = order on the x-axis / in the legend
METHODS = {"random": ("Random", "#9c9c9c", ":"),
           "degree": ("Degree only", "#e6a700", ":"),
           "rwr": ("RWR", "#f47230", "--"),
           "gcn": ("Standard GCN", "#6b4de6", "-"),
           "hybrid_gcn": ("Hybrid RWR-GCN", "#257de0", "-")}
MAIN = ("rwr", "gcn", "hybrid_gcn")
TITLES = {"auroc": "AUROC", "auprc": "AUPRC", "recall@500": "Recall@500"}


def load(res, method, n_splits):
    files = [f"{res}/{method}/per_split/{method}_split{i}.csv" for i in range(n_splits)]
    missing = [f for f in files if not os.path.exists(f)]
    if missing: sys.exit(f"missing per-split files, e.g. {missing[0]}")
    return [pd.read_csv(f) for f in files]


def split_scores(res, n_splits):
    """{method: [(scores, candidate_mask, test_mask) per split]}; the baselines are built exactly
    as in src/rwr.py (degree column; np.random.default_rng(i) over all nodes)."""
    rwr = load(res, "rwr", n_splits)
    out = {m: [] for m in METHODS}
    for m in ("gcn", "hybrid_gcn"):
        for i, d in enumerate(load(res, m, n_splits)):
            assert (d.protein_id.values == rwr[i].protein_id.values).all(), f"{m} split {i}: node order"
            assert (d.is_test.values == rwr[i].is_test.values).all(), f"{m} split {i}: test genes"
            out[m].append((d.score.values, ~d.is_seed.values, d.is_test.values))
    for i, d in enumerate(rwr):
        cand, test = ~d.is_seed.values, d.is_test.values
        out["rwr"].append((d.score.values, cand, test))
        out["degree"].append((d.degree.values, cand, test))
        out["random"].append((np.random.default_rng(i).random(len(d)), cand, test))
    return out


def recall_curve(s, cand, test, ks):
    sc, y = s[cand], test[cand]
    hits = np.cumsum(y[np.argsort(-sc, kind="stable")])
    return hits[ks - 1] / y.sum()


def style(ax):
    ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)


def main(a):
    S = split_scores(a.results, a.n_splits)
    rows = [{"method": m, "split": i, **evaluate(*x)} for m, L in S.items() for i, x in enumerate(L)]
    df = pd.DataFrame(rows)
    out = f"{a.results}/comparison/figures"; os.makedirs(out, exist_ok=True)
    summ = df.groupby("method", sort=False)[METRICS].agg(["mean", "std"])
    print(f"mean ± SD over {a.n_splits} splits")
    for m in METHODS:
        print(f"  {METHODS[m][0]:<16}" + "  ".join(f"{TITLES[c]} {summ.loc[m, (c, 'mean')]:.4f} ± "
                                                   f"{summ.loc[m, (c, 'std')]:.4f}" for c in METRICS))

    # ---- figure 1: AUROC, AUPRC, Recall@500 (mean ± SD, one dot per split)
    rng = np.random.default_rng(0)                      # horizontal jitter of the dots only
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, c in zip(axes, METRICS):
        for x, m in enumerate(METHODS):
            lab, col, _ = METHODS[m]
            v = df[df.method == m][c].values
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=col, alpha=0.45, lw=0)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=9, color=col, capsize=5, lw=2)
        if c == "auroc": ax.axhline(0.5, color="#bbbbbb", lw=1)
        ax.set_xticks(range(len(METHODS)), [METHODS[m][0].replace(" ", "\n", 1) for m in METHODS])
        ax.set_title(f"{TITLES[c]}: mean ± SD over {a.n_splits} splits")
        style(ax)
    axes[0].set_ylabel("score (held-out SLE genes)")
    fig.text(0.5, 0.01, "dots = individual splits; 60 held-out SLE genes per split, 17,287 candidates",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{out}/metrics_mean_sd.png", dpi=300); plt.close(fig)

    # ---- figure 2: Recall@K curves
    ks = np.arange(10, a.kmax + 1, 10)
    fig, ax = plt.subplots(figsize=(10, 6.2))
    for m in reversed(list(METHODS)):                   # main methods drawn last (on top)
        lab, col, ls = METHODS[m]
        R = np.array([recall_curve(*x, ks) for x in S[m]])
        mu = R.mean(0)
        ax.plot(ks, mu, ls, color=col, lw=3 if m in MAIN else 2, label=lab)
        if m in MAIN:
            sd = R.std(0, ddof=1)
            ax.fill_between(ks, mu - sd, mu + sd, color=col, alpha=0.12, lw=0)
    ax.axvline(500, color="#bbbbbb", lw=1, ls="--")
    ax.text(505, ax.get_ylim()[1] * 0.97, "K = 500", color="#777", fontsize=9, va="top")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, loc="upper left")
    ax.set(xlabel="K (top-ranked candidates)", ylabel=f"Recall@K (mean over {a.n_splits} splits)",
           title="Held-out SLE genes recovered in the top K (bands: ± SD)")
    style(ax)
    fig.tight_layout(); fig.savefig(f"{out}/recall_at_k.png", dpi=300); plt.close(fig)
    print(f"\nsaved metrics_mean_sd.png, recall_at_k.png in {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--n_splits", type=int, default=10)
    p.add_argument("--kmax", type=int, default=1000)
    main(p.parse_args())
