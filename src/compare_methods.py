"""v1 (historical) comparison of the GCN variants (Member 3) with RWR (Member 2) and baselines.
Superseded by src/final_report.py (results/final/); kept so the v1 numbers stay reproducible.

Usage (repo root, after src/rwr.py and src/gcn.py):
  python src/compare_methods.py

Reads  results/{rwr_restart_experiment,rwr_scores,rwr_rankings}.csv              (Member 2)
       results/archive/v1_gcn/{gcn_experiment.csv,gcn_split_scores.npz,gcn_scores.csv,gcn_rankings.csv}
Writes results/archive/v1_gcn/performance_comparison.csv  mean ± std of every metric + hit counts
       results/archive/v1_gcn/statistical_tests.csv       paired Wilcoxon + corrected t-test
       results/archive/v1_gcn/hub_bias.csv                degree bias
       results/archive/v1_gcn/topk_overlap.csv            GCN vs RWR top-K overlap
       results/archive/v1_gcn/figures/{roc_pr_curves,metric_boxplots,recall_at_k,score_vs_degree}.png
Does not modify any RWR file.
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr, t as t_dist
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, \
    average_precision_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, rwr, masks      # noqa: E402
from evaluation import KS                                  # noqa: E402

PRIMARY = "RWR-GCN_hybrid"
METRICS = ["auroc", "auprc", "median_rank"] + \
          [f"{m}@{k}" for m in ("precision", "recall") for k in KS]
ORDER = ["RWR-GCN_hybrid", "GCN_structural", "MLP_hybrid", "MLP_structural",
         "RWR", "RWR_degnorm", "degree", "random"]
# fixed categorical order: colour follows the method, never its rank
COLORS = {"RWR-GCN_hybrid": "#257de0", "RWR": "#f47230", "RWR_degnorm": "#00b894",
          "degree": "#f2a600", "GCN_structural": "#ee7fac", "MLP_hybrid": "#008a17",
          "MLP_structural": "#6a4ce2", "random": "#9c9c9c"}
STYLES = {"RWR-GCN_hybrid": "-", "GCN_structural": "-", "MLP_hybrid": "-.",
          "MLP_structural": "-.", "RWR": "--", "RWR_degnorm": "--", "degree": ":",
          "random": ":"}


def style(ax):
    ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)


def corrected_ttest(d, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated random splits.
    Inflates the variance by (1/J + n_test/n_train) because the J splits share data."""
    J = len(d); var = np.var(d, ddof=1)
    if var == 0: return np.nan, np.nan
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    return t, 2 * t_dist.sf(abs(t), J - 1)


def load_results(R, V):
    rwr_res = pd.read_csv(f"{R}/rwr_restart_experiment.csv")
    # RWR restart as chosen by Member 2 (best mean AUROC over the 10 outer splits). Note: this
    # selection used outer-test results, so the RWR baselines are, if anything, optimistic.
    best = {m: rwr_res[rwr_res.method == m].groupby("restart").auroc.mean().idxmax()
            for m in ("RWR", "RWR_degnorm")}
    parts = [rwr_res[(rwr_res.method == m) & (rwr_res.restart == r)] for m, r in best.items()]
    parts.append(rwr_res[rwr_res.method.isin(["degree", "random"])])
    gcn = pd.read_csv(f"{V}/gcn_experiment.csv")
    assert list(gcn.columns) == list(rwr_res.columns), "gcn_experiment.csv column mismatch"
    parts.append(gcn[~gcn.method.isin(["degree", "random"])])
    for m in ("degree", "random"):          # same splits + same evaluation -> identical numbers
        x = rwr_res[rwr_res.method == m].sort_values("split")[METRICS].values
        y = gcn[gcn.method == m].sort_values("split")[METRICS].values
        assert np.allclose(x, y), f"{m} baseline differs between RWR and GCN runs"
    res = pd.concat(parts, ignore_index=True)
    for k in KS:                            # top-K recovery counts (number of test genes found)
        res[f"hits@{k}"] = (res[f"recall@{k}"] * res.n_test).round().astype(int)
    rwr_range = rwr_res[rwr_res.method.isin(["RWR", "RWR_degnorm"])].groupby(
        ["method", "restart"])[["auroc", "auprc"]].mean()
    return res, best, rwr_range


def main(a):
    R, P, V = a.results, a.processed, a.v1
    F = f"{V}/figures"; os.makedirs(F, exist_ok=True)
    res, best, rwr_range = load_results(R, V)
    order = [m for m in ORDER if m in set(res.method)]
    print(f"RWR restart (Member 2's choice, best mean AUROC): RWR {best['RWR']}, "
          f"RWR_degnorm {best['RWR_degnorm']}")
    print("RWR mean AUROC/AUPRC over all restarts (sensitivity):")
    print(rwr_range.round(4).to_string())

    # ---------------------------------------------------------------- performance table
    cols = METRICS + [f"hits@{k}" for k in KS]
    g = res.groupby("method")[cols]
    mean, std = g.mean().loc[order], g.std().loc[order]
    perf = pd.DataFrame(index=pd.Index(order, name="method"))
    perf["uses_rwr_features"] = [m in ("RWR-GCN_hybrid", "MLP_hybrid") for m in order]
    perf["restart"] = [best.get(m, np.nan) for m in order]
    perf["n_splits"] = res.groupby("method").split.nunique().loc[order]
    for c in cols:
        perf[c] = [f"{mu:.0f} ± {sd:.0f}" if c == "median_rank" else
                   f"{mu:.1f} ± {sd:.1f}" if c.startswith("hits") else
                   f"{mu:.4f} ± {sd:.4f}" for mu, sd in zip(mean[c], std[c])]
    for c in cols:
        perf[f"{c}_mean"], perf[f"{c}_std"] = mean[c], std[c]
    perf.to_csv(f"{V}/performance_comparison.csv")
    print("\nmean ± std over 10 splits (n_test = 60 per split; hits = test genes in top K)")
    print(perf[["auroc", "auprc", "median_rank", "precision@100", "recall@100", "hits@50",
                "hits@100", "hits@200", "hits@500"]].to_string())

    # ---------------------------------------------------------------- paired tests
    n_test = res.n_test.iloc[0]; n_train = 298 - n_test
    piv = res.pivot_table(index="split", columns="method", values=["auroc", "auprc"])
    pairs = [(PRIMARY, "RWR"), (PRIMARY, "RWR_degnorm"), (PRIMARY, "degree"),
             ("GCN_structural", "RWR"), ("GCN_structural", "RWR_degnorm"),
             ("GCN_structural", "degree"),
             (PRIMARY, "MLP_hybrid"), ("GCN_structural", "MLP_structural"),
             (PRIMARY, "GCN_structural")]
    tests = []
    for x, y in pairs:
        if x not in order or y not in order: continue
        for met in ("auroc", "auprc"):
            d = (piv[met][x] - piv[met][y]).values
            w = wilcoxon(d)
            tc, pc = corrected_ttest(d, n_train, n_test)
            tests.append({"comparison": f"{x} vs {y}", "metric": met, "mean_diff": d.mean(),
                          "wins": int((d > 0).sum()), "n_splits": len(d),
                          "wilcoxon_W": w.statistic, "wilcoxon_p": w.pvalue,
                          "corrected_t": tc, "corrected_t_p": pc})
    tests = pd.DataFrame(tests); tests.to_csv(f"{V}/statistical_tests.csv", index=False)
    print("\npaired tests over the 10 splits (splits overlap -> Wilcoxon p is optimistic; "
          "corrected resampled t-test accounts for the overlap)")
    print(tests.round(4).to_string(index=False))

    # ---------------------------------------------------------------- per-split scores
    ids, idx, A = load_network(f"{P}/high_confidence_ppi.csv")
    W = transition(A); n = len(ids)
    deg = np.asarray((A > 0).sum(axis=0)).ravel().astype(float)
    deg_w = np.asarray(A.sum(axis=0)).ravel()
    S = np.load(f"{V}/gcn_split_scores.npz", allow_pickle=True)
    assert (S["protein_id"] == ids).all(), "node order differs from rwr.load_network"
    gvars = [m for m in order if f"{m}__split_0" in S.files]
    n_splits = res[res.method == PRIMARY].split.nunique()

    def split_scores(i):
        seeds = pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"]
        tests_ = pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"]
        s_mask, t_mask = masks(n, idx, seeds, tests_)
        sc = {m: S[f"{m}__split_{i}"] for m in gvars}
        p = rwr(W, np.where(s_mask)[0], best["RWR"])
        sc["RWR"] = p
        sc["RWR_degnorm"] = rwr(W, np.where(s_mask)[0], best["RWR_degnorm"]) \
            / np.sqrt(np.maximum(deg_w, 1e-12))
        sc["degree"] = deg
        sc["random"] = np.random.default_rng(i).random(n)
        return sc, ~s_mask, t_mask

    per_split = [split_scores(i) for i in range(n_splits)]

    # ---------------------------------------------------------------- degree bias
    hub = []
    for m in [x for x in order if x != "random"]:
        rho, d1, md = [], [], []
        for sc, cm, _ in per_split:
            s, dg = sc[m][cm], deg[cm]
            rho.append(spearmanr(s, dg)[0])
            top = np.argsort(-s, kind="stable")[:100]
            d1.append((dg[top] == 1).mean()); md.append(np.median(dg[top]))
        hub.append({"scope": "10 splits (mean)", "method": m, "spearman_rho_vs_degree": np.mean(rho),
                    "median_degree_top100": np.mean(md), "frac_degree1_top100": np.mean(d1)})
    # final rankings (all 298 labelled genes as seeds)
    gs = pd.read_csv(f"{V}/gcn_scores.csv"); rs = pd.read_csv(f"{R}/rwr_scores.csv")
    lab = pd.read_csv(f"{P}/labelled_genes.csv")
    f_seed = [idx[x] for x in lab["#string_protein_id"] if x in idx]
    final = pd.DataFrame({"protein_id": ids, "degree": deg})
    final[PRIMARY] = final.protein_id.map(dict(zip(gs.protein_id, gs.gcn_score)))
    final["RWR"] = final.protein_id.map(dict(zip(rs.protein_id, rs.rwr_score)))
    final["RWR_degnorm"] = rwr(W, f_seed, best["RWR_degnorm"]) / np.sqrt(np.maximum(deg_w, 1e-12))
    final["is_seed"] = final.protein_id.isin(set(lab["#string_protein_id"]))
    cand = final[~final.is_seed]
    for m in (PRIMARY, "RWR", "RWR_degnorm"):
        top = cand.nlargest(100, m)
        hub.append({"scope": "final ranking", "method": m,
                    "spearman_rho_vs_degree": spearmanr(cand[m], cand.degree)[0],
                    "median_degree_top100": top.degree.median(),
                    "frac_degree1_top100": (top.degree == 1).mean(),
                    "frac_degree1_top30": (cand.nlargest(30, m).degree == 1).mean()})
    hub = pd.DataFrame(hub)
    hub["frac_degree1_all_candidates"] = (cand.degree == 1).mean()
    hub["median_degree_all_candidates"] = cand.degree.median()
    hub.to_csv(f"{V}/hub_bias.csv", index=False)
    print("\ndegree bias (non-seed candidates)")
    print(hub.round(3).to_string(index=False))

    # ---------------------------------------------------------------- top-K overlap
    gr = pd.read_csv(f"{V}/gcn_rankings.csv").sort_values("rank")
    rr = pd.read_csv(f"{R}/rwr_rankings.csv").sort_values("rank")
    ov = []
    for k in (50, 100, 200):
        a_, b_ = set(gr.protein_id[:k]), set(rr.protein_id[:k])
        sh = a_ & b_
        genes = gr[gr.protein_id.isin(sh)].gene.fillna(gr.protein_id).tolist()
        ov.append({"K": k, "shared": len(sh), "jaccard": len(sh) / len(a_ | b_),
                   "shared_genes": ";".join(genes)})
    ov = pd.DataFrame(ov); ov.to_csv(f"{V}/topk_overlap.csv", index=False)
    print("\ntop-K overlap, final GCN (hybrid) vs final RWR rankings")
    print(ov.round(3).to_string(index=False))

    # ---------------------------------------------------------------- figures
    sc, cand_m, t_m = per_split[0]
    y = t_m[cand_m].astype(int)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for m in [x for x in (PRIMARY, "GCN_structural", "RWR", "degree") if x in sc]:
        s = sc[m][cand_m]
        fpr, tpr, _ = roc_curve(y, s); pr, rc, _ = precision_recall_curve(y, s)
        ax[0].plot(fpr, tpr, STYLES[m], color=COLORS[m], lw=2,
                   label=f"{m} (AUROC {roc_auc_score(y, s):.3f})")
        ax[1].plot(rc, pr, STYLES[m], color=COLORS[m], lw=2,
                   label=f"{m} (AUPRC {average_precision_score(y, s):.4f})")
    ax[0].plot([0, 1], [0, 1], color="#c8c8c8", lw=1)
    ax[1].axhline(y.mean(), color="#c8c8c8", lw=1)
    ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
    ax[1].set(xlabel="recall", ylabel="precision (log)", title="Precision-recall",
              yscale="log")
    for x in ax: style(x); x.legend(frameon=False, fontsize=8)
    fig.suptitle("Held-out SLE genes, split 0 (candidates = all non-seed nodes)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{F}/roc_pr_curves.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for j, met in enumerate(("auroc", "auprc")):
        data = [res[res.method == m][met].values for m in order]
        bp = ax[j].boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                           medianprops=dict(color="#222", lw=1.5))
        for patch, m in zip(bp["boxes"], order):
            patch.set_facecolor(COLORS[m]); patch.set_alpha(0.55); patch.set_edgecolor("#555")
        for k, d in enumerate(data):
            ax[j].scatter(np.full(len(d), k + 1) + np.random.default_rng(k).uniform(-.12, .12,
                          len(d)), d, s=12, color="#333", zorder=3, lw=0)
        ax[j].set_xticks(range(1, len(order) + 1), [m.replace("_", "\n") for m in order],
                         fontsize=8)
        ax[j].set(title=f"{met.upper()} across 10 splits", ylabel=met.upper())
        if met == "auroc": ax[j].axhline(0.5, color="#c8c8c8", lw=1, zorder=0)
        style(ax[j])
    fig.tight_layout(); fig.savefig(f"{F}/metric_boxplots.png", dpi=300); plt.close(fig)

    Kgrid = np.arange(10, 1001, 10)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for m in [x for x in order]:
        c = []
        for sc_, cm, tm in per_split:
            s = sc_[m][cm]; yy = tm[cm]
            c.append(np.cumsum(yy[np.argsort(-s, kind="stable")])[Kgrid - 1] / yy.sum())
        c = np.array(c); mu, sd = c.mean(0), c.std(0)
        ax.plot(Kgrid, mu, STYLES[m], color=COLORS[m], lw=2.2 if m in (PRIMARY, "RWR") else 1.5,
                label=m)
        if m in (PRIMARY, "RWR"):
            ax.fill_between(Kgrid, mu - sd, mu + sd, color=COLORS[m], alpha=0.12, lw=0)
    ax.set(xlabel="K (top-ranked candidates)", ylabel="Recall@K (mean over 10 splits)",
           title="Held-out SLE genes recovered in the top K (bands: ± sd)")
    style(ax); ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(f"{F}/recall_at_k.png", dpi=300); plt.close(fig)

    hb = hub[hub.scope == "final ranking"].set_index("method")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for j, m in enumerate((PRIMARY, "RWR")):
        ax[j].scatter(cand.degree, cand[m], s=3, alpha=0.25, color=COLORS[m], lw=0)
        ax[j].set(xscale="log", yscale="log" if m == "RWR" else "linear",
                  xlabel="degree (log)", ylabel=f"{m} score",
                  title=f"{m}: Spearman ρ vs degree = {hb.loc[m, 'spearman_rho_vs_degree']:.2f}")
        style(ax[j])
    fig.suptitle("Final-ranking scores of non-seed candidates vs network degree", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{F}/score_vs_degree.png", dpi=300); plt.close(fig)
    print(f"\nfigures written to {F}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results", help="RWR (Member 2) results")
    p.add_argument("--v1", default="results/archive/v1_gcn", help="v1 GCN outputs (historical archive)")
    main(p.parse_args())
