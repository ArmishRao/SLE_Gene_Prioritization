"""v2 (EXPLORATORY) comparison: GCN/MLP/APPNP + bio features, degree fix, ensemble (Member 3).
Superseded by src/final_report.py (results/final/); kept so the v2 numbers stay reproducible.

Usage (repo root):  python src/compare_methods_v2.py
Reads  results/{rwr_restart_experiment,rwr_scores,rwr_rankings,kegg_rwr}.csv            (Member 2)
       results/archive/v1_gcn/{gcn_experiment.csv,gcn_split_scores.npz,gcn_scores.csv,gcn_rankings.csv,kegg_gcn.csv}
       results/archive/v2_exploratory/gcn_v2_{experiment.csv,split_scores.npz,run_config.json,scores.csv,rankings.csv}
Writes results/archive/v2_exploratory/{performance_comparison_v2,statistical_tests_v2,degree1_counts_v2,
       kegg_gcn_v2}.csv (KEGG via Member 2's src/kegg_check.py, unmodified) and figures/*.png
"""
import argparse, json, os, subprocess, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, rwr, masks             # noqa: E402
from evaluation import KS                                         # noqa: E402
from compare_methods import corrected_ttest, METRICS, style       # noqa: E402

V1 = ["RWR-GCN_hybrid", "GCN_structural", "MLP_hybrid", "MLP_structural"]
GROUP_COLOR = {"v2": "#257de0", "v2 extra": "#6a4ce2", "v1": "#ee7fac", "RWR": "#f47230",
               "baseline": "#9c9c9c"}


def main(a):
    R, P, D1, D2 = a.results, a.processed, a.v1, a.v2
    F = f"{D2}/figures"; os.makedirs(F, exist_ok=True)
    cfg = json.load(open(f"{D2}/gcn_v2_run_config.json"))
    main_v, ens = cfg["main"], cfg["ensemble"]
    fix = f"{main_v}+degfix"
    rwr_res = pd.read_csv(f"{R}/rwr_restart_experiment.csv")
    best = cfg["rwr_restarts"]
    v1 = pd.read_csv(f"{D1}/gcn_experiment.csv")
    v2 = pd.read_csv(f"{D2}/gcn_v2_experiment.csv")
    assert list(v1.columns) == list(v2.columns) == list(rwr_res.columns)
    for m in ("degree", "random"):          # same splits + evaluation -> identical baselines
        y = v2[v2.method == m].sort_values("split")
        x = rwr_res[(rwr_res.method == m) & rwr_res.split.isin(y.split)].sort_values("split")
        assert np.allclose(x[METRICS].values, y[METRICS].values)
    parts = [rwr_res[(rwr_res.method == m) & (rwr_res.restart == r)] for m, r in best.items()]
    parts += [rwr_res[rwr_res.method.isin(["degree", "random"])],
              v1[v1.method.isin(V1)], v2[~v2.method.isin(["degree", "random"])]]
    res = pd.concat(parts, ignore_index=True)
    for k in KS:
        res[f"hits@{k}"] = (res[f"recall@{k}"] * res.n_test).round().astype(int)
    v2_models = [m for m in cfg["variants"]]
    v2_models = [main_v] + [m for m in v2_models if m != main_v]
    order = v2_models + [fix, ens] + V1 + ["RWR", "RWR_degnorm", "degree", "random"]
    group = {**{m: "v2" for m in v2_models}, fix: "v2 extra", ens: "v2 extra",
             **{m: "v1" for m in V1}, "RWR": "RWR", "RWR_degnorm": "RWR",
             "degree": "baseline", "random": "baseline"}

    # ------------------------------------------------------------ performance table
    cols = METRICS + [f"hits@{k}" for k in KS]
    g = res.groupby("method")[cols]
    mean, std = g.mean().loc[order], g.std().loc[order]
    perf = pd.DataFrame(index=pd.Index(order, name="method"))
    perf["group"] = [group[m] for m in order]
    perf["main_v2"] = [m == main_v for m in order]
    perf["uses_rwr"] = [("hybrid" in m) or m.startswith(("Ensemble", "RWR")) for m in order]
    perf["n_splits"] = res.groupby("method").split.nunique().loc[order]
    for c in cols:
        perf[c] = [f"{mu:.0f} ± {sd:.0f}" if c == "median_rank" else
                   f"{mu:.1f} ± {sd:.1f}" if c.startswith("hits") else
                   f"{mu:.4f} ± {sd:.4f}" for mu, sd in zip(mean[c], std[c])]
    for c in cols:
        perf[f"{c}_mean"], perf[f"{c}_std"] = mean[c], std[c]
    perf.to_csv(f"{D2}/performance_comparison_v2.csv")
    print(f"main v2 variant (inner validation): {main_v}")
    print(perf[["auroc", "auprc", "median_rank", "hits@100", "hits@500"]].to_string())

    # ------------------------------------------------------------ paired tests
    n_test = int(res.n_test.iloc[0]); n_train = 298 - n_test
    piv = res.pivot_table(index="split", columns="method", values=["auroc", "auprc"])
    pairs = [(main_v, "RWR"), (main_v, "RWR_degnorm"), (main_v, "RWR-GCN_hybrid"),
             ("GCN_structural+bio", "MLP_structural+bio"), ("GCN_hybrid+bio", "MLP_hybrid+bio"),
             ("APPNP_structural+bio", "MLP_structural+bio"), ("APPNP_hybrid+bio", "MLP_hybrid+bio"),
             ("GCN_structural", "MLP_structural"), ("RWR-GCN_hybrid", "MLP_hybrid"),
             ("GCN_structural+bio", "GCN_structural"), ("MLP_structural+bio", "MLP_structural"),
             ("GCN_hybrid+bio", "RWR-GCN_hybrid"), ("MLP_hybrid+bio", "MLP_hybrid"),
             ("APPNP_structural+bio", "RWR"), ("APPNP_hybrid+bio", "GCN_hybrid+bio"),
             (fix, main_v), (ens, "RWR"), (ens, "RWR_degnorm"), (ens, main_v)]
    seen, tests = set(), []
    for x, y in pairs:
        if x == y or (x, y) in seen or x not in piv["auroc"] or y not in piv["auroc"]: continue
        seen.add((x, y))
        for met in ("auroc", "auprc"):
            d = (piv[met][x] - piv[met][y]).values
            w = wilcoxon(d) if np.any(d != 0) else None
            tc, pc = corrected_ttest(d, n_train, n_test)
            tests.append({"comparison": f"{x} vs {y}", "metric": met, "mean_diff": d.mean(),
                          "wins": int((d > 0).sum()), "n_splits": len(d),
                          "wilcoxon_p": w.pvalue if w else np.nan,
                          "corrected_t": tc, "corrected_t_p": pc})
    tests = pd.DataFrame(tests); tests.to_csv(f"{D2}/statistical_tests_v2.csv", index=False)
    print("\npaired tests (corrected resampled t-test, Nadeau & Bengio)")
    print(tests.round(4).to_string(index=False))

    # ------------------------------------------------------------ per-split scores
    ids, idx, A = load_network(f"{P}/high_confidence_ppi.csv")
    W = transition(A); n = len(ids)
    deg = np.asarray((A > 0).sum(axis=0)).ravel().astype(float)
    deg_w = np.asarray(A.sum(axis=0)).ravel()
    S1 = np.load(f"{D1}/gcn_split_scores.npz", allow_pickle=True)
    S2 = np.load(f"{D2}/gcn_v2_split_scores.npz", allow_pickle=True)
    assert (S1["protein_id"] == ids).all() and (S2["protein_id"] == ids).all()
    n_splits = res[res.method == main_v].split.nunique()
    per = []
    for i in range(n_splits):
        sd_ = pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"]
        td_ = pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"]
        sm, tm = masks(n, idx, sd_, td_)
        sc = {m: S1[f"{m}__split_{i}"] for m in V1}
        sc.update({m: S2[f"{m}__split_{i}"] for m in v2_models + [fix, ens]})
        sc["RWR"] = rwr(W, np.where(sm)[0], best["RWR"])
        sc["RWR_degnorm"] = rwr(W, np.where(sm)[0], best["RWR_degnorm"]) / \
            np.sqrt(np.maximum(deg_w, 1e-12))
        sc["degree"] = deg; sc["random"] = np.random.default_rng(i).random(n)
        per.append((sc, ~sm, tm))

    # ------------------------------------------------------------ degree-1 counts
    lab = pd.read_csv(f"{P}/labelled_genes.csv")
    is_seed = np.isin(ids, lab["#string_protein_id"].values)
    old = pd.read_csv(f"{D1}/gcn_scores.csv").set_index("protein_id").gcn_score.loc[ids].values
    rs = pd.read_csv(f"{R}/rwr_scores.csv").set_index("protein_id").rwr_score.loc[ids].values
    new = pd.read_csv(f"{D2}/gcn_v2_scores.csv").set_index("protein_id").gcn_score.loc[ids].values
    finals = {"RWR-GCN_hybrid (v1, before)": old,
              f"{main_v} (v2, no degree rule)": S2["final_raw"],
              f"{main_v} (v2 final, rule {cfg['final']['degree_rule']})": new, "RWR": rs}
    d1 = []
    c = ~is_seed
    for m, s in finals.items():
        o = np.argsort(-s[c], kind="stable"); dg = deg[c][o]
        d1.append({"scope": "final ranking (298 seeds)", "ranking": m,
                   "degree1_top30": int((dg[:30] == 1).sum()),
                   "degree1_top100": int((dg[:100] == 1).sum()),
                   "median_degree_top100": float(np.median(dg[:100])),
                   "spearman_rho_vs_degree": spearmanr(s[c], deg[c])[0]})
    for m in ("RWR-GCN_hybrid", main_v, fix, "RWR"):
        t30, t100 = [], []
        for sc, cm, _ in per:
            o = np.argsort(-sc[m][cm], kind="stable"); dg = deg[cm][o]
            t30.append((dg[:30] == 1).sum()); t100.append((dg[:100] == 1).sum())
        d1.append({"scope": f"mean over {n_splits} splits", "ranking": m,
                   "degree1_top30": np.mean(t30), "degree1_top100": np.mean(t100)})
    d1 = pd.DataFrame(d1); d1.to_csv(f"{D2}/degree1_counts_v2.csv", index=False)
    print("\ndegree-1 proteins among the top-ranked non-seed candidates")
    print(d1.round(3).to_string(index=False))

    # ------------------------------------------------------------ KEGG (Member 2's script)
    out = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "kegg_check.py"),
                          "--ranking", f"{D2}/gcn_v2_rankings.csv", "--name", "gcn_v2",
                          "--results", D2], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-800:]
    kg = pd.read_csv(f"{D2}/kegg_gcn_v2.csv")
    comp = kg.merge(pd.read_csv(f"{D1}/kegg_gcn.csv"), on=["set", "K"], suffixes=("_v2", "_v1")) \
        .merge(pd.read_csv(f"{R}/kegg_rwr.csv").add_suffix("_rwr").rename(
            columns={"set_rwr": "set", "K_rwr": "K"}), on=["set", "K"])
    print("\nKEGG hsa05322 (non-seed pathway genes in the top K)")
    print(comp[["set", "K", "hits_v2", "hits_v1", "hits_rwr", "expected_by_chance_v2",
                "hypergeom_p_v2", "auroc_v2", "auroc_v1", "auroc_rwr"]].round(4).to_string(index=False))

    # ------------------------------------------------------------ top 20
    rk = pd.read_csv(f"{D2}/gcn_v2_rankings.csv")
    rr = pd.read_csv(f"{R}/rwr_rankings.csv"); gr1 = pd.read_csv(f"{D1}/gcn_rankings.csv")
    top = rk.head(20).copy()
    top["rwr_rank"] = top.protein_id.map(dict(zip(rr.protein_id, rr["rank"])))
    top["v1_rank"] = top.protein_id.map(dict(zip(gr1.protein_id, gr1["rank"])))
    print("\ntop 20 final v2 candidates")
    print(top[["rank", "gene", "gcn_score", "degree", "v1_rank", "rwr_rank"]].to_string(index=False))

    # ------------------------------------------------------------ figures
    fig, ax = plt.subplots(2, 1, figsize=(13, 8.5))
    for j, met in enumerate(("auroc", "auprc")):
        data = [res[res.method == m][met].values for m in order]
        bp = ax[j].boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                           medianprops=dict(color="#222", lw=1.5))
        for patch, m in zip(bp["boxes"], order):
            patch.set_facecolor(GROUP_COLOR[group[m]]); patch.set_alpha(0.55)
            patch.set_edgecolor("#555")
        for k, d in enumerate(data):
            ax[j].scatter(np.full(len(d), k + 1) + np.random.default_rng(k).uniform(-.12, .12,
                          len(d)), d, s=10, color="#333", zorder=3, lw=0)
        lbl = [m.replace("Ensemble_RWR+degnorm+", "Ensemble\n(RWR+degnorm+\n")
               .replace("+bio", "\n+bio").replace("+degfix", "\n+degfix").replace("_", "\n", 1)
               + (")" if m == ens else "") for m in order]
        ax[j].set_xticks(range(1, len(order) + 1), lbl, fontsize=6.5)
        ax[j].set(title=f"{met.upper()} across {n_splits} splits", ylabel=met.upper())
        if met == "auroc": ax[j].axhline(0.5, color="#c8c8c8", lw=1, zorder=0)
        style(ax[j])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c_, alpha=0.55) for c_ in GROUP_COLOR.values()]
    ax[0].legend(handles, ["v2 models", "v2 degree fix / ensemble", "v1 models", "RWR",
                           "baselines"], frameon=False, fontsize=8, ncol=5, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{F}/metric_boxplots.png", dpi=300); plt.close(fig)

    lines = [(main_v, "#257de0", "-", 2.4), (fix, "#6a4ce2", "-", 1.6),
             (ens, "#008a17", "-.", 1.8), ("RWR-GCN_hybrid", "#ee7fac", "-", 1.6),
             ("APPNP_structural+bio", "#00b894", "-", 1.4) if main_v != "APPNP_structural+bio"
             else ("GCN_structural+bio", "#00b894", "-", 1.4),
             ("RWR", "#f47230", "--", 2.2), ("RWR_degnorm", "#f2a600", "--", 1.6),
             ("random", "#9c9c9c", ":", 1.4)]
    Kgrid = np.arange(10, 1001, 10)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for m, col, ls, lw in lines:
        cur = []
        for sc, cm, tm in per:
            s = sc[m][cm]; yy = tm[cm]
            cur.append(np.cumsum(yy[np.argsort(-s, kind="stable")])[Kgrid - 1] / yy.sum())
        cur = np.array(cur); mu = cur.mean(0)
        ax.plot(Kgrid, mu, ls, color=col, lw=lw, label=m.replace("Ensemble_", "Ensemble "))
        if m in (main_v, "RWR"):
            ax.fill_between(Kgrid, mu - cur.std(0), mu + cur.std(0), color=col, alpha=0.12, lw=0)
    ax.set(xlabel="K (top-ranked candidates)", ylabel=f"Recall@K (mean over {n_splits} splits)",
           title="Held-out SLE genes recovered in the top K (bands: ± sd)")
    style(ax); ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout(); fig.savefig(f"{F}/recall_at_k.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))
    for j, (m, s) in enumerate(finals.items()):
        rho = d1[(d1.ranking == m)].spearman_rho_vs_degree.iloc[0]
        col = ["#ee7fac", "#257de0", "#6a4ce2", "#f47230"][j]
        ax[j].scatter(deg[c], s[c], s=3, alpha=0.25, color=col, lw=0)
        ax[j].set(xscale="log", yscale="log" if m == "RWR" else "linear", xlabel="degree (log)",
                  ylabel="score", title=f"{m}\nSpearman ρ vs degree = {rho:.2f}")
        ax[j].title.set_fontsize(8.5); style(ax[j])
    fig.suptitle("Final-ranking scores of non-seed candidates vs network degree", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{F}/score_vs_degree.png", dpi=300); plt.close(fig)
    print(f"\nfigures written to {F}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results", help="RWR (Member 2) results")
    p.add_argument("--v1", default="results/archive/v1_gcn")
    p.add_argument("--v2", default="results/archive/v2_exploratory")
    main(p.parse_args())
