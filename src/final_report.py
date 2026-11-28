"""Final tables, statistics and figures for Member 3 (after src/gcn_final.py final).

Usage (repo root):  python src/final_report.py
Writes results/final/{performance_comparison,ablation_results,statistical_tests,degree_bias}.csv
       results/final/figures/*.png
Reads RWR results (results/), v1 (results/archive/v1_gcn/) and v2 (results/archive/v2_exploratory/) read-only;
KEGG files are not read.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, shapiro, spearmanr, t as t_dist
from sklearn.metrics import roc_curve, precision_recall_curve
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, rwr, masks              # noqa: E402
from evaluation import evaluate, KS                                # noqa: E402
from gcn_final import safe                                         # noqa: E402

FINAL = "results/final"
METRICS = ["auroc", "auprc", "median_rank"] + [f"precision@{k}" for k in KS] + \
          [f"recall@{k}" for k in KS]
HITS = [f"hits@{k}" for k in KS]
MAIN = ["Random", "Degree centrality", "RWR (original)", "RWR (inner-selected)",
        "RWR_degnorm (original)", "RWR_degnorm (inner-selected)", "Standard GCN",
        "Hybrid RWR-GCN"]
COLOR = {"Hybrid RWR-GCN": "#257de0", "Standard GCN": "#6a4ce2", "RWR": "#f47230",
         "RWR_degnorm": "#00b894", "Degree centrality": "#f2a600", "Random": "#9c9c9c"}
MATCHED_MLP = {"GCN_structural": "MLP_structural", "GCN_structural+bio": "MLP_structural+bio",
               "RWR-GCN_hybrid": "MLP_hybrid", "GCN_hybrid+bio": "MLP_hybrid+bio",
               "RWR-GCN_hybrid_smoothed": "MLP_hybrid_smoothed"}


def style(ax):
    ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)


def ctest(d, n_train=238, n_test=60):
    """Nadeau & Bengio (2003) corrected resampled t-test + 95% CI of the mean difference."""
    J = len(d); v = np.var(d, ddof=1); f = 1 / J + n_test / n_train
    if v == 0: return np.nan, np.nan, (np.nan, np.nan)
    se = np.sqrt(f * v); t = d.mean() / se
    q = t_dist.ppf(0.975, J - 1)
    return t, 2 * t_dist.sf(abs(t), J - 1), (d.mean() - q * se, d.mean() + q * se)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj


def summarise(res, order):
    res = res.copy()
    for k in KS: res[f"hits@{k}"] = (res[f"recall@{k}"] * res.n_test).round().astype(int)
    cols = METRICS + HITS
    g = res.groupby("method")[cols]; mean, sd = g.mean().loc[order], g.std(ddof=1).loc[order]
    out = pd.DataFrame(index=pd.Index(order, name="method"))
    out["n_splits"] = res.groupby("method").split.nunique().loc[order]
    for c in cols:
        out[c] = [f"{m:.0f} ± {s:.0f}" if c == "median_rank" else f"{m:.1f} ± {s:.1f}"
                  if c.startswith("hits") else f"{m:.4f} ± {s:.4f}" for m, s in zip(mean[c], sd[c])]
    for c in cols: out[f"{c}_mean"], out[f"{c}_sd"] = mean[c], sd[c]
    return out, res


def main(a):
    R, P = a.results, a.processed
    F = f"{FINAL}/figures"; os.makedirs(F, exist_ok=True)
    sel = json.load(open(f"{FINAL}/selected.json"))
    std_cfg, hyb_cfg, comp_cfg = sel["standard"], sel["hybrid"], sel["hybrid_degree_comparator"]
    run = lambda m: pd.read_csv(f"{FINAL}/runs/{safe(m)}_experiment.csv")

    # ------------------------------------------------------------ assemble per-split results
    rr = pd.read_csv(f"{R}/rwr_restart_experiment.csv")
    best = {m: rr[rr.method == m].groupby("restart").auroc.mean().idxmax()
            for m in ("RWR", "RWR_degnorm")}
    pm = pd.read_csv(f"{FINAL}/rwr_protocol_matched.csv")
    v1 = pd.read_csv(f"{a.v1}/gcn_experiment.csv"); v2 = pd.read_csv(f"{a.v2}/gcn_v2_experiment.csv")
    parts = {
        "Random": rr[rr.method == "random"],
        "Degree centrality": rr[rr.method == "degree"],
        "RWR (original)": rr[(rr.method == "RWR") & (rr.restart == best["RWR"])],
        "RWR (inner-selected)": pm[pm.method == "RWR_inner"],
        "RWR_degnorm (original)": rr[(rr.method == "RWR_degnorm") &
                                     (rr.restart == best["RWR_degnorm"])],
        "RWR_degnorm (inner-selected)": pm[pm.method == "RWR_degnorm_inner"],
        "Standard GCN": run(std_cfg).query("method == @std_cfg"),
        "Hybrid RWR-GCN": run(hyb_cfg).query("method == @hyb_cfg"),
    }
    res = pd.concat([d.assign(method=k) for k, d in parts.items()], ignore_index=True)
    assert (res.groupby("method").split.nunique() == 10).all()
    assert (res.n_candidates == 17287).all() and (res.n_test == 60).all()
    perf, res = summarise(res, MAIN)
    perf.insert(0, "role", ["supporting baseline"] * 2 + ["primary (classical)",
                "primary (classical, protocol-matched)", "supporting baseline",
                "supporting baseline (protocol-matched)", "primary (GCN)", "primary (GCN)"])
    perf.insert(1, "configuration", ["", "", f"restart {best['RWR']} (chosen on outer test by "
                "Member 2)", "restart chosen per split on inner validation",
                f"restart {best['RWR_degnorm']} (outer-selected)", "inner-selected restart",
                std_cfg, hyb_cfg])
    perf.to_csv(f"{FINAL}/performance_comparison.csv")
    print("MAIN RESULTS (mean ± SD over 10 splits)")
    print(perf[["auroc", "auprc", "median_rank", "hits@50", "hits@100", "hits@200",
                "hits@500"]].to_string())

    # ------------------------------------------------------------ ablations
    def inner_of(m, src):
        if src == "final":
            L = json.load(open(f"{FINAL}/runs/{safe(m)}.json"))["splits"]
            return np.mean([np.mean(x["inner_val_auprc_per_bag"][1:]) for x in L])
        f = f"{a.v1}/gcn_run_config.json" if src == "v1" else f"{a.v2}/gcn_v2_run_config.json"
        rt = pd.DataFrame(json.load(open(f))["per_split_runtime"])
        rt = rt[rt.method == m]
        return np.mean([np.mean(x[1:]) for x in rt.inner_val_auprc_per_bag]) if len(rt) else np.nan

    ab = []
    v2cfg = json.load(open(f"{a.v2}/gcn_v2_run_config.json"))
    spec = [  # (name, source df, method in df, conv, features, inner source)
        ("MLP_structural", v1, "MLP_structural", "none (MLP)", "structural", "v1"),
        ("GCN_structural", v1, "GCN_structural", "GCN", "structural", "v1"),
        ("MLP_hybrid", v1, "MLP_hybrid", "none (MLP)", "structural + seed (raw frac)", "v1"),
        ("RWR-GCN_hybrid", v1, "RWR-GCN_hybrid", "GCN", "structural + seed (raw frac)", "v1"),
        ("MLP_hybrid_smoothed", run("MLP_hybrid_smoothed"), "MLP_hybrid_smoothed",
         "none (MLP)", "structural + seed (smoothed frac)", "final"),
        ("RWR-GCN_hybrid_smoothed", run("RWR-GCN_hybrid_smoothed"), "RWR-GCN_hybrid_smoothed",
         "GCN", "structural + seed (smoothed frac)", "final"),
        ("MLP_structural+bio", v2, "MLP_structural+bio", "none (MLP)", "structural + HPA + Node2Vec", "v2"),
        ("GCN_structural+bio", v2, "GCN_structural+bio", "GCN", "structural + HPA + Node2Vec", "v2"),
        ("APPNP_structural+bio", v2, "APPNP_structural+bio", "APPNP", "structural + HPA + Node2Vec", "v2"),
        ("MLP_hybrid+bio", v2, "MLP_hybrid+bio", "none (MLP)", "hybrid (smoothed) + HPA + Node2Vec", "v2"),
        ("GCN_hybrid+bio", v2, "GCN_hybrid+bio", "GCN", "hybrid (smoothed) + HPA + Node2Vec", "v2"),
        ("APPNP_hybrid+bio", v2, "APPNP_hybrid+bio", "APPNP", "hybrid (smoothed) + HPA + Node2Vec", "v2"),
    ]
    if comp_cfg == "GCN_hybrid+bio_rawfrac":
        spec.append((comp_cfg, run(comp_cfg), comp_cfg, "GCN", "hybrid (raw frac) + HPA + Node2Vec",
                     "final"))
    for m in dict.fromkeys([std_cfg, hyb_cfg, comp_cfg]):
        spec.append((f"{m}+degpenalty", run(m), f"{m}+degpenalty", "GCN",
                     "as " + m + "; score·(1−exp(−deg/c)) / min-degree rule chosen on inner recall@100",
                     None))
    spec += [(f"{v2cfg['main']}+degfix", v2, f"{v2cfg['main']}+degfix", "none (MLP)", "v2 degree fix", None),
             (v2cfg["ensemble"], v2, v2cfg["ensemble"], "rank average", "RWR + RWR_degnorm + MLP_hybrid+bio", None)]
    rows = []
    for name, df, meth, conv, feats, src in spec:
        d = df[df.method == meth].copy(); d["method"] = name; rows.append(d)
    abl_res = pd.concat(rows, ignore_index=True)
    order = [s[0] for s in spec]
    abl, abl_res = summarise(abl_res, order)
    abl.insert(0, "propagation", [s[3] for s in spec])
    abl.insert(1, "features", [s[4] for s in spec])
    abl.insert(2, "mean_inner_val_auprc", [inner_of(s[2], s[5]) if s[5] else np.nan for s in spec])
    abl.insert(3, "status", ["selected: standard GCN" if m == std_cfg else
                             "selected: hybrid RWR-GCN" if m == hyb_cfg else
                             "best cross-architecture inner AUPRC (v2); control, not eligible"
                             if m == v2cfg["main"] else "ablation / exploratory" for m in order])
    abl.to_csv(f"{FINAL}/ablation_results.csv")
    print("\nABLATIONS (exploratory)")
    print(abl[["mean_inner_val_auprc", "auroc", "auprc", "median_rank", "hits@100",
               "hits@500"]].to_string())

    # ------------------------------------------------------------ statistics
    allres = pd.concat([res, abl_res], ignore_index=True)
    piv = {m: allres.pivot_table(index="split", columns="method", values=m)
           for m in ("auroc", "auprc")}
    prim = [("Standard GCN", "RWR (inner-selected)"), ("Hybrid RWR-GCN", "RWR (inner-selected)"),
            ("Hybrid RWR-GCN", "RWR_degnorm (inner-selected)"), ("Hybrid RWR-GCN", "Standard GCN")]
    if std_cfg in MATCHED_MLP: prim.append(("Standard GCN", MATCHED_MLP[std_cfg]))
    if hyb_cfg in MATCHED_MLP: prim.append(("Hybrid RWR-GCN", MATCHED_MLP[hyb_cfg]))
    sec = [("Standard GCN", "RWR (original)"), ("Hybrid RWR-GCN", "RWR (original)"),
           ("Hybrid RWR-GCN", "RWR_degnorm (original)"), ("Standard GCN", "Degree centrality"),
           ("Hybrid RWR-GCN", "Degree centrality"), (f"{hyb_cfg}+degpenalty", hyb_cfg),
           (f"{std_cfg}+degpenalty", std_cfg)]
    if comp_cfg in piv["auroc"]: sec.append((hyb_cfg, comp_cfg) if CONFIGS_ORDER(hyb_cfg) >
                                            CONFIGS_ORDER(comp_cfg) else (comp_cfg, hyb_cfg))
    tests = []
    for fam, pairs in (("primary", prim), ("secondary (unadjusted)", sec)):
        for x, y in pairs:
            for met in ("auroc", "auprc"):
                d = (piv[met][x] - piv[met][y]).values
                t, p, ci = ctest(d)
                w = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
                tests.append(dict(family=fam, comparison=f"{x} vs {y}",
                                  metric="AUROC" if met == "auroc" else "AP (AUPRC)",
                                  mean_x=piv[met][x].mean(), mean_y=piv[met][y].mean(),
                                  mean_diff=d.mean(), ci95_low=ci[0], ci95_high=ci[1],
                                  cohens_dz=d.mean() / d.std(ddof=1) if d.std(ddof=1) else np.nan,
                                  wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                                  ties=int((d == 0).sum()), corrected_t=t, p_corrected_t=p,
                                  shapiro_p_of_diffs=shapiro(d).pvalue, wilcoxon_p=w))
    tests = pd.DataFrame(tests)
    pi = tests.family == "primary"
    tests["p_holm"] = np.nan; tests.loc[pi, "p_holm"] = holm(tests.loc[pi, "p_corrected_t"])
    tests["significant_holm_0.05"] = tests.p_holm < 0.05
    tests.to_csv(f"{FINAL}/statistical_tests.csv", index=False)
    print("\nPAIRED TESTS (Nadeau-Bengio corrected t; Holm over the primary family)")
    print(tests[["family", "comparison", "metric", "mean_diff", "ci95_low", "ci95_high", "wins",
                 "p_corrected_t", "p_holm", "shapiro_p_of_diffs"]].round(4).to_string(index=False))

    # ------------------------------------------------------------ per-split scores for figures
    ids, idx, A = load_network(f"{P}/high_confidence_ppi.csv")
    W = transition(A); n = len(ids)
    deg = np.asarray((A > 0).sum(axis=0)).ravel().astype(float)
    dn = np.sqrt(np.maximum(np.asarray(A.sum(axis=0)).ravel(), 1e-12))
    Rs, Rh = np.load(f"{FINAL}/runs/{safe(std_cfg)}.npz"), np.load(f"{FINAL}/runs/{safe(hyb_cfg)}.npz")
    Rc = np.load(f"{FINAL}/runs/{safe(comp_cfg)}.npz")
    sel_r = pm.set_index(["method", "split"]).restart
    per = []
    for i in range(10):
        sd_ = pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"]
        td_ = pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"]
        sm, tm = masks(n, idx, sd_, td_)
        sc = {"Standard GCN": Rs[f"scores_{i}"], "Hybrid RWR-GCN": Rh[f"scores_{i}"],
              "Standard GCN + degree penalty": Rs[f"adjusted_{i}"],
              "Hybrid RWR-GCN + degree penalty": Rh[f"adjusted_{i}"], "comparator": Rc[f"scores_{i}"],
              "RWR": rwr(W, np.where(sm)[0], sel_r[("RWR_inner", i)]),
              "RWR_degnorm": rwr(W, np.where(sm)[0], sel_r[("RWR_degnorm_inner", i)]) / dn,
              "Degree centrality": deg, "Random": np.random.default_rng(i).random(n)}
        per.append((sc, ~sm, tm))
    # sanity: recomputed scores reproduce the table
    for m, key in (("RWR", "RWR (inner-selected)"), ("Hybrid RWR-GCN", "Hybrid RWR-GCN")):
        e = evaluate(per[0][0][m], per[0][1], per[0][2])
        assert np.isclose(e["auroc"], res[(res.method == key) & (res.split == 0)].auroc.iloc[0])

    # ------------------------------------------------------------ degree bias
    raw_name = "RWR-GCN_hybrid" if comp_cfg == "RWR-GCN_hybrid" or hyb_cfg == "RWR-GCN_hybrid" \
        else "GCN_hybrid+bio_rawfrac"
    labels = {"Standard GCN": f"Standard GCN ({std_cfg})",
              "Standard GCN + degree penalty": "Standard GCN + degree penalty (sensitivity)",
              "Hybrid RWR-GCN": f"Hybrid RWR-GCN ({hyb_cfg})",
              "comparator": f"Hybrid comparator ({comp_cfg})",
              "Hybrid RWR-GCN + degree penalty": "Hybrid RWR-GCN + degree penalty (sensitivity)",
              "RWR": "RWR (inner-selected)"}
    db = []
    for key, lab in labels.items():
        r = {"ranking": lab, "seed_fraction": ("raw" if (key == "comparator" and comp_cfg == raw_name)
             or (key.startswith("Hybrid") and hyb_cfg == raw_name) else "smoothed (inner-selected)"
             if "Hybrid" in key or key == "comparator" else "n/a")}
        mets = [evaluate(sc[key], cm, tm) for sc, cm, tm in per]
        for k in ("auroc", "auprc", "recall@50", "recall@100", "recall@200", "recall@500"):
            v = [m_[k] for m_ in mets]; r[f"{k}_mean"], r[f"{k}_sd"] = np.mean(v), np.std(v, ddof=1)
        t30, t100, rho = [], [], []
        for sc, cm, _ in per:
            o = np.argsort(-sc[key][cm], kind="stable"); dg = deg[cm][o]
            t30.append((dg[:30] == 1).sum()); t100.append((dg[:100] == 1).sum())
            rho.append(spearmanr(sc[key][cm], deg[cm])[0])
        r.update(split_mean_degree1_top30=np.mean(t30), split_mean_degree1_top100=np.mean(t100),
                 split_mean_spearman_vs_degree=np.mean(rho))
        db.append(r)
    lab298 = set(pd.read_csv(f"{P}/labelled_genes.csv")["#string_protein_id"])
    cand = ~np.isin(ids, list(lab298))
    finals = {f"FINAL Standard GCN ({std_cfg})": f"{FINAL}/gcn_rankings.csv",
              "FINAL Standard GCN + degree penalty": f"{FINAL}/sensitivity/gcn_rankings_degree_adjusted.csv",
              f"FINAL Hybrid RWR-GCN ({hyb_cfg})": f"{FINAL}/hybrid_gcn_rankings.csv",
              f"FINAL Hybrid comparator ({comp_cfg})": f"{FINAL}/sensitivity/hybrid_gcn_comparator_rankings.csv",
              "FINAL Hybrid RWR-GCN + degree penalty": f"{FINAL}/sensitivity/hybrid_gcn_rankings_degree_adjusted.csv",
              "FINAL RWR (Member 2)": f"{R}/rwr_rankings.csv"}
    for lab, f in finals.items():
        rk = pd.read_csv(f).sort_values("rank")
        db.append({"ranking": lab, "final_degree1_top30": int((rk.degree.head(30) == 1).sum()),
                   "final_degree1_top100": int((rk.degree.head(100) == 1).sum()),
                   "final_median_degree_top100": rk.degree.head(100).median()})
    db = pd.DataFrame(db); db.to_csv(f"{FINAL}/degree_bias.csv", index=False)
    print("\nDEGREE BIAS")
    print(db.round(4).to_string(index=False))

    # ------------------------------------------------------------ figures
    main3 = [("RWR", "RWR (restart inner-selected)", "--"), ("Standard GCN", "Standard GCN", "-"),
             ("Hybrid RWR-GCN", "Hybrid RWR-GCN", "-")]
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for m, lab, ls in main3:
        tpr = [np.interp(grid, *roc_curve(tm[cm], sc[m][cm])[:2]) for sc, cm, tm in per]
        auc = res[res.method == ("RWR (inner-selected)" if m == "RWR" else m)].auroc
        ax.plot(grid, np.mean(tpr, 0), ls, color=COLOR[m], lw=2.2,
                label=f"{lab} (AUROC {auc.mean():.3f} ± {auc.std():.3f})")
    ax.plot([0, 1], [0, 1], color="#c8c8c8", lw=1, label="Random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC, mean over 10 splits")
    style(ax); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{F}/roc_curves.png", dpi=300); plt.close(fig)

    rgrid = np.linspace(1 / 60, 1, 100)      # first achievable recall is 1/60
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for m, lab, ls in main3:
        prs = []
        for sc, cm, tm in per:
            pr, rc, _ = precision_recall_curve(tm[cm], sc[m][cm])
            prs.append(np.interp(rgrid, rc[::-1], pr[::-1]))
        ap = res[res.method == ("RWR (inner-selected)" if m == "RWR" else m)].auprc
        ax.plot(rgrid, np.mean(prs, 0), ls, color=COLOR[m], lw=2.2,
                label=f"{lab} (AP {ap.mean():.4f} ± {ap.std():.4f})")
    ax.axhline(60 / 17287, color="#c8c8c8", lw=1, label="Random (60 / 17,287)")
    ax.set(xlabel="Recall", ylabel="Precision (log scale)", yscale="log",
           title="Precision-recall, mean over 10 splits")
    style(ax); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{F}/pr_curves.png", dpi=300); plt.close(fig)

    Kg = np.arange(10, 1001, 10)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for m, ls, lw in (("Hybrid RWR-GCN", "-", 2.4), ("Standard GCN", "-", 2.2), ("RWR", "--", 2.2),
                      ("RWR_degnorm", "--", 1.6), ("Degree centrality", ":", 1.6), ("Random", ":", 1.4)):
        cur = np.array([np.cumsum(tm[cm][np.argsort(-sc[m][cm], kind="stable")])[Kg - 1] / 60
                        for sc, cm, tm in per])
        mu = cur.mean(0)
        ax.plot(Kg, mu, ls, color=COLOR[m], lw=lw,
                label={"RWR": "RWR (inner-selected)", "RWR_degnorm": "RWR_degnorm (inner-selected)"}.get(m, m))
        if m in ("Hybrid RWR-GCN", "RWR"):
            ax.fill_between(Kg, mu - cur.std(0, ddof=1), mu + cur.std(0, ddof=1), color=COLOR[m],
                            alpha=0.12, lw=0)
    ax.set(xlabel="K (top-ranked candidates)", ylabel="Recall@K (mean over 10 splits)",
           title="Held-out SLE genes recovered in the top K (bands: ± SD)")
    style(ax); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{F}/recall_at_k.png", dpi=300); plt.close(fig)

    show = ["Random", "Degree centrality", "RWR (inner-selected)", "RWR_degnorm (inner-selected)",
            "Standard GCN", "Hybrid RWR-GCN"]
    cmap = {s: COLOR.get(s.split(" (")[0], "#555") for s in show}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j, (met, lab) in enumerate((("auroc", "AUROC"), ("auprc", "AP (AUPRC)"))):
        for k, m in enumerate(show):
            v = res[res.method == m][met].values
            ax[j].scatter(np.full(10, k) + np.random.default_rng(k).uniform(-.12, .12, 10), v,
                          s=12, color=cmap[m], alpha=0.45, lw=0)
            ax[j].errorbar(k, v.mean(), yerr=v.std(ddof=1), fmt="o", color=cmap[m], ms=7,
                           capsize=4, lw=1.8)
        short = {"Random": "Random", "Degree centrality": "Degree", "RWR (inner-selected)": "RWR",
                 "RWR_degnorm (inner-selected)": "RWR\ndegnorm", "Standard GCN": "Standard\nGCN",
                 "Hybrid RWR-GCN": "Hybrid\nRWR-GCN"}
        ax[j].set_xticks(range(len(show)), [short[s] for s in show], fontsize=8.5)
        ax[j].set(ylabel=lab, title=f"{lab}: mean ± SD over 10 splits (dots = splits)")
        if met == "auroc": ax[j].axhline(0.5, color="#c8c8c8", lw=1, zorder=0)
        style(ax[j])
    fig.text(0.5, 0.005, "RWR / RWR_degnorm: restart chosen on inner validation", ha="center",
             fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{F}/auroc_ap_mean_sd.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(10, 6.6))
    for r_, (lab, m) in enumerate((("Standard GCN", std_cfg), ("Hybrid RWR-GCN", hyb_cfg))):
        h = pd.DataFrame(json.load(open(f"{FINAL}/runs/{safe(m)}.json"))["hist_split0"])
        ax[r_, 0].plot(h.epoch, h.train_loss, color=COLOR[lab], lw=2, label="training")
        ax[r_, 0].plot(h.epoch, h.val_loss, "--", color="#444", lw=1.6, label="inner validation")
        ax[r_, 0].set(title=f"{lab}: loss", xlabel="epoch", ylabel="class-balanced BCE loss")
        ax[r_, 0].legend(frameon=False, fontsize=8)
        ax[r_, 1].plot(h.epoch, h.val_auprc, color=COLOR[lab], lw=2)
        be = h.val_auprc[h.epoch >= 10].idxmax()
        ax[r_, 1].axvline(h.epoch[be], color="#9c9c9c", ls="--", lw=1)
        ax[r_, 1].set(title=f"{lab}: inner-val. AP (checkpoint ep. {h.epoch[be]})",
                      xlabel="epoch", ylabel="AP")
        for x in ax[r_]: style(x)
    fig.suptitle("Training curves, split 0, bag 0 (selected configuration)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{F}/training_curves.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for j, (lab, f) in enumerate(((f"Standard GCN", f"{FINAL}/gcn_scores.csv"),
                                  (f"Hybrid RWR-GCN", f"{FINAL}/hybrid_gcn_scores.csv"))):
        s = pd.read_csv(f); s = s[~s.is_seed]
        ax[j].scatter(s.degree, s.score, s=3, alpha=0.25, color=COLOR[lab], lw=0)
        ax[j].set(xscale="log", xlabel="degree (log)", ylabel="final score",
                  title=f"{lab}: Spearman ρ vs degree = {spearmanr(s.score, s.degree)[0]:.2f}")
        style(ax[j])
    fd = db[db.ranking.str.startswith("FINAL")].copy()
    fd["short"] = fd.ranking.str.replace("FINAL ", "").str.replace(" + degree penalty", "\n+ penalty") \
        .str.replace(" (", "\n(")
    yy = np.arange(len(fd))
    ax[2].barh(yy + 0.2, fd.final_degree1_top30, 0.38, color="#257de0", label="top 30")
    ax[2].barh(yy - 0.2, fd.final_degree1_top100, 0.38, color="#9ec5f0", label="top 100")
    for y_, a30, a100 in zip(yy, fd.final_degree1_top30, fd.final_degree1_top100):
        ax[2].text(a30 + 0.3, y_ + 0.2, int(a30), va="center", fontsize=7)
        ax[2].text(a100 + 0.3, y_ - 0.2, int(a100), va="center", fontsize=7)
    ax[2].set_yticks(yy, fd.short, fontsize=6.5); ax[2].invert_yaxis()
    ax[2].set(xlabel="degree-1 proteins among top candidates", title="Final rankings: degree-1 count")
    ax[2].legend(frameon=False, fontsize=8); style(ax[2])
    fig.tight_layout(); fig.savefig(f"{F}/degree_diagnostics.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
    pc = {"GCN": "#257de0", "none (MLP)": "#9c9c9c", "APPNP": "#00b894", "rank average": "#f47230"}
    for j, (met, lab) in enumerate((("auroc", "AUROC"), ("auprc", "AP (AUPRC)"))):
        for k, m in enumerate(order):
            v = abl_res[abl_res.method == m][met]
            ax[j].errorbar(v.mean(), k, xerr=v.std(ddof=1), fmt="o", capsize=3, ms=6, lw=1.4,
                           color=pc[abl.loc[m, "propagation"]],
                           mfc="white" if "selected" not in abl.loc[m, "status"] else None)
        ax[j].set_yticks(range(len(order)), order if j == 0 else [""] * len(order), fontsize=7.5)
        ax[j].invert_yaxis(); ax[j].set(xlabel=f"{lab} (mean ± SD, 10 splits)", title=lab)
        style(ax[j])
    hs = [plt.Line2D([], [], marker="o", ls="", color=c) for c in pc.values()]
    fig.legend(hs, list(pc), frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.suptitle("Supporting ablations (filled = selected primary GCNs; exploratory otherwise)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{F}/ablation_comparison.png", dpi=300); plt.close(fig)

    for lab, f in (("STANDARD GCN", f"{FINAL}/gcn_rankings.csv"),
                   ("HYBRID RWR-GCN", f"{FINAL}/hybrid_gcn_rankings.csv")):
        print(f"\nTOP 20 — {lab}")
        print(pd.read_csv(f).head(20)[["rank", "gene", "protein_id", "score", "degree"]]
              .to_string(index=False))
    print(f"\nfigures written to {F}/")


def CONFIGS_ORDER(m):
    from gcn_final import CONFIGS
    return CONFIGS[m]["order"] or 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results", help="RWR (Member 2) results")
    p.add_argument("--v1", default="results/archive/v1_gcn", help="v1 GCN outputs (historical)")
    p.add_argument("--v2", default="results/archive/v2_exploratory", help="v2 outputs (exploratory)")
    main(p.parse_args())
