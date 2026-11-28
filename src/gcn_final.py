"""Final GCN consolidation (Member 3): within-GCN selection, protocol-matched RWR, final models.

Primary methods: RWR (Member 2), standard GCN, hybrid RWR-GCN. MLP / APPNP / HPA / Node2Vec /
degree penalty / ensemble remain ablations. The selection protocol is frozen in
results/final/selection_protocol.md. Nothing in results/ outside results/final/ is modified.

Reuses src/gcn.py and src/gcn_v2.py unchanged (training loop, features, inner splits, PU loss,
bagging). Two documented runtime adjustments, local to this script:
  * configurations are registered in gcn_v2.VARIANTS and the smoothing grid is set per
    configuration ("raw" = only (0,0); "select" = gcn_v2.SMOOTH_GRID);
  * for (a,b) = (0,0) the seed fraction is taken exactly as gcn.seed_features computes it
    (cnt / max(deg,1)), so raw-fraction runs reproduce v1 bit-for-bit instead of via
    expm1(log1p(cnt)).

Usage (repo root), in this order:
  python src/gcn_final.py run --configs RWR-GCN_hybrid_smoothed     # targeted experiment (H2)
  python src/gcn_final.py select                                     # frozen 1-SE rule, inner AUPRC only
  python src/gcn_final.py rwr                                        # protocol-matched RWR
  python src/gcn_final.py run --configs <selected standard> <selected hybrid> [<comparator>]
  python src/gcn_final.py final                                      # per-split exports + final models
  python src/gcn_final.py predict --model results/final/gcn_model.pt --out scores.csv
Then: python src/final_report.py ; python src/gcn_final_checks.py
"""
import argparse, json, os, platform, sys, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, rwr, masks                     # noqa: E402
from evaluation import evaluate                                           # noqa: E402
import gcn, gcn_v2                                                        # noqa: E402
from gcn import SeedSet, RWR_COLS, set_seed, gene_names, STRUCT, SEEDF   # noqa: E402

FINAL = "results/final"
CONFIGS = {   # complexity increases down each family
    "GCN_structural":          dict(family="standard", order=1, feats="structural", bio=False,
                                    smoothing=None, logs="v1"),
    "GCN_structural+bio":      dict(family="standard", order=2, feats="structural", bio=True,
                                    smoothing=None, logs="v2"),
    "RWR-GCN_hybrid":          dict(family="hybrid", order=1, feats="hybrid", bio=False,
                                    smoothing="raw", logs="v1"),
    "RWR-GCN_hybrid_smoothed": dict(family="hybrid", order=2, feats="hybrid", bio=False,
                                    smoothing="select", logs="final"),
    "GCN_hybrid+bio":          dict(family="hybrid", order=3, feats="hybrid", bio=True,
                                    smoothing="select", logs="v2"),
    "GCN_hybrid+bio_rawfrac":  dict(family="hybrid", order=None, feats="hybrid", bio=True,
                                    smoothing="raw", logs="final"),   # degree comparator only
    # feature-matched control for RWR-GCN_hybrid_smoothed (not selectable)
    "MLP_hybrid_smoothed":     dict(family="control", order=None, feats="hybrid", bio=False,
                                    smoothing="select", logs="final", model="mlp"),
}
ORIG_SMOOTH = list(gcn_v2.SMOOTH_GRID)
_orig_smooth_frac = gcn_v2.smooth_frac


def _smooth_frac(sf, deg, ab):
    if ab is not None and tuple(float(v) for v in ab) == (0.0, 0.0):
        return sf[:, 0].copy()                       # exactly gcn.seed_features' raw fraction
    return _orig_smooth_frac(sf, deg, ab)


gcn_v2.smooth_frac = _smooth_frac


def safe(name): return name.replace("+", "_plus_")


# ----------------------------------------------------------------------------- set-up
def setup(a):
    if a.threads: torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available())
                       else ("cpu" if a.device == "auto" else a.device))
    set_seed(a.seed)
    ids, idx, A = load_network(f"{a.processed}/high_confidence_ppi.csv")
    n = len(ids); W = transition(A)
    Ab = (A > 0).astype(float).tocsr()
    deg = np.asarray(Ab.sum(axis=0)).ravel()
    deg_w = np.asarray(A.sum(axis=0)).ravel()
    Xs = gcn.structural_features(ids, A, f"{a.results}/gcn_structural_features.csv", seed=a.seed)
    Xbio, bio_names = gcn_v2.load_bio(f"{a.m3}/bio_features.csv", f"{a.m3}/node2vec.npy", ids)
    import warnings; warnings.filterwarnings("ignore", message=".*[Ss]parse.*")
    C = A.tocoo()
    adj = torch.sparse_coo_tensor(np.vstack([C.row, C.col]), C.data.astype(np.float32),
                                  (n, n)).coalesce().to_sparse_csr().to(dev)
    base = dict(Ab=Ab, deg=deg, W=W, Xs_t=gcn.transform_structural(Xs), adj=adj, dev=dev)
    return dict(ids=ids, idx=idx, A=A, n=n, W=W, deg=deg, deg_w=deg_w, base=base, Xbio=Xbio,
                bio_names=bio_names, dev=dev)


def ctx_for(E, name):
    c = CONFIGS[name]
    if c["bio"]:
        return dict(E["base"], Xbio=E["Xbio"], bio_names=E["bio_names"])
    return dict(E["base"], Xbio=np.zeros((E["n"], 0)), bio_names=[])


def fit(E, name, S, a, keep=False):
    c = CONFIGS[name]
    gcn_v2.VARIANTS[name] = (c.get("model", "gcn"), c["feats"])
    gcn_v2.SMOOTH_GRID = [(0.0, 0.0)] if c["smoothing"] == "raw" else ORIG_SMOOTH
    try:
        return gcn_v2.fit_variant(name, S, ctx_for(E, name), a, keep_models=keep)
    finally:
        gcn_v2.SMOOTH_GRID = ORIG_SMOOTH


def split_masks(E, a, i):
    P = a.processed
    seeds = pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"]
    tests = pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"]
    s, t = masks(E["n"], E["idx"], seeds, tests)
    assert s.sum() == 238 and t.sum() == 60 and not (s & t).any() and (~s).sum() == 17287
    return s, t


def inner_splits(seed_mask, base_seed, a):
    """Same inner validation seeds as gcn.SeedSet (same RNG calls), without building features."""
    seeds = np.where(seed_mask)[0]; out = []
    for b in range(a.bagging):
        rng = np.random.default_rng(base_seed + 1000 * b)
        vpos = rng.choice(seeds, max(1, int(round(a.val_frac * len(seeds)))), replace=False)
        inner = seed_mask.copy(); inner[vpos] = False
        out.append((inner, vpos))
    return out


# ----------------------------------------------------------------------------- run
def cmd_run(a):
    E = setup(a); n, deg = E["n"], E["deg"]
    os.makedirs(f"{FINAL}/runs", exist_ok=True)
    for name in a.configs: assert name in CONFIGS, name
    store = {m: dict(scores={}, inner={}, adjusted={}) for m in a.configs}
    logs = {m: [] for m in a.configs}; rows = {m: [] for m in a.configs}; hist = {}
    t0 = time.time()
    for i in range(a.n_splits):
        ts = time.time()
        s_mask, t_mask = split_masks(E, a, i)
        S = SeedSet(s_mask, E["base"], a, a.seed + i)
        msg = []
        for m in a.configs:
            tm = time.time()
            sc, inner, log = fit(E, m, S, a)
            assert np.isfinite(sc).all() and len(sc) == n
            for s_, B in inner:                       # inner validation drawn from outer seeds only
                assert s_mask[B["vpos"]].all() and s_mask[B["inner_pos"]].all()
                assert not t_mask[B["vpos"]].any() and not t_mask[B["inner_pos"]].any()
            rule, rtab = gcn_v2.choose_rule(inner, deg, n)
            adj_sc = gcn_v2.apply_rule(sc, deg, rule)
            store[m]["scores"][i], store[m]["adjusted"][i] = sc, adj_sc
            store[m]["inner"][i] = np.stack([s_ for s_, _ in inner]).astype(np.float32)
            rows[m].append({"split": i, "method": m, "restart": np.nan,
                            **evaluate(sc, ~s_mask, t_mask)})
            rows[m].append({"split": i, "method": f"{m}+degpenalty", "restart": np.nan,
                            **evaluate(adj_sc, ~s_mask, t_mask)})
            logs[m].append(dict(split=i, seconds=round(time.time() - tm, 1),
                                inner_val_auprc_per_bag=log["inner_val_auprc"],
                                epochs_per_bag=log["epochs"], selected=log["selected"],
                                grid=log["grid"], degree_rule=gcn_v2.rule_name(rule),
                                degree_rule_table=rtab))
            if i == 0: hist[m] = log["hist"]
            msg.append(f"{m}: inner {np.mean(log['inner_val_auprc'][1:]):.4f}")
        print(f"split {i}: {' | '.join(msg)} ({time.time() - ts:.0f}s, "
              f"elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
    for m in a.configs:
        np.savez_compressed(f"{FINAL}/runs/{safe(m)}.npz", protein_id=E["ids"],
                            **{f"scores_{i}": v for i, v in store[m]["scores"].items()},
                            **{f"adjusted_{i}": v for i, v in store[m]["adjusted"].items()},
                            **{f"inner_{i}": v for i, v in store[m]["inner"].items()})
        pd.DataFrame(rows[m])[RWR_COLS].to_csv(f"{FINAL}/runs/{safe(m)}_experiment.csv",
                                              index=False)
        json.dump(dict(config=m, spec=CONFIGS[m], args=vars(a), splits=logs[m], hist_split0=hist[m],
                       smoothing_grid=ORIG_SMOOTH if CONFIGS[m]["smoothing"] == "select" else
                       [(0.0, 0.0)] if CONFIGS[m]["smoothing"] == "raw" else None),
                  open(f"{FINAL}/runs/{safe(m)}.json", "w"), indent=1,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


# ----------------------------------------------------------------------------- select
def inner_scores(name, a):
    """Per-split mean inner-validation AUPRC over bags >= 1 (bag 0 chose the hyperparameters)."""
    src = CONFIGS[name]["logs"]
    f = f"{FINAL}/runs/{safe(name)}.json"
    if src == "final":                  # v1/v2 candidates always use their historical logs
        if not os.path.exists(f): return None
        L = json.load(open(f))["splits"]
        return np.array([np.mean(x["inner_val_auprc_per_bag"][1:]) for x in L]), "results/final/runs"
    path = f"{a.v1}/gcn_run_config.json" if src == "v1" else f"{a.v2}/gcn_v2_run_config.json"
    rt = pd.DataFrame(json.load(open(path))["per_split_runtime"])
    rt = rt[rt.method == name].sort_values("split")
    return np.array([np.mean(x[1:]) for x in rt.inner_val_auprc_per_bag]), path


def cmd_select(a):
    # reads ONLY inner-validation logs; no outer-test metric, no KEGG file is opened here
    J, n_te, n_tr = 10, 60, 238
    rows, chosen = [], {}
    for fam in ("standard", "hybrid"):
        cands = sorted([m for m, c in CONFIGS.items() if c["family"] == fam and c["order"]],
                       key=lambda m: CONFIGS[m]["order"])
        sc = {}
        for m in cands:
            r = inner_scores(m, a)
            if r is None: sys.exit(f"missing inner-validation log for {m}: run "
                                   f"`python src/gcn_final.py run --configs {m}` first")
            assert len(r[0]) == J, m
            sc[m] = r
        best = max(cands, key=lambda m: sc[m][0].mean())
        sel = None
        for m in cands:                               # simplest first
            d = sc[best][0] - sc[m][0]
            se = np.sqrt((1 / J + n_te / n_tr) * np.var(d, ddof=1)) if m != best else 0.0
            ok = d.mean() <= se
            if ok and sel is None: sel = m
            rows.append(dict(family=fam, candidate=m, complexity_order=CONFIGS[m]["order"],
                             mean_inner_val_auprc=sc[m][0].mean(),
                             sd_over_splits=sc[m][0].std(ddof=1), best_in_family=m == best,
                             mean_diff_to_best=d.mean(), corrected_se_of_diff=se,
                             within_1se=ok, log_source=sc[m][1],
                             **{f"split_{i}": v for i, v in enumerate(sc[m][0])}))
        for r in rows:
            if r["family"] == fam: r["selected"] = r["candidate"] == sel
        chosen[fam] = sel
    df = pd.DataFrame(rows)
    df.to_csv(f"{FINAL}/model_selection.csv", index=False)
    print(df[["family", "candidate", "mean_inner_val_auprc", "mean_diff_to_best",
              "corrected_se_of_diff", "within_1se", "selected"]].round(4).to_string(index=False))
    h = chosen["hybrid"]
    comparator = "RWR-GCN_hybrid_smoothed" if h == "RWR-GCN_hybrid" else \
        "RWR-GCN_hybrid" if h == "RWR-GCN_hybrid_smoothed" else "GCN_hybrid+bio_rawfrac"
    out = dict(standard=chosen["standard"], hybrid=h, hybrid_degree_comparator=comparator,
               rule="simplest candidate within one Nadeau-Bengio-corrected SE of the best mean "
                    "inner-validation AUPRC (bags 1-4)", protocol="results/final/selection_protocol.md")
    json.dump(out, open(f"{FINAL}/selected.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- RWR
def cmd_rwr(a):
    """Protocol-matched RWR: restart chosen per outer split by mean inner-validation AUROC."""
    E = setup(a); n, W, deg_w = E["n"], E["W"], E["deg_w"]
    orig = pd.read_csv(f"{a.results}/rwr_restart_experiment.csv")
    restarts = sorted(orig.restart.dropna().unique())
    dn = np.sqrt(np.maximum(deg_w, 1e-12))
    rows, sel_rows = [], []
    for i in range(a.n_splits):
        s_mask, t_mask = split_masks(E, a, i)
        inn = inner_splits(s_mask, a.seed + i, a)
        auc = {(m, r): [] for m in ("RWR", "RWR_degnorm") for r in restarts}
        for inner, vpos in inn:
            cand = ~inner; y = np.zeros(n, bool); y[vpos] = True
            for r in restarts:
                p = rwr(W, np.where(inner)[0], r)
                auc[("RWR", r)].append(roc_auc_score(y[cand], p[cand]))
                auc[("RWR_degnorm", r)].append(roc_auc_score(y[cand], (p / dn)[cand]))
        for m in ("RWR", "RWR_degnorm"):
            means = [np.mean(auc[(m, r)]) for r in restarts]
            r_star = restarts[int(np.argmax(means))]
            for r, v in zip(restarts, means):
                sel_rows.append(dict(split=i, method=m, restart=r, mean_inner_auroc=v,
                                     selected=r == r_star))
            p = rwr(W, np.where(s_mask)[0], r_star)
            s = p if m == "RWR" else p / dn
            rows.append({"split": i, "method": f"{m}_inner", "restart": r_star,
                         **evaluate(s, ~s_mask, t_mask)})
        print(f"split {i}: inner-selected restart RWR {rows[-2]['restart']}, "
              f"RWR_degnorm {rows[-1]['restart']}", flush=True)
    pd.DataFrame(rows)[RWR_COLS].to_csv(f"{FINAL}/rwr_protocol_matched.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(f"{FINAL}/rwr_inner_selection.csv", index=False)
    print(pd.DataFrame(rows).groupby("method")[["restart", "auroc", "auprc"]].agg(["mean", "std"])
          .round(4).to_string())


# ----------------------------------------------------------------------------- final
INFERENCE = ("Inference: python src/gcn_final.py predict --model <this file> --out scores.csv "
             "(rebuilds the features from data/processed/high_confidence_ppi.csv, "
             "results/gcn_structural_features.csv, data/processed_m3/* if bio is used, and the "
             "seed set stored in 'seed_ids'; standardises with scaler_mean/std; averages the "
             "sigmoid outputs of the bagged state_dicts).")


def build_features(E, name, seed_mask, smoothing):
    c = CONFIGS[name]; ctx = ctx_for(E, name)
    sf = gcn.seed_features(E["base"]["Ab"], E["deg"], E["W"], seed_mask) if c["feats"] == "hybrid" \
        else None
    X = [ctx["Xs_t"], ctx["Xbio"]]
    if sf is not None:
        sf = sf.copy(); sf[:, 0] = _smooth_frac(sf, E["deg"], smoothing); X.append(sf)
    return np.column_stack(X)


def score_with(ck, E):
    seed_mask = np.isin(E["ids"], ck["seed_ids"])
    X = build_features(E, ck["config"], seed_mask, ck["selected"]["smoothing"])
    x = torch.from_numpy(((X - ck["scaler_mean"]) / ck["scaler_std"]).astype(np.float32))
    adj = E["base"]["adj"].cpu(); sc = np.zeros(E["n"])
    for sd in ck["state_dicts"]:
        m = gcn_v2.build(ck["hparams"], x.shape[1]); m.load_state_dict(sd)
        sc += gcn.predict(m, x, adj) / len(ck["state_dicts"])
    return sc


def write_ranking(E, sc, f_mask, name, path_scores, path_rank):
    df = pd.DataFrame({"protein_id": E["ids"], "gene": pd.Series(E["ids"]).map(E["names"]).values,
                       "score": sc, "degree": E["deg"].astype(int), "is_seed": f_mask})
    df = df.sort_values("score", ascending=False, kind="stable")
    if path_scores: df.to_csv(path_scores, index=False)
    rk = df[~df.is_seed].reset_index(drop=True)
    rk.insert(0, "rank", rk.index + 1)
    rk[["rank", "protein_id", "gene", "score", "degree"]].to_csv(path_rank, index=False)
    return rk


def cmd_final(a):
    E = setup(a); n, deg, ids, idx = E["n"], E["deg"], E["ids"], E["idx"]
    E["names"] = gene_names(a.processed, a.raw)
    sel = json.load(open(f"{FINAL}/selected.json"))
    roles = {"gcn": sel["standard"], "hybrid_gcn": sel["hybrid"],
             "hybrid_gcn_comparator": sel["hybrid_degree_comparator"]}
    for r, m in roles.items():
        if not os.path.exists(f"{FINAL}/runs/{safe(m)}.npz"):
            sys.exit(f"run `python src/gcn_final.py run --configs {m}` first")
    os.makedirs(f"{FINAL}/per_split", exist_ok=True); os.makedirs(f"{FINAL}/sensitivity",
                                                                    exist_ok=True)
    # ---- reproducibility vs. the historical v1 / v2 per-split scores
    repro = []
    hist_npz = {"v1": f"{a.v1}/gcn_split_scores.npz", "v2": f"{a.v2}/gcn_v2_split_scores.npz"}
    for m in set(roles.values()):
        src = CONFIGS[m]["logs"]
        if src not in hist_npz: continue
        H = np.load(hist_npz[src]); R = np.load(f"{FINAL}/runs/{safe(m)}.npz")
        d = max(np.abs(H[f"{m}__split_{i}"] - R[f"scores_{i}"]).max() for i in range(10))
        repro.append(dict(config=m, compared_with=hist_npz[src], max_abs_score_diff=float(d)))
        print(f"reproducibility {m} vs {src}: max |score diff| over 10 splits = {d:.2e}")
    # ---- per-split exports (plot_curves.py format)
    for role in ("gcn", "hybrid_gcn"):
        R = np.load(f"{FINAL}/runs/{safe(roles[role])}.npz")
        for i in range(10):
            s_mask, t_mask = split_masks(E, a, i)
            pd.DataFrame({"protein_id": ids, "score": R[f"scores_{i}"], "is_seed": s_mask,
                          "is_test": t_mask}).to_csv(f"{FINAL}/per_split/{role}_split{i}.csv",
                                                     index=False)
    # ---- final models on all 298 labelled genes
    lab = pd.read_csv(f"{a.processed}/labelled_genes.csv")
    f_mask = np.zeros(n, bool); f_mask[[idx[x] for x in lab["#string_protein_id"]]] = True
    assert f_mask.sum() == 298
    S = SeedSet(f_mask, E["base"], a, a.seed + 999)
    final_log = {}
    for role, m in roles.items():
        t = time.time()
        sc, inner, log = fit(E, m, S, a, keep=True)
        rule, rtab = gcn_v2.choose_rule(inner, deg, n)
        adj_sc = gcn_v2.apply_rule(sc, deg, rule)
        ck = {"config": m, "role": role, "spec": CONFIGS[m], "state_dicts": log["models"],
              "hparams": log["hp"], "selected": log["selected"], "selection_grid": log["grid"],
              "epochs_per_bag": log["epochs"], "inner_val_auprc_per_bag": log["inner_val_auprc"],
              "feature_names": log["names"], "scaler_mean": log["mu"], "scaler_std": log["sd"],
              "feature_config": dict(structural=STRUCT, structural_transform="gcn.transform_structural",
                                     bio=CONFIGS[m]["bio"], seed_features=SEEDF if
                                     CONFIGS[m]["feats"] == "hybrid" else [],
                                     seed_rwr_restart=gcn.RWR_RESTART, seed_feature_leave_one_out=True,
                                     smoothing=log["selected"]["smoothing"]),
              "degree_penalty_rule_sensitivity": gcn_v2.rule_name(rule), "degree_rule_table": rtab,
              "seed_ids": [ids[j] for j in np.where(f_mask)[0]], "node_ids": list(ids),
              "args": vars(a), "inference": INFERENCE}
        if role == "hybrid_gcn_comparator":
            torch.save(ck, f"{FINAL}/sensitivity/{role}_model.pt")
            write_ranking(E, sc, f_mask, m, f"{FINAL}/sensitivity/{role}_scores.csv",
                          f"{FINAL}/sensitivity/{role}_rankings.csv")
        else:
            torch.save(ck, f"{FINAL}/{role}_model.pt")
            rk = write_ranking(E, sc, f_mask, m, f"{FINAL}/{role}_scores.csv",
                               f"{FINAL}/{role}_rankings.csv")
            write_ranking(E, adj_sc, f_mask, m, None,
                          f"{FINAL}/sensitivity/{role}_rankings_degree_adjusted.csv")
            print(f"\n{role} = {m}: selected {log['selected']}, epochs {log['epochs']}, "
                  f"degree-penalty rule (sensitivity only) {gcn_v2.rule_name(rule)}")
            print(rk.head(20)[["rank", "gene", "score", "degree"]].to_string(index=False))
        final_log[role] = dict(config=m, selected=log["selected"], epochs=log["epochs"],
                               degree_penalty_rule=gcn_v2.rule_name(rule),
                               seconds=round(time.time() - t))
    import torch_geometric, sklearn, scipy
    cfg = dict(selected=sel, roles=roles, final_models=final_log, reproducibility=repro,
               args=vars(a), device=str(E["dev"]),
               network=dict(nodes=n, edges=int(E["A"].nnz // 2), candidates_per_split=17287,
                            seeds_per_split=238, test_per_split=60, final_seeds=298,
                            final_candidates=n - 298),
               random_seeds=dict(global_seed=a.seed, split_base="42+i", bag="base+1000*b",
                                 refit="bag seed + 1", final_base=a.seed + 999),
               per_split_files={"standard GCN": "results/final/per_split/gcn_split{i}.csv",
                                "hybrid RWR-GCN": "results/final/per_split/hybrid_gcn_split{i}.csv"},
               historical_files_kept=["results/archive/v1_gcn/ (v1; per_split/gcn_split{i}.csv = v1 hybrid)",
                                      "results/archive/v2_exploratory/ (v2, exploratory)"],
               versions=dict(python=platform.python_version(), torch=torch.__version__,
                             torch_geometric=torch_geometric.__version__,
                             sklearn=sklearn.__version__, scipy=scipy.__version__,
                             platform=platform.platform()))
    json.dump(cfg, open(f"{FINAL}/run_config.json", "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))


def cmd_predict(a):
    E = setup(a); E["names"] = gene_names(a.processed, a.raw)
    ck = torch.load(a.model, weights_only=False)
    sc = score_with(ck, E)
    f_mask = np.isin(E["ids"], ck["seed_ids"])
    write_ranking(E, sc, f_mask, ck["config"], a.out, a.out.replace(".csv", "_rankings.csv"))
    print(f"scores written to {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "select", "rwr", "final", "predict"])
    p.add_argument("--configs", nargs="+", default=[])
    p.add_argument("--model"); p.add_argument("--out")
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results",
                   help="RWR (Member 2) results + gcn_structural_features.csv cache")
    p.add_argument("--v1", default="results/archive/v1_gcn", help="v1 GCN outputs (historical)")
    p.add_argument("--v2", default="results/archive/v2_exploratory", help="v2 outputs (exploratory)")
    p.add_argument("--m3", default="data/processed_m3")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--n_splits", type=int, default=10)
    # training settings: identical to v1/v2 (needed for paired, comparable inner validation)
    p.add_argument("--grid_hidden", type=int, nargs="+", default=[32, 64])
    p.add_argument("--grid_layers", type=int, nargs="+", default=[2, 3])
    p.add_argument("--grid_alpha", type=float, nargs="+", default=[0.1, 0.2, 0.5])
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--min_epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--neg_ratio", type=int, default=5)
    p.add_argument("--bagging", type=int, default=5)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--val_unlabeled", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    {"run": cmd_run, "select": cmd_select, "rwr": cmd_rwr, "final": cmd_final,
     "predict": cmd_predict}[a.command](a)
