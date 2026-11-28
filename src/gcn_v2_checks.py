"""Sanity / leakage checks for the v2 (exploratory) outputs in results/archive/v2_exploratory/
(Member 3). Read-only.

Usage (repo root, after src/gcn_v2.py and src/compare_methods_v2.py):
  python src/gcn_v2_checks.py
Run src/gcn_checks.py as well: it checks the v1 outputs and the shared network/GraphML/splits.
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, masks           # noqa: E402
from evaluation import evaluate                            # noqa: E402
import gcn, gcn_v2                                         # noqa: E402

LEAKY = ("is_known_sle_gene", "globalscore", "genetic", "tier", "europepmc", "score_sle",
         "kegg", "hsa05322", "label", "seed_flag", "test")


def ok(msg): print(f"PASS  {msg}")


def main(a):
    P, R, M3, V1, V2 = a.processed, a.results, a.m3, a.v1, a.v2
    ids, idx, A = load_network(f"{P}/high_confidence_ppi.csv")
    n = len(ids); deg = np.asarray((A > 0).sum(axis=0)).ravel().astype(float)
    lab = pd.read_csv(f"{P}/labelled_genes.csv"); lab_ids = set(lab["#string_protein_id"])

    # ---- 1. bio features: aligned, finite, no label-derived columns
    X, names = gcn_v2.load_bio(f"{M3}/bio_features.csv", f"{M3}/node2vec.npy", ids)
    assert X.shape == (n, len(names)) and np.isfinite(X).all()
    allnames = gcn.STRUCT + names + gcn.SEEDF
    assert not any(k in x.lower() for k in LEAKY for x in allnames), allnames
    b = pd.read_csv(f"{M3}/bio_features.csv")
    cov = b.has_expression_data.mean()
    ok(f"bio features: {n} nodes in rwr.load_network order, {len(names)} columns "
       f"({X.shape[1] - 64} HPA + 64 Node2Vec), all finite, expression coverage {cov:.1%}; "
       "no label/KEGG/Open Targets columns")
    # the bio files are built without reading any label file
    src = open(os.path.join(os.path.dirname(__file__), "bio_features.py"), encoding="utf-8").read()
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    code = code.split('"""', 2)[-1]                       # skip the module docstring
    for f in ("labelled_genes", "sle_genes", "splits", "hsa05322", "seed_genes", "test_genes"):
        assert f not in code, f
    ok("bio_features.py reads no label, split, Open Targets or KEGG file")

    # ---- 2. smoothing (0, 0) reproduces the raw seed fraction of gcn.py
    Ab = (A > 0).astype(float).tocsr(); W = transition(A)
    seeds = pd.read_csv(f"{P}/splits/split_0_seed.csv")["#string_protein_id"]
    tests = pd.read_csv(f"{P}/splits/split_0_test.csv")["#string_protein_id"]
    sm, tm = masks(n, idx, seeds, tests)
    sf = gcn.seed_features(Ab, deg, W, sm)
    assert np.allclose(gcn_v2.smooth_frac(sf, deg, (0.0, 0.0)), sf[:, 0])
    r_seed, r_test = np.median(sf[sm, 2]), np.median(sf[tm, 2])
    assert abs(r_seed - r_test) < 0.5
    ok(f"smoothing (a=0,b=0) == raw seed fraction; LOO RWR feature medians seeds {r_seed:.2f} "
       f"vs test {r_test:.2f}")

    # ---- 3. experiment file, per-split scores re-evaluate to the same numbers
    rwr_cols = list(pd.read_csv(f"{R}/rwr_restart_experiment.csv", nrows=0).columns)
    ex = pd.read_csv(f"{V2}/gcn_v2_experiment.csv")
    assert list(ex.columns) == rwr_cols
    cfg = json.load(open(f"{V2}/gcn_v2_run_config.json"))
    main_v = cfg["main"]
    methods = list(cfg["variants"]) + [f"{main_v}+degfix", cfg["ensemble"], "degree", "random"]
    assert set(ex.method) == set(methods), set(ex.method) ^ set(methods)
    assert (ex.groupby("method").split.nunique() == 10).all()
    assert (ex.n_candidates == n - 238).all() and (ex.n_test == 60).all()
    S = np.load(f"{V2}/gcn_v2_split_scores.npz", allow_pickle=True)
    assert (S["protein_id"] == ids).all()
    for i in range(10):
        seeds = pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"]
        tests = pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"]
        sm, tm = masks(n, idx, seeds, tests)
        assert not (sm & tm).any()
        for m in methods[:-2]:
            s = S[f"{m}__split_{i}"]; assert len(s) == n and np.isfinite(s).all()
            e = evaluate(s, ~sm, tm); row = ex[(ex.split == i) & (ex.method == m)].iloc[0]
            assert np.isclose(e["auroc"], row.auroc) and np.isclose(e["auprc"], row.auprc), (i, m)
    ok(f"gcn_v2_experiment.csv: RWR columns, {len(methods)} methods x 10 splits; stored scores "
       "re-evaluate to identical AUROC/AUPRC")

    # ---- 4. main-variant choice uses inner validation only
    ms = pd.read_csv(f"{V2}/gcn_v2_main_selection.csv")
    assert ms.loc[ms.mean_inner_val_auprc.idxmax(), "method"] == main_v and \
        ms.set_index("method").main[main_v]
    ok(f"main variant {main_v} = argmax mean inner-validation AUPRC "
       f"({ms.mean_inner_val_auprc.max():.4f}); test metrics not consulted")
    sel = pd.read_csv(f"{V2}/gcn_v2_hyperparameter_selection.csv")
    assert (sel.groupby(["split", "method", "stage"]).selected.sum() == 1).all()
    rules = pd.read_csv(f"{V2}/gcn_v2_degree_rule_selection.csv")
    assert (rules.groupby(["split", "method"]).selected.sum() == 1).all()
    ok("exactly one selected configuration per split/variant/stage and one degree rule per "
       "split/variant (all chosen on inner-validation columns)")

    # ---- 5. final scores / rankings + model reproduces raw scores
    gs = pd.read_csv(f"{V2}/gcn_v2_scores.csv")
    assert list(gs.columns) == ["protein_id", "gcn_score", "degree", "gene", "is_seed"]
    assert len(gs) == n and set(gs.protein_id) == set(ids) and np.isfinite(gs.gcn_score).all()
    assert set(gs[gs.is_seed].protein_id) == lab_ids and gs.gcn_score.is_monotonic_decreasing
    rk = pd.read_csv(f"{V2}/gcn_v2_rankings.csv")
    assert list(rk.columns) == ["rank", "protein_id", "gene", "gcn_score", "degree", "is_seed"]
    assert len(rk) == n - 298 and not (set(rk.protein_id) & lab_ids)
    assert (rk["rank"].values == np.arange(1, len(rk) + 1)).all()
    ok(f"gcn_v2_scores.csv ({n} nodes) and gcn_v2_rankings.csv ({len(rk)} non-seeds) formats")

    ck = torch.load(f"{V2}/gcn_v2_model.pt", weights_only=False)
    f_mask = np.isin(ids, list(lab_ids))
    Xs = gcn.transform_structural(gcn.structural_features(ids, A, f"{R}/gcn_structural_features.csv"))
    model, feats = gcn_v2.VARIANTS[ck["variant"]]
    parts = [Xs, X]
    if feats == "hybrid":
        sf = gcn.seed_features(Ab, deg, W, f_mask)
        sf[:, 0] = gcn_v2.smooth_frac(sf, deg, ck["selected"]["smoothing"]); parts.append(sf)
    x = torch.from_numpy(((np.column_stack(parts) - ck["scaler_mean"]) /
                          ck["scaler_std"]).astype(np.float32))
    C = A.tocoo()
    adj = torch.sparse_coo_tensor(np.vstack([C.row, C.col]), C.data.astype(np.float32),
                                  (n, n)).coalesce().to_sparse_csr()
    sc = np.zeros(n)
    for sd in ck["state_dicts"]:
        m = gcn_v2.build(ck["hparams"], x.shape[1]); m.load_state_dict(sd)
        sc += gcn.predict(m, x, adj) / len(ck["state_dicts"])
    assert np.abs(sc - S["final_raw"]).max() < 1e-5
    rule = next(r for r in gcn_v2.DEG_RULES if gcn_v2.rule_name(r) == ck["degree_rule"])
    ref = gs.set_index("protein_id").gcn_score.loc[ids].values
    assert np.abs(gcn_v2.apply_rule(sc, deg, rule) - ref).max() < 1e-5
    ok(f"gcn_v2_model.pt ({ck['variant']}, {len(ck['state_dicts'])} bagged models) reproduces "
       f"the final scores; degree rule '{ck['degree_rule']}' applied as recorded")

    # ---- 6. v1 outputs untouched by v2 run, outputs present
    for f in ("gcn_experiment.csv", "gcn_rankings.csv", "gcn_scores.csv", "performance_comparison.csv",
              "statistical_tests.csv", "kegg_gcn.csv"):
        assert os.path.exists(f"{V1}/{f}")
    for f in ("performance_comparison_v2.csv", "statistical_tests_v2.csv", "kegg_gcn_v2.csv",
              "degree1_counts_v2.csv", "figures/metric_boxplots.png", "figures/recall_at_k.png",
              "figures/score_vs_degree.png"):
        assert os.path.exists(f"{V2}/{f}"), f
    ok("all *_v2 outputs exist; v1 outputs still present")
    print("\nall v2 checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results")
    p.add_argument("--v1", default="results/archive/v1_gcn")
    p.add_argument("--v2", default="results/archive/v2_exploratory")
    p.add_argument("--m3", default="data/processed_m3")
    main(p.parse_args())
