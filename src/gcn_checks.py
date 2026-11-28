"""Sanity / leakage checks for the v1 (historical) GCN outputs in results/archive/v1_gcn/ (Member 3).
Read-only. Also checks the shared network, GraphML and splits.

Usage (repo root, after src/gcn.py):
  python src/gcn_checks.py               # all checks (GraphML comparison takes ~1 min)
  python src/gcn_checks.py --no_graphml  # skip the GraphML comparison
Exits with an error on the first failed check; prints PASS lines otherwise.
"""
import argparse, glob, os, shutil, subprocess, sys, tempfile
import numpy as np, pandas as pd, scipy.sparse as sp, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, masks           # noqa: E402
from evaluation import evaluate                            # noqa: E402
import gcn                                                 # noqa: E402

LEAKY = ("is_known_sle_gene", "globalScore", "genetic_score", "tier", "europepmc", "score_sle")


def ok(msg): print(f"PASS  {msg}")


def main(a):
    P, R, V = a.processed, a.results, a.v1
    ids, idx, A = load_network(f"{P}/high_confidence_ppi.csv")
    n = len(ids); deg = np.asarray((A > 0).sum(axis=0)).ravel()
    lab = pd.read_csv(f"{P}/labelled_genes.csv")
    lab_ids = set(lab["#string_protein_id"])
    assert len(lab) == 298 and lab_ids <= set(ids)
    ok(f"network {n} nodes / {A.nnz // 2} edges; 298 labelled genes all in network")

    # ---- 1. GraphML == the RWR network (edges + weights); extra GraphML nodes are isolated
    if not a.no_graphml:
        import networkx as nx
        G = nx.read_graphml(f"{P}/sle_ppi_graph.graphml")
        r = [idx[u] for u, v in G.edges()]; c = [idx[v] for u, v in G.edges()]
        w = [d["combined_score"] / 1000 for *_, d in G.edges(data=True)]
        B = sp.coo_matrix((w, (r, c)), shape=A.shape).tocsr(); B = B.maximum(B.T)
        assert ((A > 0) != (B > 0)).nnz == 0 and abs(A - B).max() < 1e-12
        extra = set(G.nodes) - set(ids)
        assert set(ids) <= set(G.nodes) and all(G.degree(v) == 0 for v in extra)
        ok(f"GraphML has identical edges and weights (combined_score/1000); its {len(extra)} "
           "extra nodes are isolated (no edges) and are not in the RWR/GCN candidate universe")

    # ---- 2. no label-derived features
    names = gcn.STRUCT + gcn.SEEDF
    assert not any(k.lower() in x.lower() for k in LEAKY for x in names)
    ok(f"feature set {names} contains no label-derived attributes")

    # ---- 3. splits
    tests_all = set()
    for i in range(10):
        s = set(pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"])
        t = set(pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"])
        assert not (s & t) and (s | t) == lab_ids and len(t) == 60, f"split {i}"
        tests_all |= t
    ok("10 splits: seeds ∩ test = ∅, seeds ∪ test = the 298 labelled genes, 60 test genes each")

    # ---- 4. gcn_experiment.csv format + equality with per-split files
    rwr_cols = list(pd.read_csv(f"{R}/rwr_restart_experiment.csv", nrows=0).columns)
    ex = pd.read_csv(f"{V}/gcn_experiment.csv")
    assert list(ex.columns) == rwr_cols
    models = [m for m in ex.method.unique() if m not in ("degree", "random")]
    assert ex[ex.method.isin(models)].restart.isna().all()
    assert (ex.groupby("method").split.nunique() == 10).all()
    assert (ex.n_candidates == n - 238).all() and (ex.n_test == 60).all()
    ok(f"gcn_experiment.csv: RWR column order, empty restart, 10 splits for {models}")

    import json
    primary = json.load(open(f"{V}/gcn_run_config.json"))["primary"]
    files = sorted(glob.glob(f"{V}/per_split/gcn_split*.csv"))
    assert len(files) == 10
    S = np.load(f"{V}/gcn_split_scores.npz", allow_pickle=True)
    assert (S["protein_id"] == ids).all()
    for i in range(10):
        d = pd.read_csv(f"{V}/per_split/gcn_split{i}.csv")
        assert list(d.columns) == ["protein_id", "score", "is_seed", "is_test"]
        assert len(d) == n and d.protein_id.is_unique and set(d.protein_id) == set(ids)
        assert np.isfinite(d.score).all()
        seeds = pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"]
        tests = pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"]
        sm, tm = masks(n, idx, seeds, tests)
        d = d.set_index("protein_id").loc[ids]
        assert (d.is_seed.values == sm).all() and (d.is_test.values == tm).all()
        assert not (d.is_seed & d.is_test).any()
        e = evaluate(d.score.values, ~sm, tm)
        row = ex[(ex.split == i) & (ex.method == primary)].iloc[0]
        assert np.isclose(e["auroc"], row.auroc) and np.isclose(e["auprc"], row.auprc)
        for m in models:                 # every variant scored every node, finite
            assert np.isfinite(S[f"{m}__split_{i}"]).all() and len(S[f"{m}__split_{i}"]) == n
    ok("per_split/gcn_split{0..9}.csv: exact columns, every node once, masks match split files, "
       "re-evaluated metrics equal gcn_experiment.csv; all variants scored every node")

    # ---- 5. final scores / rankings
    gs = pd.read_csv(f"{V}/gcn_scores.csv")
    assert list(gs.columns) == ["protein_id", "gcn_score", "degree", "gene", "is_seed"]
    assert len(gs) == n and gs.protein_id.is_unique and set(gs.protein_id) == set(ids)
    assert np.isfinite(gs.gcn_score).all() and gs.gcn_score.is_monotonic_decreasing
    assert set(gs[gs.is_seed].protein_id) == lab_ids
    rk = pd.read_csv(f"{V}/gcn_rankings.csv")
    assert list(rk.columns) == ["rank", "protein_id", "gene", "gcn_score", "degree", "is_seed"]
    assert len(rk) == n - 298 and not rk.is_seed.any() and not (set(rk.protein_id) & lab_ids)
    assert (rk["rank"].values == np.arange(1, len(rk) + 1)).all()
    assert rk.gcn_score.is_monotonic_decreasing
    ok(f"gcn_scores.csv: all {n} nodes; gcn_rankings.csv: {len(rk)} non-seeds, ranks 1..N, "
       "no labelled gene included")

    # ---- 6. saved model reproduces the final scores
    ck = torch.load(f"{V}/gcn_model.pt", weights_only=False)
    Ab = (A > 0).astype(float).tocsr(); W = transition(A)
    f_mask = np.isin(ids, list(lab_ids))
    Xs = gcn.transform_structural(gcn.structural_features(ids, A, f"{R}/gcn_structural_features.csv"))
    feats = gcn.VARIANTS[ck["variant"]][1]
    X = Xs if feats == "structural" else np.column_stack(
        [Xs, gcn.seed_features(Ab, deg.astype(float), W, f_mask)])
    x = torch.from_numpy(((X - ck["scaler_mean"]) / ck["scaler_std"]).astype(np.float32))
    C = A.tocoo()
    adj = torch.sparse_coo_tensor(np.vstack([C.row, C.col]), C.data.astype(np.float32),
                                  (n, n)).coalesce().to_sparse_csr()
    hp = ck["hparams"]; sc = np.zeros(n)
    for sd in ck["state_dicts"]:
        m = gcn.NodeScorer(x.shape[1], hp["hidden"], hp["layers"], hp["dropout"],
                           conv=hp["model"] == "gcn")
        m.load_state_dict(sd); sc += gcn.predict(m, x, adj) / len(ck["state_dicts"])
    ref = gs.set_index("protein_id").loc[ids].gcn_score.values
    assert np.abs(sc - ref).max() < 1e-5, np.abs(sc - ref).max()
    ok(f"gcn_model.pt ({ck['variant']}, {len(ck['state_dicts'])} bagged models) reproduces "
       f"gcn_scores.csv (max |diff| {np.abs(sc - ref).max():.1e})")

    # ---- 7. leave-one-out seed features (no trivial self-identification), split 0
    seeds = pd.read_csv(f"{P}/splits/split_0_seed.csv")["#string_protein_id"]
    tests = pd.read_csv(f"{P}/splits/split_0_test.csv")["#string_protein_id"]
    sm, tm = masks(n, idx, seeds, tests)
    sf = gcn.seed_features(Ab, deg.astype(float), W, sm)
    r_seed, r_test = np.median(sf[sm, 2]), np.median(sf[tm, 2])
    assert abs(r_seed - r_test) < 0.5, (r_seed, r_test)      # log10 units
    ok(f"leave-one-out RWR feature: median log10 score seeds {r_seed:.2f} vs held-out test "
       f"genes {r_test:.2f} (comparable; without LOO seeds are ~2.7 log10 units higher)")

    # ---- 8. compatibility with Member 2's plot_curves.py (run on a temporary copy)
    tmp = tempfile.mkdtemp()
    os.makedirs(f"{tmp}/per_split")
    for f in glob.glob(f"{R}/per_split/rwr_split*.csv") + glob.glob(f"{V}/per_split/gcn_split*.csv"):
        shutil.copy(f, f"{tmp}/per_split")
    out = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "plot_curves.py"),
                          "--results", tmp], capture_output=True, text=True)
    assert out.returncode == 0 and "gcn" in out.stdout, out.stderr[-500:]
    shutil.rmtree(tmp, ignore_errors=True)       # Windows may still hold a file lock
    ok(f"src/plot_curves.py runs on the GCN per-split files ({out.stdout.strip()[-40:]})")
    print("\nall checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results")
    p.add_argument("--v1", default="results/archive/v1_gcn", help="v1 GCN outputs (historical archive)")
    p.add_argument("--no_graphml", action="store_true")
    main(p.parse_args())
