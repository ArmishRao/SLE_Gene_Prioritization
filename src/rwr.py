"""Random Walk with Restart on the STRING (>=700) network.  Member 2.

Usage (repo root):
  python src/rwr.py            # restart-probability experiment + final rankings
"""
import argparse, os
import numpy as np, pandas as pd, scipy.sparse as sp
from evaluation import evaluate

def load_network(path):
    e = pd.read_csv(path)
    ids = pd.unique(e[["protein1", "protein2"]].values.ravel())
    idx = {p: i for i, p in enumerate(ids)}
    r = e.protein1.map(idx).values; c = e.protein2.map(idx).values
    w = e.combined_score.values / 1000.0
    n = len(ids)
    A = sp.coo_matrix((w, (r, c)), shape=(n, n)).tocsr()
    A = A.maximum(A.T)                      # symmetric, no double counting
    return ids, idx, A

def transition(A):
    d = np.asarray(A.sum(axis=0)).ravel()
    d[d == 0] = 1.0
    return A @ sp.diags(1.0 / d)            # column-normalised W

def rwr(W, seed_idx, restart=0.5, tol=1e-10, max_iter=1000):
    n = W.shape[0]
    p0 = np.zeros(n); p0[seed_idx] = 1.0 / len(seed_idx)
    p = p0.copy()
    for _ in range(max_iter):
        p_new = (1 - restart) * (W @ p) + restart * p0
        if np.abs(p_new - p).sum() < tol:
            return p_new
        p = p_new
    return p

def masks(n, idx, seeds, tests):
    s = np.zeros(n, bool); t = np.zeros(n, bool)
    s[[idx[x] for x in seeds if x in idx]] = True
    t[[idx[x] for x in tests if x in idx]] = True
    return s, t

def main(a):
    P = a.processed
    ids, idx, A = load_network(f"{P}/high_confidence_ppi.csv")
    W = transition(A); n = len(ids)
    deg = np.asarray((A > 0).sum(axis=0)).ravel().astype(float)
    deg_w = np.asarray(A.sum(axis=0)).ravel()
    print(f"network: {n} nodes, {A.nnz // 2} edges")
    os.makedirs(a.results, exist_ok=True)

    rows = []
    for i in range(a.n_splits):
        seeds = pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"]
        tests = pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"]
        s_mask, t_mask = masks(n, idx, seeds, tests)
        cand = ~s_mask
        for r in a.restarts:
            sc = rwr(W, np.where(s_mask)[0], r)
            rows.append({"split": i, "method": "RWR", "restart": r, **evaluate(sc, cand, t_mask)})
            if r == a.curve_restart:     # save full scores for the Recall@K / ROC curves
                os.makedirs(f"{a.results}/per_split", exist_ok=True)
                pd.DataFrame({"protein_id": ids, "score": sc, "degree": deg,
                              "is_seed": s_mask, "is_test": t_mask}
                             ).to_csv(f"{a.results}/per_split/rwr_split{i}.csv", index=False)
            sc2 = sc / np.sqrt(np.maximum(deg_w, 1e-12))   # degree-corrected variant (reduces hub bias)
            rows.append({"split": i, "method": "RWR_degnorm", "restart": r, **evaluate(sc2, cand, t_mask)})
        rows.append({"split": i, "method": "degree", "restart": np.nan, **evaluate(deg, cand, t_mask)})
        rng = np.random.default_rng(i)
        rows.append({"split": i, "method": "random", "restart": np.nan, **evaluate(rng.random(n), cand, t_mask)})
    res = pd.DataFrame(rows)
    res.to_csv(f"{a.results}/rwr_restart_experiment.csv", index=False)
    summ = res.groupby(["method", "restart"], dropna=False)[
        ["auroc", "auprc", "recall@100", "recall@500", "median_rank"]].mean().round(3)
    print(summ.to_string())

    # final rankings: all labelled genes are seeds, best restart by mean AUPRC
    # final method: plain RWR (classical baseline); restart chosen by mean AUROC over the splits.
    # (degree-corrected RWR is reported in the experiment table only: it floats low-degree
    #  leaf proteins next to seeds to the top, which are poor candidates.)
    rw = res[res.method == "RWR"].groupby("restart").auroc.mean()
    best = a.final_restart if a.final_restart else rw.idxmax()
    lab = pd.read_csv(f"{P}/labelled_genes.csv")
    seed_idx = [idx[x] for x in lab["#string_protein_id"] if x in idx]
    sc = rwr(W, seed_idx, best)
    info = pd.read_csv(f"{P}/final_gene_mapping.csv")
    name = dict(zip(info["#string_protein_id"], info["alias"]))
    raw = f"{a.raw}/9606.protein.info.v12.5.txt.gz"
    if os.path.exists(raw):                     # names for ALL proteins, not just SLE-export genes
        pi = pd.read_csv(raw, sep="\t")
        name = {**dict(zip(pi["#string_protein_id"], pi["preferred_name"])), **name}
    df = pd.DataFrame({"protein_id": ids, "rwr_score": sc, "degree": deg})
    df["gene"] = df.protein_id.map(name)
    df["is_seed"] = df.protein_id.isin(set(lab["#string_protein_id"]))
    df.sort_values("rwr_score", ascending=False).to_csv(f"{a.results}/rwr_scores.csv", index=False)
    rk = df[~df.is_seed].sort_values("rwr_score", ascending=False).reset_index(drop=True)
    rk.insert(0, "rank", rk.index + 1)
    rk.to_csv(f"{a.results}/rwr_rankings.csv", index=False)
    print(f"\nfinal run: restart={best}, {len(seed_idx)} seeds; top 10 non-seed candidates:")
    print(rk[["rank", "protein_id", "gene", "rwr_score", "degree"]].head(10).to_string(index=False))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--n_splits", type=int, default=10)
    p.add_argument("--restarts", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    p.add_argument("--final_restart", type=float, default=None)
    p.add_argument("--curve_restart", type=float, default=0.9)
    main(p.parse_args())
