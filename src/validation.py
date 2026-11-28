"""Network fragmentation test for a ranked candidate list.   (Member 2 / shared)

Question: does removing the top-K candidate genes break the PPI network apart more than
removing K ordinary genes with the same connectivity (degree-matched random control)?

Usage (repo root):
  python src/validation.py --ranking results/rwr_rankings.csv --name rwr
  python src/validation.py --ranking results/gcn_rankings.csv --name gcn
Ranking file needs a 'protein_id' column, sorted best-first (a 'rank' column is used if present).
Writes results/fragmentation_{name}.csv and results/fig_fragmentation_{name}.png
"""
import argparse
import numpy as np, pandas as pd, scipy.sparse as sp, matplotlib
from scipy.sparse.csgraph import connected_components
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_graph(path):
    e = pd.read_csv(path)
    ids = pd.unique(e[["protein1", "protein2"]].values.ravel())
    idx = {p: i for i, p in enumerate(ids)}
    r, c = e.protein1.map(idx).values, e.protein2.map(idx).values
    n = len(ids)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.int8).tocsr()
    return ids, idx, A

def lcc_stats(A, removed):
    """Largest-component size and number of components after deleting the nodes in `removed`."""
    keep = np.ones(A.shape[0], bool); keep[list(removed)] = False
    sub = A[keep][:, keep]
    ncomp, lab = connected_components(sub, directed=False)
    return np.bincount(lab).max(), ncomp

def matched_random_set(rng, cand_deg, pool_idx, pool_deg_sorted_order, pool_deg, window):
    """For each candidate, pick one unused pool node with similar degree (nearest in sorted degree order)."""
    chosen, used = [], set()
    for d in cand_deg:
        pos = np.searchsorted(pool_deg[pool_deg_sorted_order], d)
        lo, hi = max(0, pos - window), min(len(pool_idx), pos + window)
        for _ in range(50):
            j = pool_idx[pool_deg_sorted_order[rng.integers(lo, hi)]]
            if j not in used:
                used.add(j); chosen.append(j); break
    return chosen

def main(a):
    ids, idx, A = load_graph(a.network)
    deg = np.asarray(A.sum(axis=0)).ravel()
    n = len(ids)
    lcc0, nc0 = lcc_stats(A, [])
    print(f"network: {n} nodes; largest component {lcc0}; components {nc0}")

    rk = pd.read_csv(a.ranking)
    if "rank" in rk: rk = rk.sort_values("rank")
    cand_all = [idx[p] for p in rk.protein_id if p in idx]
    names = dict(zip(rk.protein_id, rk["gene"])) if "gene" in rk else {}
    names = {k: v for k, v in names.items() if isinstance(v, str)}
    seeds = set(idx[p] for p in pd.read_csv(a.labelled)["#string_protein_id"] if p in idx)

    rng = np.random.default_rng(a.seed)
    rows, nulls = [], {}
    for K in a.ks:
        cand = cand_all[:K]
        pool = np.array([i for i in range(n) if i not in seeds and i not in set(cand)])
        pool_order = np.argsort(deg[pool]); 
        lcc, nc = lcc_stats(A, cand)
        # which single candidate contributes most (removed alone)?
        solo = [(lcc0 - 1) - lcc_stats(A, [c])[0] for c in cand]
        top_j = int(np.argmax(solo)); top_gene = names.get(ids[cand[top_j]], ids[cand[top_j]])
        # nodes cut off from the main network *beyond* the K removed nodes themselves
        extra = (lcc0 - len(cand)) - lcc
        null_extra, null_nc = [], []
        for _ in range(a.n_perm):
            rs = matched_random_set(rng, deg[cand], pool, pool_order, deg[pool], a.window)
            l2, c2 = lcc_stats(A, rs)
            null_extra.append((lcc0 - len(rs)) - l2); null_nc.append(c2)
        null_extra = np.array(null_extra)
        p = (1 + (null_extra >= extra).sum()) / (1 + a.n_perm)
        
        rows.append({"K": K, "extra_nodes_disconnected": extra, "components_after": nc,
                     "random_mean_extra": null_extra.mean(), "random_sd_extra": null_extra.std(),
                     "random_mean_components": np.mean(null_nc), "empirical_p": p,
                     "largest_single_contributor": top_gene, "its_extra_nodes": solo[top_j],
                     "mean_degree_candidates": deg[cand].mean()})
        nulls[K] = (null_extra, extra)
        print(f"K={K}: extra nodes disconnected = {extra} (random {null_extra.mean():.1f} +/- {null_extra.std():.1f}), p = {p:.3f}"
              f" | largest single contributor: {top_gene} ({solo[top_j]} of {extra})")
    out = pd.DataFrame(rows)
    out.to_csv(f"{a.results}/fragmentation_{a.name}.csv", index=False)

    fig, axes = plt.subplots(1, len(a.ks), figsize=(4.6 * len(a.ks), 4.2), squeeze=False)
    for ax, K in zip(axes[0], a.ks):
        nl, ob = nulls[K]
        ax.hist(nl, bins=25, color="#b8b8b8")
        ax.axvline(ob, color="#1f6fb2", lw=3)
        ax.set_title(f"Top {K} candidates", fontsize=13)
        ax.set_xlabel("Extra genes cut off from main network")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Degree-matched random sets")
    fig.suptitle(f"{a.name.upper()}: removing top candidates vs random genes of equal connectivity (blue line = candidates)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig(f"{a.results}/fig_fragmentation_{a.name}.png", dpi=200)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ranking", default="results/rwr_rankings.csv")
    p.add_argument("--name", default="rwr")
    p.add_argument("--network", default="data/processed/high_confidence_ppi.csv")
    p.add_argument("--labelled", default="data/processed/labelled_genes.csv")
    p.add_argument("--results", default="results")
    p.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100])
    p.add_argument("--n_perm", type=int, default=500)
    p.add_argument("--window", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
