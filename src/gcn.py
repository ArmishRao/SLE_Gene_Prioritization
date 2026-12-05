"""Standard GCN and hybrid RWR-GCN for SLE gene prioritisation (Member 3).

Two models, trained and evaluated the same way as RWR (same network, same 10 seed/test splits,
same evaluation.evaluate):
  standard   GCN on 7 structural + 40 HPA expression + 64 Node2Vec features (no seed-derived input)
  hybrid     GCN on 7 structural + 3 seed-derived features (seed-neighbour fraction, smoothed;
             seed-neighbour count; leave-one-out RWR score)

Usage (repo root):
  python src/gcn.py standard              # 10 splits + final model on all 298 genes
  python src/gcn.py hybrid
  python src/gcn.py standard --skip_final # only the 10-split evaluation
  python src/gcn.py hybrid --skip_splits  # only the final model / ranking
  python src/gcn.py predict --model results/hybrid_gcn/hybrid_gcn_model.pt --out scores.csv
The standard model needs data/processed_m3/ (python src/bio_features.py) first.

Outputs (under --results, default results/):
  standard: gcn/per_split/gcn_split{i}.csv, gcn/gcn_model.pt, gcn/gcn_scores.csv, gcn_rankings.csv
  hybrid:   hybrid_gcn/per_split/hybrid_gcn_split{i}.csv, hybrid_gcn/hybrid_gcn_model.pt,
            hybrid_gcn/hybrid_gcn_scores.csv, hybrid_gcn/hybrid_gcn_rankings.csv
  both:     runs/<config>_experiment.csv (AUROC, AUPRC, Recall@500 per split),
            runs/<config>.json (selected settings, inner validation, training history),
            runs/<config>.npz (per-split scores and inner-validation predictions)

Protocol per split (test genes are used only by evaluate()):
  1. Features: structural (label-free, cached) [+ bio] [+ seed-derived from this split's seeds,
     leave-one-out for the seeds themselves].
  2. Inner validation: 20% of the seeds + 2000 unlabeled nodes, drawn per bag.
  3. Hybrid only: seed-fraction smoothing (cnt + a) / (deg + b) chosen on inner AUPRC (bag 0).
  4. Hidden size x layers chosen on inner AUPRC (bag 0).
  5. 5 bagged models, each early-stopped on its own inner validation, refit on all seeds for that
     number of epochs; sigmoid scores averaged.
Positive-unlabeled training: positives = seeds; negatives re-sampled from unlabeled nodes every
epoch. Unlabeled genes are not assumed to be non-SLE genes.
"""
import argparse, json, os, platform, random, sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, rwr, masks          # noqa: E402
from evaluation import evaluate, METRICS                       # noqa: E402

STRUCT = ["degree", "weighted_degree", "log_degree", "clustering",
          "pagerank", "kcore", "betweenness"]
SEEDF = ["seed_nb_frac", "seed_nb_count", "seed_rwr"]
RWR_RESTART = 0.7                                              # restart for the seed RWR feature
SMOOTH_GRID = [(0.0, 0.0), (0.0, 2.0), (0.0, 5.0), (0.05, 2.0), (0.05, 5.0)]   # (0,0) = raw fraction
COLS = ["split", "method", "n_candidates", "n_test"] + METRICS

MODELS = {
    "standard": dict(config="GCN_structural+bio", feats="structural", bio=True,
                     folder="gcn", prefix="gcn", ranking="gcn_rankings.csv"),
    "hybrid": dict(config="RWR-GCN_hybrid_smoothed", feats="hybrid", bio=False,
                   folder="hybrid_gcn", prefix="hybrid_gcn", ranking="hybrid_gcn/hybrid_gcn_rankings.csv"),
}
BY_CONFIG = {m["config"]: k for k, m in MODELS.items()}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def zscore(X):
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    return ((X - mu) / sd).astype(np.float32), mu, sd


def safe(name): return name.replace("+", "_plus_")


# ----------------------------------------------------------------------------- features
def structural_features(ids, A, cache, n_bc=500, seed=0):
    """Label-free graph features. Raw values, cached by protein id (betweenness is slow)."""
    if cache and os.path.exists(cache):
        f = pd.read_csv(cache).set_index("protein_id")
        if set(STRUCT) <= set(f.columns) and len(f) == len(ids) and set(f.index) == set(ids):
            print(f"structural features: loaded cache {cache}")
            return f.loc[ids, STRUCT].values.astype(float)
    import networkx as nx
    t = time.time()
    Ab = (A > 0).astype(float)
    deg = np.asarray(Ab.sum(axis=0)).ravel()
    degw = np.asarray(A.sum(axis=0)).ravel()
    G = nx.from_scipy_sparse_array(A)
    clus = nx.clustering(G)
    pr = nx.pagerank(G, weight="weight")
    core = nx.core_number(G)
    bc = nx.betweenness_centrality(G, k=min(n_bc, len(ids)), seed=seed, normalized=True)
    n = len(ids)
    X = np.column_stack([deg, degw, np.log1p(deg),
                         [clus[i] for i in range(n)], [pr[i] for i in range(n)],
                         [core[i] for i in range(n)], [bc[i] for i in range(n)]])
    print(f"structural features: computed in {time.time() - t:.0f}s")
    if cache:
        pd.DataFrame(X, columns=STRUCT).assign(protein_id=ids).to_csv(cache, index=False)
    return X


def transform_structural(Xs):
    X = Xs.copy()
    X[:, STRUCT.index("pagerank")] = np.log10(X[:, STRUCT.index("pagerank")] + 1e-12)
    X[:, STRUCT.index("betweenness")] = np.log1p(X[:, STRUCT.index("betweenness")] * 1e4)
    return X


def load_bio(path_csv, path_n2v, ids):
    """HPA expression features + Node2Vec embedding, in network node order."""
    b = pd.read_csv(path_csv).set_index("protein_id")
    assert set(b.index) == set(ids), "bio_features.csv does not cover the network nodes"
    b = b.loc[ids]
    n2v_ids = pd.read_csv(path_n2v.replace(".npy", "_ids.csv")).protein_id.values
    assert (n2v_ids == np.asarray(ids)).all(), "node2vec rows not in rwr.load_network order"
    E = np.load(path_n2v)
    names = list(b.columns) + [f"n2v_{i}" for i in range(E.shape[1])]
    return np.column_stack([b.values.astype(float), E.astype(float)]), names


def self_return(W, seed_idx, restart, tol=1e-10, max_iter=1000):
    """For each seed s, the probability mass a single-seed walk from s puts back on s."""
    n, k = W.shape[0], len(seed_idx)
    Wc = W.tocsr()
    Wt = torch.sparse_csr_tensor(torch.as_tensor(Wc.indptr, dtype=torch.int64),
                                 torch.as_tensor(Wc.indices, dtype=torch.int64),
                                 torch.as_tensor(Wc.data, dtype=torch.float64), (n, n))
    P0 = torch.zeros((n, k), dtype=torch.float64)
    P0[torch.as_tensor(seed_idx), torch.arange(k)] = 1.0
    P = P0.clone()
    for _ in range(max_iter):
        Pn = (1 - restart) * torch.sparse.mm(Wt, P) + restart * P0
        if (Pn - P).abs().sum(0).max().item() < tol:
            P = Pn; break
        P = Pn
    return P[torch.as_tensor(seed_idx), torch.arange(k)].numpy()


def seed_features(Ab, deg, W, seed_mask, restart=RWR_RESTART):
    """[frac, log1p(count), log10(rwr)] from the seed set only, leave-one-out for the seeds
    (otherwise seeds get ~500x the RWR score of any other node and the model learns "is a seed")."""
    seed_idx = np.where(seed_mask)[0]; k = len(seed_idx)
    cnt = Ab @ seed_mask.astype(float)
    frac = cnt / np.maximum(deg, 1)
    p = rwr(W, seed_idx, restart)
    p_loo = p.copy()
    p_loo[seed_idx] = (k * p[seed_idx] - self_return(W, seed_idx, restart)) / (k - 1)
    return np.column_stack([frac, np.log1p(cnt), np.log10(np.maximum(p_loo, 0) + 1e-12)])


def smooth_frac(seedfeat, deg, ab):
    """(seed-neighbour count + a) / (degree + b); (0, 0) is the raw fraction."""
    if ab is not None and tuple(float(v) for v in ab) == (0.0, 0.0):
        return seedfeat[:, 0].copy()
    a_, b_ = ab
    cnt = np.expm1(seedfeat[:, 1])                    # seed_features stores log1p(count)
    return (cnt + a_) / np.maximum(deg + b_, 1e-12)


def feature_matrix(ctx, seedfeat, feats, ab):
    X = [ctx["Xs_t"], ctx["Xbio"]]
    if feats == "hybrid":
        sf = seedfeat.copy(); sf[:, 0] = smooth_frac(seedfeat, ctx["deg"], ab); X.append(sf)
    return np.column_stack(X)


def assemble(ctx, seedfeat, feats, ab):
    names = STRUCT + ctx["bio_names"] + (SEEDF if feats == "hybrid" else [])
    Z, mu, sd = zscore(feature_matrix(ctx, seedfeat, feats, ab))
    return Z, names, mu, sd


# ----------------------------------------------------------------------------- model
class _SymSpMM(torch.autograd.Function):
    """adj @ x whose backward reuses adj (valid: the GCN-normalised adjacency is symmetric).
    Avoids torch's slow CSR transpose in backward; same result as stock GCNConv."""
    @staticmethod
    def forward(ctx, adj, x):
        ctx.adj = adj
        return torch.sparse.mm(adj, x)

    @staticmethod
    def backward(ctx, g):
        return None, torch.sparse.mm(ctx.adj, g)


def _conv_cls():
    from torch_geometric.nn import GCNConv

    class SymGCNConv(GCNConv):
        def message_and_aggregate(self, adj_t, x):
            return _SymSpMM.apply(adj_t, x)
    return SymGCNConv


class NodeScorer(nn.Module):
    """L x GCNConv (edge-weighted, symmetric normalisation, self-loops) -> ReLU -> dropout,
    then Linear -> one logit per node."""
    def __init__(self, d_in, hidden, layers, dropout):
        super().__init__()
        Conv = _conv_cls()
        dims = [d_in] + [hidden] * layers
        self.layers = nn.ModuleList(Conv(dims[i], dims[i + 1], cached=True, normalize=True)
                                    for i in range(layers))
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, adj):
        for l in self.layers:
            x = F.dropout(F.relu(l(x, adj)), self.dropout, self.training)
        return self.out(x).squeeze(-1)


def build(hp, d_in):
    return NodeScorer(d_in, hp["hidden"], hp["layers"], hp["dropout"])


def train(x, adj, pos, pool, hp, seed, epochs, dev, val=None, patience=30, min_epochs=20,
          warmup=10):
    """PU training on positives `pos`; negatives re-sampled every epoch from `pool`.
    val=(val_pos, val_unl): early stopping on inner-validation AUPRC (best epoch returned).
    val=None: train exactly `epochs` epochs."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    m = build(hp, x.shape[1]).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    n_neg = min(hp["neg_ratio"] * len(pos), len(pool))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / len(pos), device=dev))
    y = torch.cat([torch.ones(len(pos)), torch.zeros(n_neg)]).to(dev)
    pos_t = torch.as_tensor(pos, device=dev)
    if val is not None:
        vidx = torch.as_tensor(np.concatenate(val), device=dev)
        vy_np = np.r_[np.ones(len(val[0])), np.zeros(len(val[1]))]
        vy = torch.as_tensor(vy_np, dtype=torch.float32, device=dev)
        vloss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(len(val[1]) / len(val[0]),
                                                             device=dev))
    hist, best, best_ep, best_state, bad = [], -1.0, 1, None, 0
    for ep in range(1, epochs + 1):
        m.train(); opt.zero_grad()
        neg = torch.as_tensor(rng.choice(pool, n_neg, replace=False), device=dev)
        loss = lossf(m(x, adj)[torch.cat([pos_t, neg])], y)
        loss.backward(); opt.step()
        rec = {"epoch": ep, "train_loss": loss.item()}
        if val is not None:
            m.eval()
            with torch.no_grad():
                o = m(x, adj)[vidx]
            rec["val_loss"] = vloss(o, vy).item()
            rec["val_auprc"] = average_precision_score(vy_np, o.cpu().numpy())
            # warm-up: with ~48 inner-validation positives an untrained epoch could win by chance
            if ep >= warmup and rec["val_auprc"] > best:
                best, best_ep, bad = rec["val_auprc"], ep, 0
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
            hist.append(rec)
            if ep >= min_epochs and bad >= patience:
                break
        else:
            hist.append(rec)
    if val is not None and best_state is not None:
        m.load_state_dict(best_state)
    elif val is not None:
        best_ep, best = len(hist), hist[-1]["val_auprc"]
    return m, (best_ep if val is not None else epochs), best, hist


@torch.no_grad()
def predict(m, x, adj):
    m.eval()
    return torch.sigmoid(m(x, adj)).cpu().numpy().astype(float)


# ----------------------------------------------------------------------------- one seed set
class SeedSet:
    """Everything that depends on one seed set (one split, or the final 298 genes): per bag, the
    inner validation split, its negative pool and (hybrid) its seed features."""
    def __init__(self, seed_mask, ctx, a, base_seed, need_seedfeat):
        self.mask = seed_mask
        seeds = np.where(seed_mask)[0]
        unl = np.where(~seed_mask)[0]
        self.seeds, self.unl = seeds, unl
        sfeat = (lambda m: seed_features(ctx["Ab"], ctx["deg"], ctx["W"], m)) if need_seedfeat \
            else (lambda m: None)
        self.full_seedfeat = sfeat(seed_mask)
        self.bags = []
        for b in range(a.bagging):
            sb = base_seed + 1000 * b
            rng = np.random.default_rng(sb)
            vpos = rng.choice(seeds, max(1, int(round(a.val_frac * len(seeds)))), replace=False)
            inner = seed_mask.copy(); inner[vpos] = False
            vunl = rng.choice(unl, min(a.val_unlabeled, len(unl) // 4), replace=False)
            self.bags.append(dict(seed=sb, vpos=vpos, vunl=vunl, inner_pos=np.where(inner)[0],
                                  pool=np.setdiff1d(unl, vunl),     # negatives never from inner-val
                                  seedfeat=sfeat(inner)))


def fit(feats, S, ctx, a, keep_models=False):
    """Inner-validation selection (bag 0) of smoothing (hybrid) and architecture, then the bagged
    fit. Returns (scores on all nodes, inner-validation predictions, log)."""
    dev, adj = ctx["dev"], ctx["adj"]
    to_t = lambda z: torch.from_numpy(z).to(dev)
    base = dict(model="gcn", dropout=a.dropout, lr=a.lr, weight_decay=a.weight_decay,
                neg_ratio=a.neg_ratio)
    grid = [dict(base, hidden=h, layers=l) for l in a.grid_layers for h in a.grid_hidden]
    b0 = S.bags[0]
    run = lambda x, hp, B: train(x, adj, B["inner_pos"], B["pool"], hp, B["seed"], a.epochs, dev,
                                 (B["vpos"], B["vunl"]), a.patience, a.min_epochs, a.warmup)
    sel, cache = [], {}

    def trial(hp, ab, stage):
        key = (tuple(sorted(hp.items())), ab)
        if key not in cache:
            x = to_t(assemble(ctx, b0["seedfeat"], feats, ab)[0])
            m, ep, vap, hist = run(x, hp, b0)
            cache[key] = dict(ep=ep, vap=vap, hist=hist, inner=predict(m, x, adj))
        r = cache[key]
        sel.append(dict(stage=stage, hidden=hp["hidden"], layers=hp["layers"],
                        smooth_a=ab[0] if ab else np.nan, smooth_b=ab[1] if ab else np.nan,
                        val_auprc=r["vap"], best_epoch=r["ep"]))
        return r

    ab = None
    if feats == "hybrid":                    # stage 1: smoothing, with the default architecture
        res = [trial(grid[0], g, "smoothing") for g in SMOOTH_GRID]
        ab = SMOOTH_GRID[int(np.argmax([r["vap"] for r in res]))]
        for r, g in zip(sel[-len(SMOOTH_GRID):], SMOOTH_GRID): r["selected"] = g == ab
    n0 = len(sel)                            # stage 2: architecture
    res = [trial(hp, ab, "architecture") for hp in grid]
    k = int(np.argmax([r["vap"] for r in res]))
    hp = grid[k]
    for i, r in enumerate(sel[n0:]): r["selected"] = i == k

    x_full, names, mu, sd = assemble(ctx, S.full_seedfeat, feats, ab)
    x_full = to_t(x_full)
    scores, inner, models, epochs_used, val_aps = np.zeros(len(S.mask)), [], [], [], []
    for bi, B in enumerate(S.bags):
        if bi == 0:                          # reuse the selection run of bag 0
            r = res[k]; ep, vap, hist0, s_in = r["ep"], r["vap"], r["hist"], r["inner"]
        else:
            x_in = to_t(assemble(ctx, B["seedfeat"], feats, ab)[0])
            m_in, ep, vap, _ = run(x_in, hp, B)
            s_in = predict(m_in, x_in, adj)
        inner.append((s_in, B))
        m, _, _, _ = train(x_full, adj, S.seeds, S.unl, hp, B["seed"] + 1, ep, dev)
        scores += predict(m, x_full, adj) / len(S.bags)
        epochs_used.append(ep); val_aps.append(vap)
        if keep_models: models.append({k_: v.cpu() for k_, v in m.state_dict().items()})
    log = dict(selected=dict(hidden=hp["hidden"], layers=hp["layers"], smoothing=ab), grid=sel,
               epochs=epochs_used, inner_val_auprc=val_aps, hist=hist0, hp=hp, models=models,
               names=names, mu=mu, sd=sd)
    return scores, inner, log


# ----------------------------------------------------------------------------- set-up / io
def setup(a, bio):
    if a.threads: torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available())
                       else ("cpu" if a.device == "auto" else a.device))
    set_seed(a.seed)
    ids, idx, A = load_network(f"{a.processed}/high_confidence_ppi.csv")
    n = len(ids); W = transition(A)
    Ab = (A > 0).astype(float).tocsr()
    deg = np.asarray(Ab.sum(axis=0)).ravel()
    Xs = structural_features(ids, A, f"{a.results}/gcn_structural_features.csv", seed=a.seed)
    if bio:
        Xbio, bio_names = load_bio(f"{a.m3}/bio_features.csv", f"{a.m3}/node2vec.npy", ids)
    else:
        Xbio, bio_names = np.zeros((n, 0)), []
    import warnings; warnings.filterwarnings("ignore", message=".*[Ss]parse.*")
    C = A.tocoo()
    adj = torch.sparse_coo_tensor(np.vstack([C.row, C.col]), C.data.astype(np.float32),
                                  (n, n)).coalesce().to_sparse_csr().to(dev)
    ctx = dict(Ab=Ab, deg=deg, W=W, Xs_t=transform_structural(Xs), Xbio=Xbio,
               bio_names=bio_names, adj=adj, dev=dev)
    print(f"network: {n} nodes, {A.nnz // 2} edges | device={dev} | features: {len(STRUCT)} "
          f"structural + {len(bio_names)} bio", flush=True)
    return dict(ids=ids, idx=idx, A=A, n=n, deg=deg, ctx=ctx, dev=dev)


def split_masks(E, a, i):
    seeds = pd.read_csv(f"{a.processed}/splits/split_{i}_seed.csv")["#string_protein_id"]
    tests = pd.read_csv(f"{a.processed}/splits/split_{i}_test.csv")["#string_protein_id"]
    s, t = masks(E["n"], E["idx"], seeds, tests)
    assert not (s & t).any() and s.sum() == len(seeds) and t.sum() == len(tests)
    return s, t


def gene_names(P, raw):
    g = pd.read_csv(f"{P}/final_gene_mapping.csv")
    name = dict(zip(g["#string_protein_id"], g["alias"]))
    f = f"{raw}/9606.protein.info.v12.5.txt.gz"
    if os.path.exists(f):
        pi = pd.read_csv(f, sep="\t")
        name = {**dict(zip(pi["#string_protein_id"], pi["preferred_name"])), **name}
    return name


def write_ranking(E, sc, f_mask, path_scores, path_rank):
    df = pd.DataFrame({"protein_id": E["ids"], "gene": pd.Series(E["ids"]).map(E["names"]).values,
                       "score": sc, "degree": E["deg"].astype(int), "is_seed": f_mask})
    df = df.sort_values("score", ascending=False, kind="stable")
    if path_scores: df.to_csv(path_scores, index=False)
    rk = df[~df.is_seed].reset_index(drop=True)
    rk.insert(0, "rank", rk.index + 1)
    rk[["rank", "protein_id", "gene", "score", "degree"]].to_csv(path_rank, index=False)
    return rk


def to_json(o): return o.item() if hasattr(o, "item") else str(o)


# ----------------------------------------------------------------------------- commands
def run_splits(M, E, a):
    """10-split evaluation: per-split score files, metrics table, run log."""
    R, cfg, n = a.results, M["config"], E["n"]
    os.makedirs(f"{R}/{M['folder']}/per_split", exist_ok=True); os.makedirs(f"{R}/runs", exist_ok=True)
    rows, logs, store, hist, t0 = [], [], {}, None, time.time()
    for i in range(a.n_splits):
        ts = time.time()
        s_mask, t_mask = split_masks(E, a, i)
        S = SeedSet(s_mask, E["ctx"], a, a.seed + i, M["feats"] == "hybrid")
        sc, inner, log = fit(M["feats"], S, E["ctx"], a)
        assert np.isfinite(sc).all() and len(sc) == n
        for _, B in inner:                   # inner validation is drawn from outer seeds only
            assert s_mask[B["vpos"]].all() and not t_mask[B["vpos"]].any()
        rows.append({"split": i, "method": cfg, **evaluate(sc, ~s_mask, t_mask)})
        pd.DataFrame({"protein_id": E["ids"], "score": sc, "is_seed": s_mask, "is_test": t_mask}) \
            .to_csv(f"{R}/{M['folder']}/per_split/{M['prefix']}_split{i}.csv", index=False)
        store[f"scores_{i}"] = sc
        store[f"inner_{i}"] = np.stack([s_ for s_, _ in inner]).astype(np.float32)
        logs.append(dict(split=i, seconds=round(time.time() - ts, 1), selected=log["selected"],
                         inner_val_auprc_per_bag=log["inner_val_auprc"],
                         epochs_per_bag=log["epochs"], grid=log["grid"]))
        if i == 0: hist = log["hist"]
        r = rows[-1]
        print(f"split {i}: AUROC {r['auroc']:.3f}  AUPRC {r['auprc']:.4f}  Recall@500 "
              f"{r['recall@500']:.3f}  selected {log['selected']} ({time.time() - ts:.0f}s)",
              flush=True)
    res = pd.DataFrame(rows)[COLS]
    res.to_csv(f"{R}/runs/{safe(cfg)}_experiment.csv", index=False)
    np.savez_compressed(f"{R}/runs/{safe(cfg)}.npz", protein_id=E["ids"], **store)
    json.dump(dict(config=cfg, model=M, args=vars(a), splits=logs, hist_split0=hist,
                   smoothing_grid=SMOOTH_GRID if M["feats"] == "hybrid" else None),
              open(f"{R}/runs/{safe(cfg)}.json", "w"), indent=1, default=to_json)
    print(f"\n{cfg}, mean ± SD over {a.n_splits} splits ({(time.time() - t0) / 60:.1f} min):")
    for c in METRICS:
        print(f"  {c:<11} {res[c].mean():.4f} ± {res[c].std():.4f}")


def run_final(M, E, a):
    """Final model on all 298 labelled genes: checkpoint, scores and ranking of the non-seeds."""
    R = a.results; n, ids, idx = E["n"], E["ids"], E["idx"]
    os.makedirs(f"{R}/{M['folder']}", exist_ok=True)
    E["names"] = gene_names(a.processed, a.raw)
    lab = pd.read_csv(f"{a.processed}/labelled_genes.csv")
    f_mask = np.zeros(n, bool); f_mask[[idx[x] for x in lab["#string_protein_id"]]] = True
    S = SeedSet(f_mask, E["ctx"], a, a.seed + 999, M["feats"] == "hybrid")
    t = time.time()
    sc, _, log = fit(M["feats"], S, E["ctx"], a, keep_models=True)
    import torch_geometric, sklearn, scipy
    ck = {"config": M["config"], "model": M, "state_dicts": log["models"], "hparams": log["hp"],
          "selected": log["selected"], "selection_grid": log["grid"],
          "epochs_per_bag": log["epochs"], "inner_val_auprc_per_bag": log["inner_val_auprc"],
          "feature_names": log["names"], "scaler_mean": log["mu"], "scaler_std": log["sd"],
          "seed_ids": [ids[j] for j in np.where(f_mask)[0]], "node_ids": list(ids),
          "args": vars(a), "seconds": round(time.time() - t),
          "versions": dict(python=platform.python_version(), torch=torch.__version__,
                           torch_geometric=torch_geometric.__version__,
                           sklearn=sklearn.__version__, scipy=scipy.__version__)}
    torch.save(ck, f"{R}/{M['folder']}/{M['prefix']}_model.pt")
    rk = write_ranking(E, sc, f_mask, f"{R}/{M['folder']}/{M['prefix']}_scores.csv",
                       f"{R}/{M['ranking']}")
    print(f"\nfinal {M['config']} on {f_mask.sum()} genes: selected {log['selected']}, "
          f"epochs per bag {log['epochs']}; top 10 candidates:")
    print(rk.head(10)[["rank", "gene", "score", "degree"]].to_string(index=False))


def cmd_train(a):
    M = MODELS[a.command]
    E = setup(a, M["bio"])
    if not a.skip_splits: run_splits(M, E, a)
    if not a.skip_final: run_final(M, E, a)


def cmd_predict(a):
    ck = torch.load(a.model, weights_only=False)
    M = MODELS[BY_CONFIG[ck["config"]]]
    E = setup(a, M["bio"]); E["names"] = gene_names(a.processed, a.raw)
    seed_mask = np.isin(E["ids"], ck["seed_ids"])
    sf = seed_features(E["ctx"]["Ab"], E["deg"], E["ctx"]["W"], seed_mask) \
        if M["feats"] == "hybrid" else None
    X = feature_matrix(E["ctx"], sf, M["feats"], ck["selected"]["smoothing"])
    x = torch.from_numpy(((X - ck["scaler_mean"]) / ck["scaler_std"]).astype(np.float32))
    adj = E["ctx"]["adj"].cpu(); sc = np.zeros(E["n"])
    for sd in ck["state_dicts"]:
        m = build(ck["hparams"], x.shape[1]); m.load_state_dict(sd)
        sc += predict(m, x, adj) / len(ck["state_dicts"])
    write_ranking(E, sc, seed_mask, a.out, a.out.replace(".csv", "_rankings.csv"))
    print(f"scores written to {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=["standard", "hybrid", "predict"])
    p.add_argument("--skip_splits", action="store_true", help="skip the 10-split evaluation")
    p.add_argument("--skip_final", action="store_true", help="skip the final model")
    p.add_argument("--model", help="predict: checkpoint (.pt)")
    p.add_argument("--out", default="scores.csv", help="predict: output scores file")
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results",
                   help="output folder; also holds the gcn_structural_features.csv cache")
    p.add_argument("--m3", default="data/processed_m3", help="bio features (standard model)")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--n_splits", type=int, default=10)
    p.add_argument("--grid_hidden", type=int, nargs="+", default=[32, 64])
    p.add_argument("--grid_layers", type=int, nargs="+", default=[2, 3])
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
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    cmd_predict(a) if a.command == "predict" else cmd_train(a)
