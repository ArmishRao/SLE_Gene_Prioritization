"""v1 (historical) GCN prioritisation of SLE genes.  Member 3.
Superseded by src/gcn_final.py for the final models; its functions are reused by gcn_v2.py and
gcn_final.py, so this file must be kept.

Same network (STRING >= 700, node order of rwr.load_network), same 10 seed/test splits and
same evaluation (evaluation.evaluate) as Member 2's RWR, so all numbers are directly comparable.

Usage (repo root):
  python src/gcn.py                         # all 4 model variants x 10 splits + final model
  python src/gcn.py --variants RWR-GCN_hybrid --bagging 1   # quick run of one variant
  python src/gcn.py --device cuda           # GPU (default: cuda if available, else cpu)
Outputs go to --out (results/archive/v1_gcn/); this v1 run is historical. Final models: src/gcn_final.py.

Model variants (identical training protocol, identical inner validation splits):
  GCN_structural   GCN on label-free structural features only (a pure graph model)
  RWR-GCN_hybrid   GCN on structural + seed-derived features, INCLUDING an RWR score.
                   This is a hybrid RWR-GCN, not a method independent of RWR.  (primary model)
  MLP_structural   same features as GCN_structural, no graph convolution
  MLP_hybrid       same features as RWR-GCN_hybrid, no graph convolution
The primary model (used for the final ranking and results/archive/v1_gcn/per_split/gcn_split*.csv) is fixed
in advance (--primary); it is NOT chosen by looking at outer-test performance.

Protocol per split (test genes are never touched until evaluation):
  1. features: structural (label-free, computed once and cached) + seed-aware features from that
     split's seeds only, computed leave-one-out for the seeds themselves.
  2. inner validation: 20% of the seeds + 2000 random unlabeled nodes. Inner-validation seeds are
     removed from the seed set used to build features for inner training.
  3. hyperparameters (hidden size x number of layers) chosen by inner-validation AUPRC.
  4. bagging: B models, each with its own inner split / negatives / init, early-stopped on its
     inner validation set, then refit on all seeds for the selected number of epochs.
     Their sigmoid scores are averaged.
  5. evaluate(scores, candidate_mask=~seed_mask, test_mask) -- identical to rwr.py.
Positive-unlabeled learning: positives = seeds; each epoch negatives are re-sampled at random
from the unlabeled (non-seed) nodes. Unlabeled genes are NOT assumed to be non-SLE genes.
"""
import argparse, json, os, platform, random, sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, rwr, masks          # noqa: E402
from evaluation import evaluate                                # noqa: E402

STRUCT = ["degree", "weighted_degree", "log_degree", "clustering",
          "pagerank", "kcore", "betweenness"]
SEEDF = ["seed_nb_frac", "seed_nb_count", "seed_rwr"]
RWR_RESTART = 0.7
VARIANTS = {"GCN_structural": ("gcn", "structural"),
            "RWR-GCN_hybrid": ("gcn", "hybrid"),
            "MLP_structural": ("mlp", "structural"),
            "MLP_hybrid": ("mlp", "hybrid")}
RWR_COLS = ["split", "method", "restart", "n_candidates", "n_test", "auroc", "auprc",
            "median_rank", "precision@50", "recall@50", "precision@100", "recall@100",
            "precision@200", "recall@200", "precision@500", "recall@500"]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def zscore(X):
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    return ((X - mu) / sd).astype(np.float32), mu, sd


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
    G = nx.from_scipy_sparse_array(A)                 # node i == ids[i]; edge attr "weight"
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


def self_return(W, seed_idx, restart, tol=1e-10, max_iter=1000):
    """p_s(s) for each seed s: probability mass a single-seed walk from s puts back on s.
    Same iteration as rwr.rwr, all seeds at once (one column per seed)."""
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
    """Features derived from the seed set only (never from test genes). Returns log-transformed,
    unstandardised [frac, log1p(count), log10(rwr)].

    Leave-one-out for the seeds themselves: a seed's RWR score excludes its own restart mass and
    its neighbour counts never include itself (no self-loops), so a seed looks like a held-out
    disease gene would. Without this, seeds get ~500x the RWR score of any other node and the
    model would learn "is a seed" instead of "looks like an SLE gene".
    """
    seed_idx = np.where(seed_mask)[0]; k = len(seed_idx)
    cnt = Ab @ seed_mask.astype(float)
    frac = cnt / np.maximum(deg, 1)
    p = rwr(W, seed_idx, restart)                      # = mean of the k single-seed walks
    p_loo = p.copy()
    p_loo[seed_idx] = (k * p[seed_idx] - self_return(W, seed_idx, restart)) / (k - 1)
    return np.column_stack([frac, np.log1p(cnt), np.log10(np.maximum(p_loo, 0) + 1e-12)])


def transform_structural(Xs):
    X = Xs.copy()
    X[:, STRUCT.index("pagerank")] = np.log10(X[:, STRUCT.index("pagerank")] + 1e-12)
    X[:, STRUCT.index("betweenness")] = np.log1p(X[:, STRUCT.index("betweenness")] * 1e4)
    return X


def assemble(Xs_t, Xseed, which):
    """Standardised feature matrix for a feature set ('structural' or 'hybrid')."""
    X = Xs_t if which == "structural" else np.column_stack([Xs_t, Xseed])
    names = STRUCT if which == "structural" else STRUCT + SEEDF
    Z, mu, sd = zscore(X)
    return Z, names, mu, sd


# ----------------------------------------------------------------------------- model
class _SymSpMM(torch.autograd.Function):
    """adj @ x whose backward reuses adj. Valid because the GCN-normalised adjacency
    D^-1/2 (A+I) D^-1/2 is symmetric. Avoids torch's slow CSR transpose in backward
    (~6x faster on CPU); outputs/gradients identical to stock GCNConv up to float rounding."""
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
        """PyG GCNConv (same weights, edge-weighted symmetric normalisation, self-loops);
        only the sparse aggregation kernel is replaced by _SymSpMM."""
        def message_and_aggregate(self, adj_t, x):
            return _SymSpMM.apply(adj_t, x)
    return SymGCNConv


class NodeScorer(nn.Module):
    """L x (GCNConv | Linear) -> ReLU -> dropout, then Linear -> one logit per node."""
    def __init__(self, d_in, hidden, layers, dropout, conv=True):
        super().__init__()
        Conv = _conv_cls() if conv else None
        dims = [d_in] + [hidden] * layers
        self.conv = conv
        self.layers = nn.ModuleList(
            Conv(dims[i], dims[i + 1], cached=True, normalize=True) if conv
            else nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, adj):
        for l in self.layers:
            x = l(x, adj) if self.conv else l(x)
            x = F.dropout(F.relu(x), self.dropout, self.training)
        return self.out(x).squeeze(-1)


def train_model(x, adj, pos, pool, hp, seed, epochs, dev, val=None, patience=30,
                min_epochs=20, warmup=10):
    """PU training on positives `pos`; negatives re-sampled every epoch from `pool`.
    val=(val_pos, val_unl): early stopping on inner-validation AUPRC, returns best epoch.
    val=None: train exactly `epochs` epochs. A fresh model is created on every call."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    m = NodeScorer(x.shape[1], hp["hidden"], hp["layers"], hp["dropout"],
                   conv=(hp["model"] == "gcn")).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    n_neg = min(hp["neg_ratio"] * len(pos), len(pool))
    # class-imbalance handling: pos_weight makes positives and sampled negatives weigh equally
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / len(pos), device=dev))
    y = torch.cat([torch.ones(len(pos)), torch.zeros(n_neg)]).to(dev)
    pos_t = torch.as_tensor(pos, device=dev)
    if val is not None:
        vidx = torch.as_tensor(np.concatenate(val), device=dev)
        vy_np = np.r_[np.ones(len(val[0])), np.zeros(len(val[1]))]
        vy = torch.as_tensor(vy_np, dtype=torch.float32, device=dev)
        vloss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(len(val[1]) / len(val[0]), device=dev))
    hist, best, best_ep, best_state, bad = [], -1.0, 1, None, 0
    for ep in range(1, epochs + 1):
        m.train(); opt.zero_grad()
        neg = torch.as_tensor(rng.choice(pool, n_neg, replace=False), device=dev)
        out = m(x, adj)
        loss = lossf(out[torch.cat([pos_t, neg])], y)
        loss.backward(); opt.step()
        rec = {"epoch": ep, "train_loss": loss.item()}
        if val is not None:
            m.eval()
            with torch.no_grad():
                o = m(x, adj)[vidx]
            rec["val_loss"] = vloss(o, vy).item()
            rec["val_auprc"] = average_precision_score(vy_np, o.cpu().numpy())
            # checkpoints are eligible only after a short warm-up: with ~48 inner-validation
            # positives the AUPRC is noisy, and a near-untrained epoch-1 model could win by chance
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
    elif val is not None:                              # stopped before warm-up ended
        best_ep, best = len(hist), hist[-1]["val_auprc"]
    return m, (best_ep if val is not None else epochs), best, hist


@torch.no_grad()
def predict(m, x, adj):
    m.eval()
    return torch.sigmoid(m(x, adj)).cpu().numpy().astype(float)


# ----------------------------------------------------------------------------- one seed set
class SeedSet:
    """Everything that depends on one seed set (one split, or the final 298 genes):
    full-seed features and, per bag, the inner validation split and its inner features.
    Inner splits depend only on (base_seed, bag), so all variants share them (paired)."""
    def __init__(self, seed_mask, ctx, a, base_seed):
        self.mask = seed_mask
        seeds = np.where(seed_mask)[0]
        unl = np.where(~seed_mask)[0]
        self.seeds, self.unl = seeds, unl
        self.full_seedfeat = seed_features(ctx["Ab"], ctx["deg"], ctx["W"], seed_mask)
        self.bags = []
        for b in range(a.bagging):
            sb = base_seed + 1000 * b
            rng = np.random.default_rng(sb)
            vpos = rng.choice(seeds, max(1, int(round(a.val_frac * len(seeds)))), replace=False)
            inner = seed_mask.copy(); inner[vpos] = False
            vunl = rng.choice(unl, min(a.val_unlabeled, len(unl) // 4), replace=False)
            self.bags.append(dict(
                seed=sb, vpos=vpos, vunl=vunl, inner_pos=np.where(inner)[0],
                pool=np.setdiff1d(unl, vunl),               # negatives never from inner-val
                seedfeat=seed_features(ctx["Ab"], ctx["deg"], ctx["W"], inner)))


def fit_variant(variant, S, ctx, a, keep_models=False):
    """Hyperparameter selection on inner validation (bag 0) + bagged PU fit + refit.
    Returns averaged scores and a log dict."""
    model, feats = VARIANTS[variant]
    dev, adj = ctx["dev"], ctx["adj"]
    to_t = lambda z: torch.from_numpy(z).to(dev)
    x_full, names, mu, sd = assemble(ctx["Xs_t"], S.full_seedfeat, feats)
    x_full = to_t(x_full)
    base = dict(model=model, dropout=a.dropout, lr=a.lr, weight_decay=a.weight_decay,
                neg_ratio=a.neg_ratio)
    grid = [dict(base, hidden=h, layers=l) for l in a.grid_layers for h in a.grid_hidden]

    # -- hyperparameter selection: inner-validation AUPRC on bag 0 (no test genes involved)
    b0 = S.bags[0]
    x_in0 = to_t(assemble(ctx["Xs_t"], b0["seedfeat"], feats)[0])
    sel = []
    for hp in grid:
        _, ep, vap, hist = train_model(x_in0, adj, b0["inner_pos"], b0["pool"], hp, b0["seed"],
                                       a.epochs, dev, (b0["vpos"], b0["vunl"]),
                                       a.patience, a.min_epochs, a.warmup)
        sel.append(dict(hidden=hp["hidden"], layers=hp["layers"], val_auprc=vap,
                        best_epoch=ep, hist=hist))
    k = int(np.argmax([s["val_auprc"] for s in sel]))
    hp = grid[k]

    scores, models, epochs_used, val_aps = np.zeros(len(S.mask)), [], [], []
    for bi, B in enumerate(S.bags):
        if bi == 0:                                    # reuse the selection run of bag 0
            ep, vap, hist0 = sel[k]["best_epoch"], sel[k]["val_auprc"], sel[k]["hist"]
        else:
            x_in = to_t(assemble(ctx["Xs_t"], B["seedfeat"], feats)[0])
            _, ep, vap, _ = train_model(x_in, adj, B["inner_pos"], B["pool"], hp, B["seed"],
                                        a.epochs, dev, (B["vpos"], B["vunl"]),
                                        a.patience, a.min_epochs, a.warmup)
        # refit on ALL seeds (features from all seeds) for the early-stopped epoch count
        m, _, _, _ = train_model(x_full, adj, S.seeds, S.unl, hp, B["seed"] + 1, ep, dev)
        scores += predict(m, x_full, adj) / len(S.bags)
        epochs_used.append(ep); val_aps.append(vap)
        if keep_models: models.append({k_: v.cpu() for k_, v in m.state_dict().items()})
    log = dict(selected=dict(hidden=hp["hidden"], layers=hp["layers"]),
               grid=[{k_: v for k_, v in s.items() if k_ != "hist"} for s in sel],
               epochs=epochs_used, inner_val_auprc=val_aps, hist=hist0, hp=hp,
               models=models, names=names, mu=mu, sd=sd)
    return scores, log


# ----------------------------------------------------------------------------- outputs
def plot_training(hist, title, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h.epoch, h.train_loss, color="#257de0", lw=2, label="training (seeds vs sampled unlabeled)")
    ax[0].plot(h.epoch, h.val_loss, "--", color="#f47230", lw=2, label="inner validation")
    ax[0].set(title="Class-balanced BCE loss", xlabel="epoch", ylabel="loss")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(h.epoch, h.val_auprc, color="#f47230", lw=2)
    be = int(h.val_auprc.idxmax())
    ax[1].axvline(h.epoch[be], color="#9c9c9c", ls="--", lw=1)
    ax[1].annotate(f"early-stopping epoch {h.epoch[be]}", (h.epoch[be], h.val_auprc[be]),
                   xytext=(6, -12), textcoords="offset points", fontsize=8, color="#444")
    ax[1].set(title="Inner-validation AUPRC (held-out seeds vs unlabeled)", xlabel="epoch",
              ylabel="AUPRC")
    for x in ax:
        x.grid(alpha=0.25, lw=0.6); x.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def gene_names(P, raw):
    g = pd.read_csv(f"{P}/final_gene_mapping.csv")
    name = dict(zip(g["#string_protein_id"], g["alias"]))
    f = f"{raw}/9606.protein.info.v12.5.txt.gz"
    if os.path.exists(f):
        pi = pd.read_csv(f, sep="\t")
        name = {**dict(zip(pi["#string_protein_id"], pi["preferred_name"])), **name}
    return name


def main(a):
    t_start = time.time()
    if a.threads: torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available())
                       else ("cpu" if a.device == "auto" else a.device))
    set_seed(a.seed)
    P, R, O = a.processed, a.results, a.out
    os.makedirs(f"{O}/figures", exist_ok=True); os.makedirs(f"{O}/per_split", exist_ok=True)
    variants = a.variants
    assert a.primary in VARIANTS

    ids, idx, A = load_network(f"{P}/high_confidence_ppi.csv")   # same graph + order as RWR
    W = transition(A); n = len(ids)
    Ab = (A > 0).astype(float).tocsr()
    deg = np.asarray(Ab.sum(axis=0)).ravel()
    print(f"network: {n} nodes, {A.nnz // 2} edges | device={dev} | variants={variants}")
    Xs = structural_features(ids, A, f"{R}/gcn_structural_features.csv", seed=a.seed)
    # PyG graph: weighted adjacency (combined_score/1000) as torch CSR; GCNConv adds self-loops
    # and applies D^-1/2 (A+I) D^-1/2 itself (normalize=True). Row/col i == ids[i].
    import warnings; warnings.filterwarnings("ignore", message=".*[Ss]parse.*")
    C = A.tocoo()
    adj = torch.sparse_coo_tensor(np.vstack([C.row, C.col]), C.data.astype(np.float32),
                                  (n, n)).coalesce().to_sparse_csr().to(dev)
    ctx = dict(Ab=Ab, deg=deg, W=W, Xs_t=transform_structural(Xs), adj=adj, dev=dev)

    rows, sel_rows, split_scores, runtimes = [], [], {}, []
    for i in range(a.n_splits):
        t = time.time()
        seeds = pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"]
        tests = pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"]
        s_mask, t_mask = masks(n, idx, seeds, tests)
        assert not (s_mask & t_mask).any(), "seed/test overlap"
        assert s_mask.sum() == len(seeds) and t_mask.sum() == len(tests), "gene not in network"
        cand = ~s_mask
        S = SeedSet(s_mask, ctx, a, a.seed + i)          # built from seeds only
        msg = []
        for v in variants:
            tv = time.time()
            sc, log = fit_variant(v, S, ctx, a)
            assert np.isfinite(sc).all() and len(sc) == n
            split_scores[f"{v}__split_{i}"] = sc
            rows.append({"split": i, "method": v, "restart": np.nan, **evaluate(sc, cand, t_mask)})
            for g in log["grid"]:
                sel_rows.append({"split": i, "method": v, **g,
                                 "selected": (g["hidden"], g["layers"]) ==
                                 (log["selected"]["hidden"], log["selected"]["layers"])})
            runtimes.append({"split": i, "method": v, "seconds": time.time() - tv,
                             "epochs_per_bag": log["epochs"],
                             "inner_val_auprc_per_bag": log["inner_val_auprc"], **log["selected"]})
            if v == a.primary:
                pd.DataFrame({"protein_id": ids, "score": sc, "is_seed": s_mask,
                              "is_test": t_mask}).to_csv(f"{O}/per_split/gcn_split{i}.csv",
                                                         index=False)
                if i == 0:
                    plot_training(log["hist"], f"{v}, split 0, bag 0 (selected: hidden "
                                  f"{log['selected']['hidden']}, {log['selected']['layers']} layers)",
                                  f"{O}/figures/gcn_training_curve.png")
            msg.append(f"{v}={rows[-1]['auroc']:.3f}")
        rows.append({"split": i, "method": "degree", "restart": np.nan,
                     **evaluate(deg, cand, t_mask)})
        rng = np.random.default_rng(i)                        # identical to rwr.py
        rows.append({"split": i, "method": "random", "restart": np.nan,
                     **evaluate(rng.random(n), cand, t_mask)})
        print(f"split {i} AUROC: {' '.join(msg)} ({time.time() - t:.0f}s)", flush=True)

    res = pd.DataFrame(rows)[RWR_COLS]                 # exact column order of rwr_restart_experiment.csv
    ref = f"{R}/rwr_restart_experiment.csv"
    if os.path.exists(ref):
        assert list(pd.read_csv(ref, nrows=0).columns) == RWR_COLS
    res.to_csv(f"{O}/gcn_experiment.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(f"{O}/gcn_hyperparameter_selection.csv", index=False)
    np.savez_compressed(f"{O}/gcn_split_scores.npz", protein_id=ids, **split_scores)

    final_log = None
    if not a.skip_final:
        # final ranking model: primary variant trained on ALL 298 labelled genes
        tf = time.time()
        lab = pd.read_csv(f"{P}/labelled_genes.csv")
        f_mask = np.zeros(n, bool)
        f_mask[[idx[x] for x in lab["#string_protein_id"] if x in idx]] = True
        S = SeedSet(f_mask, ctx, a, a.seed + 999)
        sc, log = fit_variant(a.primary, S, ctx, a, keep_models=True)
        torch.save({"variant": a.primary, "state_dicts": log["models"], "hparams": log["hp"],
                    "selected": log["selected"], "selection_grid": log["grid"],
                    "epochs_per_bag": log["epochs"], "feature_names": log["names"],
                    "scaler_mean": log["mu"], "scaler_std": log["sd"],
                    "rwr_restart_for_feature": RWR_RESTART, "args": vars(a),
                    "node_ids": list(ids), "n_seeds": int(f_mask.sum())},
                   f"{O}/gcn_model.pt")
        name = gene_names(P, a.raw)
        df = pd.DataFrame({"protein_id": ids, "gcn_score": sc, "degree": deg})
        df["gene"] = df.protein_id.map(name)
        df["is_seed"] = f_mask
        df = df.sort_values("gcn_score", ascending=False, kind="stable")
        df[["protein_id", "gcn_score", "degree", "gene", "is_seed"]].to_csv(
            f"{O}/gcn_scores.csv", index=False)
        rk = df[~df.is_seed].reset_index(drop=True)
        rk.insert(0, "rank", rk.index + 1)
        rk[["rank", "protein_id", "gene", "gcn_score", "degree", "is_seed"]].to_csv(
            f"{O}/gcn_rankings.csv", index=False)
        final_log = dict(variant=a.primary, selected=log["selected"], epochs=log["epochs"],
                         grid=log["grid"], seconds=time.time() - tf)
        print(f"\nfinal run ({a.primary}): {f_mask.sum()} seeds, selected {log['selected']}, "
              f"epochs per bag {log['epochs']}; top 10 non-seed candidates:")
        print(rk[["rank", "gene", "gcn_score", "degree"]].head(10).to_string(index=False))

    import torch_geometric, sklearn, scipy, networkx
    cfg = dict(args=vars(a), device=str(dev), primary=a.primary,
               variants={v: dict(model=VARIANTS[v][0], features=VARIANTS[v][1]) for v in variants},
               features=dict(structural=STRUCT, seed_aware=SEEDF, rwr_restart=RWR_RESTART,
                             seed_feature_leave_one_out=True),
               architecture="L x GCNConv(edge-weighted, sym-normalised, self-loops) -> ReLU -> "
                            "dropout; Linear -> 1 logit (MLP: GCNConv replaced by Linear)",
               random_seeds=dict(global_seed=a.seed, split_i_base=f"{a.seed}+i",
                                 bag_b=f"base+1000*b (inner split, negatives, init); refit +1",
                                 final_base=a.seed + 999, random_baseline="default_rng(i) as rwr.py"),
               runtime_seconds=dict(total=time.time() - t_start), per_split_runtime=runtimes,
               final=final_log,
               versions=dict(python=platform.python_version(), torch=torch.__version__,
                             torch_geometric=torch_geometric.__version__,
                             sklearn=sklearn.__version__, scipy=scipy.__version__,
                             networkx=networkx.__version__, platform=platform.platform()))
    with open(f"{O}/gcn_run_config.json", "w") as f:
        json.dump(cfg, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    cols = ["auroc", "auprc", "precision@100", "recall@100", "recall@500", "median_rank"]
    g = res.groupby("method", sort=False)[cols]
    summ = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
    print(f"\nmean ± std over {a.n_splits} splits  (total {time.time() - t_start:.0f}s)")
    print(summ.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results",
                   help="read: rwr_restart_experiment.csv, gcn_structural_features.csv (cache)")
    p.add_argument("--out", default="results/archive/v1_gcn", help="write: v1 outputs (historical archive)")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--n_splits", type=int, default=10)
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--primary", default="RWR-GCN_hybrid",
                   help="variant used for the final ranking and per_split files (fixed a priori)")
    p.add_argument("--grid_hidden", type=int, nargs="+", default=[32, 64])
    p.add_argument("--grid_layers", type=int, nargs="+", default=[2, 3])
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--min_epochs", type=int, default=20, help="never stop before this epoch")
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--warmup", type=int, default=10,
                   help="earliest epoch eligible as early-stopping checkpoint")
    p.add_argument("--neg_ratio", type=int, default=5)
    p.add_argument("--bagging", type=int, default=5)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--val_unlabeled", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--skip_final", action="store_true")
    main(p.parse_args())
