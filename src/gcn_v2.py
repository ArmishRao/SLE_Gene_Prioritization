"""GCN v2 (Member 3, EXPLORATORY): bio node features, APPNP, smoothed seed fraction, degree-1 fix.
Outputs are archived in results/archive/v2_exploratory/. Functions are reused by gcn_final.py,
so this file must be kept.

Same network (rwr.load_network, 17,525 nodes), same 10 splits, same evaluation.evaluate and the
same inner-validation protocol / leakage controls as src/gcn.py (functions imported from there;
gcn.py is not modified). Writes only *_v2 outputs; the v1 results are left untouched.

Usage (repo root, after src/bio_features.py):
  python src/gcn_v2.py --quick --out <scratch dir>   # 2 splits x 2 bags, smoke test
  python src/gcn_v2.py                               # full run -> results/archive/v2_exploratory/

Variants (all use the label-free "bio" block: 19 HPA immune-cell log1p nTPM, 20 tissue PCs,
has_expression_data, 64-d Node2Vec; plus the 7 structural features of gcn.py):
  GCN_structural+bio, MLP_structural+bio, APPNP_structural+bio   (no seed-derived features)
  GCN_hybrid+bio, MLP_hybrid+bio, APPNP_hybrid+bio   (+ smoothed seed-neighbour fraction,
                                                      seed-neighbour count, LOO RWR score)
APPNP: MLP (2 hidden layers) -> 1 logit -> personalised-PageRank propagation, K=10,
alpha in {0.1, 0.2, 0.5}.

Everything below is chosen on inner validation only (20% of the split's seeds + 2000 unlabeled
nodes; the outer test genes are used only by evaluate()):
  * seed-fraction smoothing (cnt + a) / (deg + b), (a, b) in SMOOTH_GRID (hybrid variants;
    chosen first with the default architecture, then the architecture grid is searched)
  * hidden size / layers / APPNP alpha (inner AUPRC, bag 0)
  * early-stopping epoch (per bag)
  * the "main" v2 variant: best mean inner-validation AUPRC over the splits (bags >= 1, which
    were not used for hyperparameter selection)
  * the degree rule for the ranking (none / min degree 2 / score*(1-exp(-deg/c))): inner
    recall@100 of the held-out inner seeds among all non-inner-training nodes (tie-break:
    inner AUPRC; remaining ties -> the simplest rule, listed first)
Extra evaluated methods: "<main>+degfix" (rule chosen on each split's inner validation) and
"Ensemble_RWR+degnorm+<main>" (rank average over candidates of RWR, RWR_degnorm, main).
"""
import argparse, json, os, platform, sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, rwr, masks                       # noqa: E402
from evaluation import evaluate                                             # noqa: E402
import gcn                                                                  # noqa: E402
from gcn import (STRUCT, SEEDF, RWR_COLS, set_seed, zscore, structural_features,  # noqa: E402
                 transform_structural, _SymSpMM, NodeScorer, predict, plot_training,
                 gene_names, SeedSet)

VARIANTS = {"GCN_structural+bio": ("gcn", "structural"),
            "MLP_structural+bio": ("mlp", "structural"),
            "APPNP_structural+bio": ("appnp", "structural"),
            "GCN_hybrid+bio": ("gcn", "hybrid"),
            "MLP_hybrid+bio": ("mlp", "hybrid"),
            "APPNP_hybrid+bio": ("appnp", "hybrid")}
SMOOTH_GRID = [(0.0, 0.0), (0.0, 2.0), (0.0, 5.0), (0.05, 2.0), (0.05, 5.0)]   # (0,0) = raw frac
DEG_RULES = [("none", None), ("mindeg2", None), ("penalty", 1.0), ("penalty", 2.0),
             ("penalty", 5.0)]
APPNP_K, APPNP_MLP_LAYERS = 10, 2


# ----------------------------------------------------------------------------- features
def load_bio(path_csv, path_n2v, ids):
    b = pd.read_csv(path_csv).set_index("protein_id")
    assert set(b.index) == set(ids), "bio_features.csv does not cover the network nodes"
    b = b.loc[ids]
    n2v_ids = pd.read_csv(path_n2v.replace(".npy", "_ids.csv")).protein_id.values
    assert (n2v_ids == np.asarray(ids)).all(), "node2vec rows not in rwr.load_network order"
    E = np.load(path_n2v)
    names = list(b.columns) + [f"n2v_{i}" for i in range(E.shape[1])]
    return np.column_stack([b.values.astype(float), E.astype(float)]), names


def smooth_frac(seedfeat, deg, ab):
    """(seed-neighbour count + a) / (degree + b); (0, 0) reproduces gcn.seed_features' frac."""
    a_, b_ = ab
    cnt = np.expm1(seedfeat[:, 1])                    # gcn.seed_features stores log1p(count)
    return (cnt + a_) / np.maximum(deg + b_, 1e-12)


def assemble(ctx, seedfeat, feats, ab):
    X = [ctx["Xs_t"], ctx["Xbio"]]
    names = STRUCT + ctx["bio_names"]
    if feats == "hybrid":
        sf = seedfeat.copy(); sf[:, 0] = smooth_frac(seedfeat, ctx["deg"], ab)
        X.append(sf); names = names + SEEDF
    Z, mu, sd = zscore(np.column_stack(X))
    return Z, names, mu, sd


# ----------------------------------------------------------------------------- models
def _appnp_cls():
    from torch_geometric.nn import APPNP

    class SymAPPNP(APPNP):
        """PyG APPNP (gcn-normalised A+I, x <- (1-alpha) A x + alpha h, K steps); only the sparse
        aggregation kernel is swapped for the symmetric one of gcn.py (same result, faster)."""
        def message_and_aggregate(self, adj_t, x):
            return _SymSpMM.apply(adj_t, x)
    return SymAPPNP


class APPNPScorer(nn.Module):
    """MLP (APPNP_MLP_LAYERS hidden layers) -> 1 logit per node -> APPNP propagation."""
    def __init__(self, d_in, hidden, dropout, alpha, K=APPNP_K):
        super().__init__()
        self.mlp = NodeScorer(d_in, hidden, APPNP_MLP_LAYERS, dropout, conv=False)
        self.prop = _appnp_cls()(K=K, alpha=alpha, cached=True)

    def forward(self, x, adj):
        return self.prop(self.mlp(x, adj).unsqueeze(-1), adj).squeeze(-1)


def build(hp, d_in):
    if hp["model"] == "appnp":
        return APPNPScorer(d_in, hp["hidden"], hp["dropout"], hp["alpha"], hp["K"])
    return NodeScorer(d_in, hp["hidden"], hp["layers"], hp["dropout"], conv=hp["model"] == "gcn")


def train(x, adj, pos, pool, hp, seed, epochs, dev, val=None, patience=30, min_epochs=20,
          warmup=10):
    """gcn.train_model with a model factory (identical PU loss, negative re-sampling, early
    stopping on inner-validation AUPRC with warm-up)."""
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


# ----------------------------------------------------------------------------- degree rule
def apply_rule(s, deg, rule):
    kind, c = rule
    if kind == "none": return s
    if kind == "mindeg2": return np.where(deg < 2, s - 2.0, s)    # scores in (0,1): all below
    return s * (1 - np.exp(-deg / c))


def rule_name(rule):
    return rule[0] if rule[1] is None else f"{rule[0]}_c{rule[1]:g}"


def choose_rule(inner, deg, n):
    """inner: list of (scores of the inner model on all nodes, bag dict). Scored like the outer
    protocol: candidates = all nodes except the inner training seeds, positives = inner-val seeds.
    Returns (rule, table)."""
    rows = []
    for rule in DEG_RULES:
        rec, ap = [], []
        for s, B in inner:
            cand = np.ones(n, bool); cand[B["inner_pos"]] = False
            y = np.zeros(n, bool); y[B["vpos"]] = True
            sc = apply_rule(s, deg, rule)[cand]; yy = y[cand]
            top = np.argsort(-sc, kind="stable")[:100]
            rec.append(yy[top].sum() / yy.sum()); ap.append(average_precision_score(yy, sc))
        rows.append({"rule": rule_name(rule), "inner_recall@100": float(np.mean(rec)),
                     "inner_auprc": float(np.mean(ap))})
    k = max(range(len(rows)), key=lambda i: (round(rows[i]["inner_recall@100"], 12),
                                             round(rows[i]["inner_auprc"], 12), -i))
    for i, r in enumerate(rows): r["selected"] = i == k
    return DEG_RULES[k], rows


# ----------------------------------------------------------------------------- one variant
def fit_variant(variant, S, ctx, a, keep_models=False):
    model, feats = VARIANTS[variant]
    dev, adj = ctx["dev"], ctx["adj"]
    to_t = lambda z: torch.from_numpy(z).to(dev)
    base = dict(model=model, dropout=a.dropout, lr=a.lr, weight_decay=a.weight_decay,
                neg_ratio=a.neg_ratio)
    if model == "appnp":
        grid = [dict(base, hidden=h, layers=APPNP_MLP_LAYERS, alpha=al, K=APPNP_K)
                for al in a.grid_alpha for h in a.grid_hidden]
    else:
        grid = [dict(base, hidden=h, layers=l) for l in a.grid_layers for h in a.grid_hidden]
    b0 = S.bags[0]
    run = lambda x, hp, B: train(x, adj, B["inner_pos"], B["pool"], hp, B["seed"], a.epochs, dev,
                                 (B["vpos"], B["vunl"]), a.patience, a.min_epochs, a.warmup)
    sel, cache = [], {}

    def trial(hp, ab, stage):
        key = (tuple(sorted((k, v) for k, v in hp.items())), ab)
        if key not in cache:
            x = to_t(assemble(ctx, b0["seedfeat"], feats, ab)[0])
            m, ep, vap, hist = run(x, hp, b0)
            cache[key] = dict(ep=ep, vap=vap, hist=hist, inner=predict(m, x, adj))
        r = cache[key]
        sel.append(dict(stage=stage, hidden=hp["hidden"], layers=hp["layers"],
                        alpha=hp.get("alpha", np.nan), smooth_a=ab[0] if ab else np.nan,
                        smooth_b=ab[1] if ab else np.nan, val_auprc=r["vap"], best_epoch=r["ep"]))
        return r

    # stage 1 (hybrid only): seed-fraction smoothing with the default architecture
    ab = None
    if feats == "hybrid":
        res = [trial(grid[0], g, "smoothing") for g in SMOOTH_GRID]
        ab = SMOOTH_GRID[int(np.argmax([r["vap"] for r in res]))]
        for r, g in zip(sel[-len(SMOOTH_GRID):], SMOOTH_GRID): r["selected"] = g == ab
    # stage 2: architecture grid with the chosen smoothing
    n0 = len(sel)
    res = [trial(hp, ab, "architecture") for hp in grid]
    k = int(np.argmax([r["vap"] for r in res]))
    hp = grid[k]
    for i, r in enumerate(sel[n0:]): r["selected"] = i == k

    x_full, names, mu, sd = assemble(ctx, S.full_seedfeat, feats, ab)
    x_full = to_t(x_full)
    scores, inner, models, epochs_used, val_aps = np.zeros(len(S.mask)), [], [], [], []
    for bi, B in enumerate(S.bags):
        if bi == 0:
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
    sel_hp = dict(hidden=hp["hidden"], layers=hp["layers"], alpha=hp.get("alpha"),
                  smoothing=ab)
    return scores, inner, dict(selected=sel_hp, grid=sel, epochs=epochs_used,
                               inner_val_auprc=val_aps, hist=hist0, hp=hp, models=models,
                               names=names, mu=mu, sd=sd)


def rank_average(score_list, cand):
    out = np.zeros(len(cand))
    out[cand] = np.mean([rankdata(s[cand]) for s in score_list], axis=0)
    return out


# ----------------------------------------------------------------------------- main
def main(a):
    t_start = time.time()
    if a.quick: a.n_splits, a.bagging = 2, 2
    if a.threads: torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available())
                       else ("cpu" if a.device == "auto" else a.device))
    set_seed(a.seed)
    P, R, O = a.processed, a.results, a.out
    FIG = f"{O}/figures"; os.makedirs(FIG, exist_ok=True)
    variants = a.variants

    ids, idx, A = load_network(f"{P}/high_confidence_ppi.csv")
    W = transition(A); n = len(ids)
    Ab = (A > 0).astype(float).tocsr()
    deg = np.asarray(Ab.sum(axis=0)).ravel()
    deg_w = np.asarray(A.sum(axis=0)).ravel()
    Xs = structural_features(ids, A, f"{R}/gcn_structural_features.csv", seed=a.seed)
    Xbio, bio_names = load_bio(f"{a.m3}/bio_features.csv", f"{a.m3}/node2vec.npy", ids)
    print(f"network: {n} nodes, {A.nnz // 2} edges | device={dev} | splits={a.n_splits} "
          f"bags={a.bagging} | features: {len(STRUCT)} structural + {len(bio_names)} bio "
          f"(+{len(SEEDF)} seed-derived for hybrids)", flush=True)
    import warnings; warnings.filterwarnings("ignore", message=".*[Ss]parse.*")
    C = A.tocoo()
    adj = torch.sparse_coo_tensor(np.vstack([C.row, C.col]), C.data.astype(np.float32),
                                  (n, n)).coalesce().to_sparse_csr().to(dev)
    ctx = dict(Ab=Ab, deg=deg, W=W, Xs_t=transform_structural(Xs), Xbio=Xbio,
               bio_names=bio_names, adj=adj, dev=dev)

    # RWR restarts exactly as compare_methods.py (Member 2's choice)
    rwr_res = pd.read_csv(f"{R}/rwr_restart_experiment.csv")
    best_r = {m: rwr_res[rwr_res.method == m].groupby("restart").auroc.mean().idxmax()
              for m in ("RWR", "RWR_degnorm")}

    rows, sel_rows, rule_rows, split_scores, runtimes = [], [], [], {}, []
    inner_auprc = {v: [] for v in variants}
    fixed, rules, cands, tmasks, rwr_sc = {}, {}, {}, {}, {}
    hist_s0 = {}
    for i in range(a.n_splits):
        t = time.time()
        seeds = pd.read_csv(f"{P}/splits/split_{i}_seed.csv")["#string_protein_id"]
        tests = pd.read_csv(f"{P}/splits/split_{i}_test.csv")["#string_protein_id"]
        s_mask, t_mask = masks(n, idx, seeds, tests)
        assert not (s_mask & t_mask).any() and s_mask.sum() == len(seeds) == 238
        cand = ~s_mask; cands[i], tmasks[i] = cand, t_mask
        S = SeedSet(s_mask, ctx, a, a.seed + i)           # identical inner splits to gcn.py
        msg = []
        for v in variants:
            tv = time.time()
            sc, inner, log = fit_variant(v, S, ctx, a)
            assert np.isfinite(sc).all() and len(sc) == n
            split_scores[f"{v}__split_{i}"] = sc
            rows.append({"split": i, "method": v, "restart": np.nan,
                         **evaluate(sc, cand, t_mask)})
            for g in log["grid"]: sel_rows.append({"split": i, "method": v, **g})
            rule, rtab = choose_rule(inner, deg, n)
            for r in rtab: rule_rows.append({"split": i, "method": v, **r})
            fixed[(v, i)], rules[(v, i)] = apply_rule(sc, deg, rule), rule_name(rule)
            ia = log["inner_val_auprc"]
            inner_auprc[v].append(float(np.mean(ia[1:] if len(ia) > 1 else ia)))
            runtimes.append({"split": i, "method": v, "seconds": round(time.time() - tv, 1),
                             "epochs_per_bag": log["epochs"], "inner_val_auprc_per_bag": ia,
                             "degree_rule": rules[(v, i)], **log["selected"]})
            if i == 0: hist_s0[v] = (log["hist"], log["selected"])
            msg.append(f"{v}={rows[-1]['auroc']:.3f}")
        p = rwr(W, np.where(s_mask)[0], best_r["RWR"])
        q = rwr(W, np.where(s_mask)[0], best_r["RWR_degnorm"]) / np.sqrt(np.maximum(deg_w, 1e-12))
        rwr_sc[i] = (p, q)
        for m, s in (("RWR", p), ("RWR_degnorm", q)):     # must reproduce Member 2's numbers
            ref = rwr_res[(rwr_res.method == m) & (rwr_res.restart == best_r[m]) &
                          (rwr_res.split == i)].iloc[0]
            e = evaluate(s, cand, t_mask)
            assert np.isclose(e["auroc"], ref.auroc) and np.isclose(e["auprc"], ref.auprc), m
        rows.append({"split": i, "method": "degree", "restart": np.nan,
                     **evaluate(deg, cand, t_mask)})
        rng = np.random.default_rng(i)
        rows.append({"split": i, "method": "random", "restart": np.nan,
                     **evaluate(rng.random(n), cand, t_mask)})
        print(f"split {i} AUROC: {' '.join(msg)} ({time.time() - t:.0f}s, "
              f"elapsed {(time.time() - t_start) / 60:.1f} min)", flush=True)

    # ---- main variant: best mean inner-validation AUPRC (no test data involved)
    mean_inner = {v: float(np.mean(inner_auprc[v])) for v in variants}
    main_v = max(mean_inner, key=mean_inner.get)
    print("\nmean inner-validation AUPRC (bags >= 1) per variant:")
    for v in sorted(mean_inner, key=mean_inner.get, reverse=True):
        print(f"  {v:<22} {mean_inner[v]:.4f}{'   <- main' if v == main_v else ''}")
    ens_name = f"Ensemble_RWR+degnorm+{main_v}"
    for i in range(a.n_splits):
        sc = split_scores[f"{main_v}__split_{i}"]
        f = fixed[(main_v, i)]
        split_scores[f"{main_v}+degfix__split_{i}"] = f
        rows.append({"split": i, "method": f"{main_v}+degfix", "restart": np.nan,
                     **evaluate(f, cands[i], tmasks[i])})
        e = rank_average([rwr_sc[i][0], rwr_sc[i][1], sc], cands[i])
        split_scores[f"{ens_name}__split_{i}"] = e
        rows.append({"split": i, "method": ens_name, "restart": np.nan,
                     **evaluate(e, cands[i], tmasks[i])})

    res = pd.DataFrame(rows)[RWR_COLS]
    assert list(pd.read_csv(f"{R}/rwr_restart_experiment.csv", nrows=0).columns) == RWR_COLS
    res.to_csv(f"{O}/gcn_v2_experiment.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(f"{O}/gcn_v2_hyperparameter_selection.csv", index=False)
    pd.DataFrame(rule_rows).to_csv(f"{O}/gcn_v2_degree_rule_selection.csv", index=False)
    pd.DataFrame([{"method": v, "mean_inner_val_auprc": mean_inner[v],
                   "sd_over_splits": float(np.std(inner_auprc[v], ddof=1)) if a.n_splits > 1
                   else np.nan, "main": v == main_v, **{f"split_{i}": x for i, x in
                                                        enumerate(inner_auprc[v])}}
                  for v in variants]).to_csv(f"{O}/gcn_v2_main_selection.csv", index=False)
    h, s_ = hist_s0[main_v]
    plot_training(h, f"{main_v}, split 0, bag 0 (selected: {s_})",
                  f"{FIG}/gcn_v2_training_curve.png")

    # ---- final model: main variant on all 298 labelled genes
    final_log = None
    final_raw = None
    if not a.skip_final:
        tf = time.time()
        lab = pd.read_csv(f"{P}/labelled_genes.csv")
        f_mask = np.zeros(n, bool)
        f_mask[[idx[x] for x in lab["#string_protein_id"] if x in idx]] = True
        S = SeedSet(f_mask, ctx, a, a.seed + 999)
        sc, inner, log = fit_variant(main_v, S, ctx, a, keep_models=True)
        rule, rtab = choose_rule(inner, deg, n)
        for r in rtab: rule_rows.append({"split": "final", "method": main_v, **r})
        pd.DataFrame(rule_rows).to_csv(f"{O}/gcn_v2_degree_rule_selection.csv", index=False)
        final_raw, final = sc, apply_rule(sc, deg, rule)
        torch.save({"variant": main_v, "state_dicts": log["models"], "hparams": log["hp"],
                    "selected": log["selected"], "selection_grid": log["grid"],
                    "epochs_per_bag": log["epochs"], "feature_names": log["names"],
                    "scaler_mean": log["mu"], "scaler_std": log["sd"],
                    "degree_rule": rule_name(rule), "degree_rule_table": rtab,
                    "args": vars(a), "node_ids": list(ids), "n_seeds": int(f_mask.sum())},
                   f"{O}/gcn_v2_model.pt")
        name = gene_names(P, a.raw)
        df = pd.DataFrame({"protein_id": ids, "gcn_score": final, "degree": deg})
        df["gene"] = df.protein_id.map(name); df["is_seed"] = f_mask
        df = df.sort_values("gcn_score", ascending=False, kind="stable")
        df[["protein_id", "gcn_score", "degree", "gene", "is_seed"]].to_csv(
            f"{O}/gcn_v2_scores.csv", index=False)
        rk = df[~df.is_seed].reset_index(drop=True)
        rk.insert(0, "rank", rk.index + 1)
        rk[["rank", "protein_id", "gene", "gcn_score", "degree", "is_seed"]].to_csv(
            f"{O}/gcn_v2_rankings.csv", index=False)
        final_log = dict(variant=main_v, selected=log["selected"], epochs=log["epochs"],
                         degree_rule=rule_name(rule), degree_rule_table=rtab,
                         seconds=round(time.time() - tf))
        print(f"\nfinal run ({main_v}): selected {log['selected']}, epochs {log['epochs']}, "
              f"degree rule {rule_name(rule)}; top 10:")
        print(rk[["rank", "gene", "gcn_score", "degree"]].head(10).to_string(index=False))
    extra = {} if final_raw is None else {"final_raw": final_raw}
    np.savez_compressed(f"{O}/gcn_v2_split_scores.npz", protein_id=ids, **split_scores, **extra)

    import torch_geometric, sklearn, scipy
    cfg = dict(args=vars(a), device=str(dev), main=main_v, main_selection=mean_inner,
               main_selection_rule="max mean inner-validation AUPRC over splits (bags >= 1)",
               ensemble=ens_name, rwr_restarts=best_r,
               variants={v: dict(model=VARIANTS[v][0], features=VARIANTS[v][1])
                         for v in variants},
               features=dict(structural=STRUCT, bio=bio_names, seed_aware=SEEDF,
                             smoothing_grid=SMOOTH_GRID, rwr_restart=gcn.RWR_RESTART,
                             seed_feature_leave_one_out=True),
               degree_rules=[rule_name(r) for r in DEG_RULES],
               appnp=dict(K=APPNP_K, mlp_layers=APPNP_MLP_LAYERS, grid_alpha=a.grid_alpha),
               per_split_runtime=runtimes, final=final_log,
               runtime_seconds=round(time.time() - t_start),
               versions=dict(python=platform.python_version(), torch=torch.__version__,
                             torch_geometric=torch_geometric.__version__,
                             sklearn=sklearn.__version__, scipy=scipy.__version__,
                             platform=platform.platform()))
    with open(f"{O}/gcn_v2_run_config.json", "w") as f:
        json.dump(cfg, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    cols = ["auroc", "auprc", "median_rank", "recall@100", "recall@500"]
    g = res.groupby("method", sort=False)[cols]
    print(f"\nmean ± sd over {a.n_splits} splits")
    print((g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)).to_string())
    print(f"\ntotal elapsed: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--results", default="results", help="read: RWR results, structural cache")
    p.add_argument("--out", default="results/archive/v2_exploratory",
                   help="write: *_v2 outputs (exploratory, archived)")
    p.add_argument("--m3", default="data/processed_m3")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--quick", action="store_true", help="2 splits x 2 bags (smoke test)")
    p.add_argument("--n_splits", type=int, default=10)
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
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
    p.add_argument("--skip_final", action="store_true")
    main(p.parse_args())
