"""Correctness audit for the final GCN deliverables (Member 3). Read-only, except for
results/final/audit_*.csv (the audit's own numbers).

Usage (repo root, after src/gcn_final.py final and src/final_report.py):
  python src/gcn_final_checks.py
Also run src/gcn_checks.py (v1) and src/gcn_v2_checks.py (v2).
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network, transition, masks                       # noqa: E402
from evaluation import evaluate                                        # noqa: E402
import gcn, gcn_v2, gcn_final                                          # noqa: E402
from gcn_final import FINAL, safe, setup, inner_splits, score_with     # noqa: E402

LEAKY = ("is_known_sle_gene", "globalscore", "genetic", "tier", "europepmc", "score_sle",
         "kegg", "hsa05322", "label", "literature", "animal_model", "known_drug")
PROTECTED = ["data/processed", "src/rwr.py", "src/make_splits.py", "src/evaluation.py",
             "src/validation.py", "src/plot_curves.py", "src/plot_restart.py",
             "src/make_rwr_figures.py", "src/kegg_check.py"] + glob.glob("results/rwr_*") + \
            glob.glob("results/per_split/rwr_*")


def ok(m): print(f"PASS  {m}")


def main(a):
    P = a.processed
    # ---- 0. teammates' files and shared evaluation unchanged
    st = subprocess.run(["git", "status", "--porcelain", "--"] + PROTECTED, capture_output=True,
                        text=True).stdout.strip()
    assert st == "", st
    ok("Member 1/2 files, src/evaluation.py and results/rwr_* are unchanged (git status clean)")

    E = setup(a); ids, idx, n, deg = E["ids"], E["idx"], E["n"], E["deg"]
    assert n == 17525 and E["A"].nnz // 2 == 282864
    ok("network: 17,525 proteins, 282,864 weighted edges (rwr.load_network order)")
    sel = json.load(open(f"{FINAL}/selected.json"))
    roles = {"gcn": sel["standard"], "hybrid_gcn": sel["hybrid"]}

    # ---- 1. splits, candidate universe, inner validation from outer seeds only
    lab = set(pd.read_csv(f"{P}/labelled_genes.csv")["#string_protein_id"])
    for i in range(10):
        s, t = gcn_final.split_masks(E, a, i)
        assert set(np.array(ids)[s | t]) == lab
        for inner, vpos in inner_splits(s, a.seed + i, a):
            assert s[vpos].all() and not t[vpos].any() and not (inner & t).any()
            assert inner.sum() == 238 - len(vpos)
    ok("10 splits: 238 seeds / 60 test / 17,287 candidates; inner-validation positives are "
       "drawn only from outer training seeds and never include outer test genes")

    # ---- 2. features: no label-derived inputs; per-inner-split recomputation; LOO
    for r, m in roles.items():
        ck = torch.load(f"{FINAL}/{r}_model.pt", weights_only=False)
        names = ck["feature_names"]
        assert not any(k in x.lower() for k in LEAKY for x in names), names
        assert ck["config"] == m and len(ck["seed_ids"]) == 298
    s0, t0 = gcn_final.split_masks(E, a, 0)
    S = gcn.SeedSet(s0, E["base"], a, a.seed + 0)
    B = S.bags[1]; inner_mask = np.zeros(n, bool); inner_mask[B["inner_pos"]] = True
    ref = gcn.seed_features(E["base"]["Ab"], deg, E["W"], inner_mask)
    assert np.allclose(B["seedfeat"], ref) and not np.allclose(B["seedfeat"], S.full_seedfeat)
    assert set(B["vpos"]).isdisjoint(B["inner_pos"])
    assert np.array_equal(np.sort(B["pool"]), np.setdiff1d(np.where(~s0)[0], B["vunl"]))
    assert t0[B["pool"]].sum() > 0          # test genes are NOT filtered out of the negatives
    sf = S.full_seedfeat
    ok(f"no label-derived feature names; inner-split seed features recomputed without the inner "
       f"validation seeds; negatives = all non-seeds minus inner-val nodes "
       f"({int(t0[B['pool']].sum())} outer test genes remain unlabeled in the pool; no label "
       f"filtering); LOO RWR medians seeds {np.median(sf[s0, 2]):.2f} vs test {np.median(sf[t0, 2]):.2f}")

    # ---- 3. indirect self-label signal via neighbours (diagnostic)
    Ab = E["base"]["Ab"]; cnt = Ab @ s0.astype(float)
    nb_mean_cnt = (Ab @ cnt) / np.maximum(deg, 1)          # mean seed-count of a node's neighbours
    # a seed adds +1 to every neighbour's seed count, so for a seed this mean is inflated by
    # exactly 1 compared with the same node not being a seed ("excluding self" removes it)
    rows = []
    rng = np.random.default_rng(0); rnd = rng.choice(np.where(~s0 & ~t0)[0], 2000, replace=False)
    for grp, msk, own in (("outer training seeds", s0, 1.0), ("outer test genes", t0, 0.0),
                          ("random unlabeled nodes", np.isin(np.arange(n), rnd), 0.0)):
        v = nb_mean_cnt[msk]
        rows.append(dict(group=grp, n=int(msk.sum()), mean_neighbour_seed_count=v.mean(),
                         mean_neighbour_seed_count_excluding_self=(v - own).mean()))
    aud = pd.DataFrame(rows); aud.to_csv(f"{FINAL}/audit_indirect_label.csv", index=False)
    ok("indirect self-label diagnostic written (audit_indirect_label.csv): a training seed raises "
       "each neighbour's seed count by 1, so a 2-hop GCN can partly 'see' its own label; "
       f"mean neighbour seed-count seeds {aud.mean_neighbour_seed_count[0]:.2f} "
       f"(excl. self {aud.mean_neighbour_seed_count_excluding_self[0]:.2f}) vs test genes "
       f"{aud.mean_neighbour_seed_count[1]:.2f}; this affects training only and is mirrored by "
       "inner validation; outer test labels are never involved")

    # ---- 4. per-split exports: format, ordering, re-evaluation, plot_curves compatibility
    for r, m in roles.items():
        ex = pd.read_csv(f"{FINAL}/runs/{safe(m)}_experiment.csv")
        for i in range(10):
            d = pd.read_csv(f"{FINAL}/per_split/{r}_split{i}.csv")
            assert list(d.columns) == ["protein_id", "score", "is_seed", "is_test"]
            assert (d.protein_id.values == np.asarray(ids)).all() and np.isfinite(d.score).all()
            s, t = gcn_final.split_masks(E, a, i)
            assert (d.is_seed.values == s).all() and (d.is_test.values == t).all()
            e = evaluate(d.score.values, ~s, t); row = ex[(ex.split == i) & (ex.method == m)].iloc[0]
            assert np.isclose(e["auroc"], row.auroc) and np.isclose(e["auprc"], row.auprc)
    for r in roles:
        tmp = tempfile.mkdtemp(); os.makedirs(f"{tmp}/per_split")
        for f in glob.glob("results/per_split/rwr_split*.csv"): shutil.copy(f, f"{tmp}/per_split")
        for i in range(10):
            shutil.copy(f"{FINAL}/per_split/{r}_split{i}.csv", f"{tmp}/per_split/gcn_split{i}.csv")
        out = subprocess.run([sys.executable, "src/plot_curves.py", "--results", tmp],
                             capture_output=True, text=True)
        assert out.returncode == 0 and "gcn" in out.stdout, out.stderr[-400:]
        shutil.rmtree(tmp, ignore_errors=True)
    ok("per_split/{gcn,hybrid_gcn}_split{0..9}.csv: protein_id,score,is_seed,is_test for all "
       "17,525 nodes in network order; masks match split files; re-evaluation reproduces the "
       "experiment rows; src/plot_curves.py runs on each (temporary copy)")

    # ---- 5. final scores / rankings / models
    for r, m in roles.items():
        gs = pd.read_csv(f"{FINAL}/{r}_scores.csv")
        assert list(gs.columns) == ["protein_id", "gene", "score", "degree", "is_seed"]
        assert len(gs) == n and set(gs.protein_id) == set(ids) and np.isfinite(gs.score).all()
        assert set(gs[gs.is_seed].protein_id) == lab
        rk = pd.read_csv(f"{FINAL}/{r}_rankings.csv")
        assert list(rk.columns) == ["rank", "protein_id", "gene", "score", "degree"]
        assert len(rk) == 17227 and not (set(rk.protein_id) & lab)
        assert (rk["rank"].values == np.arange(1, 17228)).all() and rk.score.is_monotonic_decreasing
        ck = torch.load(f"{FINAL}/{r}_model.pt", weights_only=False)
        sc = score_with(ck, E)
        ref = gs.set_index("protein_id").score.loc[ids].values
        assert np.abs(sc - ref).max() < 1e-5, np.abs(sc - ref).max()
    ok("final scores (17,525 nodes) and rankings (17,227 non-seeds, all 298 seeds excluded) for "
       "standard and hybrid GCN; saved models + stored scalers reproduce the scores")

    # ---- 6. reproducibility of historical runs
    cfg = json.load(open(f"{FINAL}/run_config.json"))
    for r in cfg["reproducibility"]:
        assert r["max_abs_score_diff"] < 1e-6, r
    if sel["hybrid"] == "RWR-GCN_hybrid":
        v1 = pd.read_csv(f"{a.v1}/gcn_scores.csv").set_index("protein_id").gcn_score.loc[ids].values
        new = pd.read_csv(f"{FINAL}/hybrid_gcn_scores.csv").set_index("protein_id").score.loc[ids].values
        assert np.abs(v1 - new).max() < 1e-6
    ok(f"re-runs reproduce the historical per-split scores exactly: "
       f"{[(r['config'], r['max_abs_score_diff']) for r in cfg['reproducibility']]}")

    # ---- 7. selection used inner-validation logs only
    ms = pd.read_csv(f"{FINAL}/model_selection.csv")
    assert not any(c.startswith(("auroc", "auprc", "precision", "recall", "median")) for c in ms.columns)
    assert set(ms[ms.selected].candidate) == {sel["standard"], sel["hybrid"]}
    ok("model_selection.csv contains only inner-validation quantities; selected = "
       f"{sel['standard']} / {sel['hybrid']}")
    print("\nall final checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k, v in dict(processed="data/processed", results="results", m3="data/processed_m3", v1="results/archive/v1_gcn", v2="results/archive/v2_exploratory",
                     raw="data/raw", device="cpu").items():
        p.add_argument(f"--{k}", default=v)
    for k, v in dict(bagging=5, seed=42, threads=0, val_unlabeled=2000).items():
        p.add_argument(f"--{k}", type=int, default=v)
    p.add_argument("--val_frac", type=float, default=0.2)
    main(p.parse_args())
