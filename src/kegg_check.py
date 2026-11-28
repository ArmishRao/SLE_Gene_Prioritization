"""KEGG hsa05322 (SLE pathway) check for a ranked candidate list.

Question: do the NON-SEED genes of the curated SLE pathway rank higher in our candidate list than
other genes? (Seeds are excluded by construction, so known SLE genes cannot inflate the result.)

Usage (repo root):
  python src/kegg_check.py --ranking results/rwr_rankings.csv --name rwr
Needs: data/raw/kegg_hsa05322.txt  and, for gene names of ALL proteins,
       data/raw/9606.protein.info.v12.5.txt.gz  (falls back to a 'gene' column in the ranking file).
Writes results/kegg_{name}.csv
"""
import argparse, os, re
import numpy as np, pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score

HIST = re.compile(r"^(H1-|H2A|H2B|H3-|H3C|H3Y|H4C|MACROH2A)")

def kegg_symbols(path):
    syms, in_gene = set(), False
    for line in open(path, encoding="utf-8"):
        if line.startswith("GENE"): in_gene = True
        elif line[0] != " ": in_gene = False
        if in_gene:
            m = re.match(r"^(?:GENE)?\s+\d+\s+([^;\s\[]+);", line)
            if m: syms.add(m.group(1))
    return syms

def main(a):
    kegg = kegg_symbols(a.kegg)
    print(f"KEGG hsa05322: {len(kegg)} gene symbols parsed ({sum(bool(HIST.match(s)) for s in kegg)} are histone genes)")
    rk = pd.read_csv(a.ranking)
    if "rank" in rk: rk = rk.sort_values("rank")
    rk = rk.reset_index(drop=True)
    if os.path.exists(a.info):
        info = pd.read_csv(a.info, sep="\t")
        names = dict(zip(info["#string_protein_id"], info["preferred_name"]))
    else:
        print("WARNING: STRING info file not found, using the 'gene' column; names may be incomplete")
        names = dict(zip(rk.protein_id, rk.get("gene", pd.Series(dtype=str))))
    rk["symbol"] = rk.protein_id.map(names)
    lab = pd.read_csv(a.labelled)
    seeds_in_kegg = sorted(set(lab.symbol) & kegg)
    print(f"{len(seeds_in_kegg)} pathway genes are already seeds (excluded from the test): {seeds_in_kegg[:12]}...")

    rows = []
    for tag, keep in [("all pathway genes", lambda s: True), ("without histone genes", lambda s: not HIST.match(s))]:
        sub = rk[rk.symbol.map(lambda s: isinstance(s, str) and (not HIST.match(s) or tag == "all pathway genes"))].reset_index(drop=True) \
              if tag != "all pathway genes" else rk
        is_k = sub.symbol.map(lambda s: isinstance(s, str) and s in kegg and keep(s)).values
        N, M = len(sub), int(is_k.sum())
        auroc = roc_auc_score(is_k, -np.arange(N)) if 0 < M < N else np.nan
        print(f"\n[{tag}] {M} non-seed pathway genes in the network (of {N} candidates); AUROC of pathway membership vs rank = {auroc:.3f}")
        for K in a.ks:
            hits = int(is_k[:K].sum()); exp = K * M / N
            p = hypergeom.sf(hits - 1, N, M, K)
            rows.append({"set": tag, "K": K, "hits": hits, "expected_by_chance": round(exp, 2),
                         "fold_enrichment": round(hits / exp, 2) if exp else np.nan, "hypergeom_p": p,
                         "n_pathway_genes_in_candidates": M, "auroc": auroc})
            print(f"  top {K:>4}: {hits} pathway genes (chance {exp:.1f}), fold {hits/exp if exp else float('nan'):.1f}x, p = {p:.3g}")
    out = pd.DataFrame(rows); out.to_csv(f"{a.results}/kegg_{a.name}.csv", index=False)
    top = rk[rk.symbol.map(lambda s: isinstance(s, str) and s in kegg)].head(15)
    print("\nbest-ranked pathway genes among candidates:")
    print(top[["rank", "symbol"]].to_string(index=False) if "rank" in top else top[["symbol"]])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ranking", default="results/rwr_rankings.csv"); p.add_argument("--name", default="rwr")
    p.add_argument("--kegg", default="data/raw/hsa05322.txt")
    p.add_argument("--info", default="data/raw/9606.protein.info.v12.5.txt.gz")
    p.add_argument("--labelled", default="data/processed/labelled_genes.csv")
    p.add_argument("--results", default="results"); p.add_argument("--ks", type=int, nargs="+", default=[50, 100, 200, 500])
    main(p.parse_args())
