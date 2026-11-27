"""Build seed/test splits from genetic-evidence genes only.

Reads (Member 1's outputs, unchanged):
  data/processed/sle_genes.csv          cleaned Open Targets table
  data/processed/final_gene_mapping.csv gene symbol -> STRING ID
  data/processed/high_confidence_ppi.csv network (to keep only genes in it)
Writes:
  data/processed/labelled_genes.csv     genes kept as ground truth (+ genetic score, tier)
  data/processed/splits/split_{i}_seed.csv / _test.csv   (repeated 80/20 splits)
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

GENETIC = ["gwasCredibleSets","geneBurden","eva","genomicsEngland",
           "gene2Phenotype","uniprotVariants","orphanet","clingen"]
TIERS = {"strong": 0.45, "core": 0.30, "extended": 0.20}

def genetic_score(row):
    v = sorted(row.values, reverse=True)
    w = [1 / (i + 1) ** 2 for i in range(len(v))]
    return sum(x * y for x, y in zip(v, w)) / sum(w)

def main(a):
    P = a.processed
    genes = pd.read_csv(f"{P}/sle_genes.csv")
    gmap = pd.read_csv(f"{P}/final_gene_mapping.csv")
    ppi = pd.read_csv(f"{P}/high_confidence_ppi.csv")

    ev = genes[GENETIC].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    genes["genetic_score"] = ev.apply(genetic_score, axis=1)
    cut = min(TIERS[t] for t in a.tiers)
    kept = genes[genes.genetic_score >= cut].copy()
    kept["tier"] = np.where(kept.genetic_score >= 0.45, "strong",
                    np.where(kept.genetic_score >= 0.30, "core", "extended"))
    kept = kept[kept.tier.isin(a.tiers)]

    lab = kept.merge(gmap, left_on="symbol", right_on="alias", how="inner")
    in_net = set(ppi.protein1) | set(ppi.protein2)
    lab = lab[lab["#string_protein_id"].isin(in_net)].drop_duplicates("symbol")
    print(f"genes with genetic evidence in tiers {a.tiers}: {len(kept)}")
    print(f"mapped to STRING and present in network: {len(lab)}")
    lab[["symbol","#string_protein_id","genetic_score","tier"]].to_csv(
        f"{P}/labelled_genes.csv", index=False)

    out = f"{P}/splits"; os.makedirs(out, exist_ok=True)
    for i in range(a.n_splits):
        tr, te = train_test_split(lab, test_size=0.2, random_state=a.base_seed + i,
                                  stratify=lab.tier)
        cols = ["symbol","#string_protein_id"]
        tr[cols].to_csv(f"{out}/split_{i}_seed.csv", index=False)
        te[cols].to_csv(f"{out}/split_{i}_test.csv", index=False)
    print(f"wrote {a.n_splits} splits (~{len(tr)} seeds / {len(te)} test) to {out}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--tiers", nargs="+", default=["strong","core","extended"])
    p.add_argument("--n_splits", type=int, default=10)
    p.add_argument("--base_seed", type=int, default=42)
    main(p.parse_args())
