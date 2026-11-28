"""Label-free biological node features for the GCN v2 models (Member 3).

Usage (repo root):
  python src/bio_features.py            # downloads HPA data if missing, writes the outputs below

Inputs
  Human Protein Atlas (https://www.proteinatlas.org/about/download), saved in data/external/:
    rna_immune_cell.tsv.zip       nTPM per gene x immune cell type (19 cell types)
    rna_tissue_consensus.tsv.zip  consensus nTPM per gene x tissue
  data/raw/9606.protein.aliases.v12.5.txt.gz  (Ensembl_gene -> STRING id)
  data/raw/9606.protein.info.v12.5.txt.gz     (fallback: gene name -> STRING id)
  data/processed/high_confidence_ppi.csv      (the 17,525-node RWR network, via rwr.load_network)

Outputs (data/processed_m3/; data/processed/ is not touched)
  bio_features.csv   protein_id, immune_<cell> (log1p nTPM), tissue_pc1..20, has_expression_data
                     one row per network node, in rwr.load_network order
  node2vec.npy       (17525, 64) Node2Vec embedding, rows in rwr.load_network order
  node2vec_ids.csv   protein ids of those rows
  bio_features_report.json  coverage, PCA explained variance, Node2Vec settings

Everything here is unsupervised: no SLE labels, seeds, test genes, Open Targets or KEGG data
are read. Missing expression values are imputed with the column median over covered nodes and
flagged with has_expression_data = 0.
"""
import argparse, json, os, sys, time, urllib.request
import numpy as np, pandas as pd, torch
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rwr import load_network                                  # noqa: E402

HPA = "https://www.proteinatlas.org/download/tsv/{}.tsv.zip"
FILES = ("rna_immune_cell", "rna_tissue_consensus")


def download(ext):
    os.makedirs(ext, exist_ok=True)
    for f in FILES:
        path = f"{ext}/{f}.tsv.zip"
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"{path}: present ({os.path.getsize(path) / 1e6:.1f} MB)")
            continue
        print(f"downloading {HPA.format(f)}")
        req = urllib.request.Request(HPA.format(f), headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as out:
                out.write(r.read())
        except Exception as e:                       # never skip silently
            if os.path.exists(path): os.remove(path)
            sys.exit(f"ERROR: download of {f} failed ({e}). Download it manually from "
                     f"https://www.proteinatlas.org/about/download into {ext}/ and re-run.")


def string_map(raw, ids):
    """Ensembl gene id -> STRING ids (network nodes only); STRING preferred name -> STRING id."""
    idset = set(ids)
    al = pd.read_csv(f"{raw}/9606.protein.aliases.v12.5.txt.gz", sep="\t")
    al = al[(al.source == "Ensembl_gene") & al["#string_protein_id"].isin(idset)]
    ens = al.groupby("alias")["#string_protein_id"].apply(list).to_dict()
    info = pd.read_csv(f"{raw}/9606.protein.info.v12.5.txt.gz", sep="\t")
    info = info[info["#string_protein_id"].isin(idset)]
    name = dict(zip(info.preferred_name, info["#string_protein_id"]))
    return ens, name


def to_nodes(mat, ens, name, ids, gene_names):
    """Gene-level matrix (index ENSG) -> node-level matrix (rows = ids); NaN where no data.
    A node matched by several Ensembl genes gets their mean."""
    pos = {p: i for i, p in enumerate(ids)}
    acc = np.zeros((len(ids), mat.shape[1])); cnt = np.zeros(len(ids))
    how = np.array([""] * len(ids), dtype=object)
    for g, row in zip(mat.index, mat.values):
        for p in ens.get(g, []):
            acc[pos[p]] += row; cnt[pos[p]] += 1; how[pos[p]] = "ensembl"
    by_name = dict(zip(gene_names.values, gene_names.index))          # gene name -> ENSG
    for nm, p in name.items():                                         # fallback: gene name
        i = pos[p]
        if cnt[i] == 0 and nm in by_name and by_name[nm] in mat.index:
            acc[i] += mat.loc[by_name[nm]].values; cnt[i] = 1; how[i] = "gene_name"
    out = np.full_like(acc, np.nan)
    out[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0, None]
    return out, how


def node2vec(A, dim, seed, epochs, out_dir, ids, device):
    from torch_geometric.nn import Node2Vec
    torch.manual_seed(seed); np.random.seed(seed)
    C = A.tocoo()
    ei = torch.as_tensor(np.vstack([C.row, C.col]), dtype=torch.long)
    m = Node2Vec(ei, embedding_dim=dim, walk_length=20, context_size=10, walks_per_node=10,
                 p=1.0, q=1.0, num_negative_samples=1, num_nodes=len(ids), sparse=True).to(device)
    g = torch.Generator().manual_seed(seed)
    loader = m.loader(batch_size=128, shuffle=True, generator=g)
    opt = torch.optim.SparseAdam(list(m.parameters()), lr=0.01)
    t = time.time()
    for ep in range(1, epochs + 1):
        m.train(); tot = 0
        for pos_rw, neg_rw in loader:
            opt.zero_grad()
            loss = m.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward(); opt.step(); tot += loss.item()
        print(f"  node2vec epoch {ep}: loss {tot / len(loader):.4f} ({time.time() - t:.0f}s)",
              flush=True)
    emb = m.embedding.weight.detach().cpu().numpy().astype(np.float32)
    np.save(f"{out_dir}/node2vec.npy", emb)
    pd.DataFrame({"protein_id": ids}).to_csv(f"{out_dir}/node2vec_ids.csv", index=False)
    return dict(dim=dim, walk_length=20, context_size=10, walks_per_node=10, p=1.0, q=1.0,
                epochs=epochs, lr=0.01, seed=seed, edge_weights="ignored (unweighted walks)",
                seconds=round(time.time() - t))


def main(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    download(a.external)
    ids, idx, A = load_network(f"{a.processed}/high_confidence_ppi.csv")
    n = len(ids)
    ens, name = string_map(a.raw, ids)

    imm = pd.read_csv(f"{a.external}/rna_immune_cell.tsv.zip", sep="\t")
    tis = pd.read_csv(f"{a.external}/rna_tissue_consensus.tsv.zip", sep="\t")
    gn = pd.concat([imm[["Gene", "Gene name"]], tis[["Gene", "Gene name"]]]) \
        .drop_duplicates("Gene").set_index("Gene")["Gene name"]
    Im = np.log1p(imm.pivot_table(index="Gene", columns="Immune cell", values="nTPM",
                                  aggfunc="mean"))
    Ti = np.log1p(tis.pivot_table(index="Gene", columns="Tissue", values="nTPM", aggfunc="mean"))
    Ti = Ti.fillna(Ti.median())                       # few gene x tissue gaps, if any
    # tissue block reduced by PCA, fitted on ALL HPA genes (unsupervised, no labels)
    pca = PCA(n_components=a.tissue_pcs, random_state=a.seed).fit(Ti.values)
    Tp = pd.DataFrame(pca.transform(Ti.values), index=Ti.index,
                      columns=[f"tissue_pc{i + 1}" for i in range(a.tissue_pcs)])
    Im.columns = ["immune_" + c.replace(" ", "_").replace("-", "_") for c in Im.columns]

    Xi, how_i = to_nodes(Im, ens, name, ids, gn)
    Xt, how_t = to_nodes(Tp, ens, name, ids, gn)
    has = ~(np.isnan(Xi).all(1) & np.isnan(Xt).all(1))
    X = np.column_stack([Xi, Xt])
    med = np.nanmedian(X, axis=0)                     # impute: column median over covered nodes
    miss = np.isnan(X); X[miss] = np.take(med, np.where(miss)[1])
    df = pd.DataFrame(X, columns=list(Im.columns) + list(Tp.columns))
    df.insert(0, "protein_id", ids)
    df["has_expression_data"] = has.astype(int)
    df.to_csv(f"{a.out}/bio_features.csv", index=False)

    cov = dict(
        n_nodes=n,
        immune_covered=int((~np.isnan(Xi).all(1)).sum()),
        tissue_covered=int((~np.isnan(Xt).all(1)).sum()),
        any_covered=int(has.sum()), any_covered_pct=round(100 * has.mean(), 2),
        mapped_via_ensembl=int(((how_i == "ensembl") | (how_t == "ensembl")).sum()),
        mapped_via_gene_name_only=int((((how_i == "gene_name") | (how_t == "gene_name")) &
                                       ~((how_i == "ensembl") | (how_t == "ensembl"))).sum()),
        n_immune_cell_types=Im.shape[1], n_tissues=Ti.shape[1], hpa_genes=len(gn))
    print(f"HPA: {cov['hpa_genes']} genes, {cov['n_immune_cell_types']} immune cell types, "
          f"{cov['n_tissues']} tissues")
    print(f"coverage of the {n} network nodes: {cov['any_covered']} ({cov['any_covered_pct']}%) "
          f"[immune {cov['immune_covered']}, tissue {cov['tissue_covered']}; "
          f"{cov['mapped_via_ensembl']} via Ensembl gene id, "
          f"{cov['mapped_via_gene_name_only']} via gene name only]")
    ev = pca.explained_variance_ratio_
    print(f"tissue PCA: {a.tissue_pcs} components explain {ev.sum():.1%} of variance "
          f"(PC1 {ev[0]:.1%})")

    n2v_path = f"{a.out}/node2vec.npy"
    if os.path.exists(n2v_path) and not a.redo_node2vec:
        print(f"node2vec: cached {n2v_path}"); n2v = None
    else:
        print("node2vec: training (unsupervised, fixed seed)")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n2v = node2vec(A, a.n2v_dim, a.seed, a.n2v_epochs, a.out, ids, dev)
    rep = dict(coverage=cov, tissue_pca=dict(n_components=a.tissue_pcs,
                                             explained_variance_ratio=ev.round(4).tolist(),
                                             total=float(ev.sum()), fitted_on="all HPA genes"),
               imputation="column median over covered network nodes + has_expression_data flag",
               node2vec=n2v, seconds=round(time.time() - t0))
    if n2v is None and os.path.exists(f"{a.out}/bio_features_report.json"):
        rep["node2vec"] = json.load(open(f"{a.out}/bio_features_report.json")).get("node2vec")
    json.dump(rep, open(f"{a.out}/bio_features_report.json", "w"), indent=1)
    print(f"wrote {a.out}/bio_features.csv ({df.shape[1] - 1} columns), node2vec.npy "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--external", default="data/external")
    p.add_argument("--out", default="data/processed_m3")
    p.add_argument("--tissue_pcs", type=int, default=20)
    p.add_argument("--n2v_dim", type=int, default=64)
    p.add_argument("--n2v_epochs", type=int, default=5)
    p.add_argument("--redo_node2vec", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
