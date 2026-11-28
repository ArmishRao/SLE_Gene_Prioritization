# SLE Gene Prioritization

Disease gene prioritisation for systemic lupus erythematosus (SLE) on the STRING human PPI network
(combined score ≥ 700): classical network propagation (Random Walk with Restart, Member 2) vs.
graph neural networks (GCN, Member 3). Member 1 prepared the gene sets, mappings and network.

## GCN (Member 3)

### Final deliverables
The final, consolidated results are in **[MEMBER3_FINAL_REPORT.md](MEMBER3_FINAL_REPORT.md)**
and `results/final/`. The two primary GCNs were chosen on inner validation with a protocol frozen
in advance:

| primary GCN | configuration | AUROC (10 splits) | AP |
|---|---|---|---|
| standard GCN | `GCN_structural+bio` | 0.679 ± 0.031 | 0.0114 ± 0.0020 |
| hybrid RWR-GCN | `RWR-GCN_hybrid_smoothed` | 0.692 ± 0.046 | 0.0133 ± 0.0028 |

For comparison, RWR reaches 0.650 ± 0.031 and 0.0107 ± 0.0026.

- **Significance:** no primary difference is significant after Holm correction.
- **MLP controls:** feature-matched MLPs perform at least as well as the GCNs.
- **What shared scripts should read:** `results/final/{gcn,hybrid_gcn}_rankings.csv`,
  `results/final/{gcn,hybrid_gcn}_scores.csv` and
  `results/final/per_split/{gcn,hybrid_gcn}_split{i}.csv`.
- **Historical sections:** the v1 sections below (and the v2 files `results/*v2*`) are kept as
  development history and ablations.

### v1 (historical): how to run (from the repo root)

```bash
pip install -r requirements.txt
python src/gcn.py              # 4 model variants x 10 splits + final model (~65 min on a 4-core CPU)
python src/compare_methods.py  # comparison tables, paired tests, degree bias, top-K overlap, figures
python src/gcn_checks.py       # sanity / leakage checks (read-only)
python src/kegg_check.py --ranking results/gcn_rankings.csv --name gcn   # KEGG hsa05322 check
```

- **Device:** `gcn.py` uses `--device auto` (CUDA if available, else CPU).
- **First run:** it also computes the structural features (≈8 min, mostly approximate
  betweenness) and caches them in `results/gcn_structural_features.csv`.
- **Quick test:** `python src/gcn.py --variants RWR-GCN_hybrid --bagging 1 --n_splits 2 --skip_final`.

### Data and graph
- **Network:** `data/processed/high_confidence_ppi.csv`, loaded with `rwr.load_network`, so the
  nodes, node order, edges and edge weights (combined_score/1000, undirected) are exactly those
  used by RWR. That gives 17,525 nodes and 282,864 edges.
- **GraphML:** `data/processed/sle_ppi_graph.graphml` has identical edges and weights, plus
  2,174 isolated nodes (no edges). Those nodes are not part of RWR's network or candidate set,
  so they are excluded to keep the evaluation identical. `gcn_checks.py` verifies this.
- **PyTorch Geometric:** the graph is a weighted sparse adjacency; `GCNConv` adds self-loops and
  applies D^-1/2 (A+I) D^-1/2.
- **Splits:** `data/processed/splits/split_{0..9}_{seed,test}.csv` (238 seeds / 60 test genes
  each).
- **Final model:** all 298 genes in `data/processed/labelled_genes.csv`.
- **Not used:** the old `seed_genes.csv` / `test_genes.csv`.

### v1 model variants (historical)
| method | graph conv. | features | note |
|---|---|---|---|
| `GCN_structural` | yes | degree, weighted degree, log-degree, clustering, PageRank, k-core, approx. betweenness | pure GCN, no seed-derived features |
| `RWR-GCN_hybrid` | yes | structural + seed-neighbour count and fraction + **RWR score** (restart 0.7) | **hybrid RWR-GCN; primary model, fixed a priori** |
| `MLP_structural` | no | as `GCN_structural` | ablation: does convolution add value? |
| `MLP_hybrid` | no | as `RWR-GCN_hybrid` | ablation |

**Architecture.** 2–3 × GCNConv (edge-weighted, symmetric normalisation) → ReLU → dropout 0.5,
followed by a linear output layer giving one logit per node. The MLP replaces GCNConv with Linear.
Training is full-batch with Adam (lr 0.01, weight decay 5e-4) for at most 200 epochs. The sparse
aggregation uses a symmetric matrix product whose backward pass reuses the same matrix. Its
results are identical to stock GCNConv, and it is about 6× faster on CPU.

### Training protocol (per split)
1. **Features.** Structural features are label-free and computed once. Seed-aware features are
   computed from that split's seeds only. All features are log-transformed where heavy-tailed,
   then z-scored.
2. **Positive-unlabeled learning.** Positives are the split's seeds. Each epoch, 5 × #seeds
   negatives are re-sampled at random from the *unlabeled* non-seed nodes. Unlabeled genes are
   not assumed to be non-SLE. Class imbalance is handled with BCEWithLogits, where pos_weight
   balances positives against the sampled negatives.
3. **Inner validation.** 20% of the seeds plus 2,000 random unlabeled nodes. The validation
   seeds are removed from the seed set used to build features for inner training. The
   validation nodes are never used as training negatives.
4. **Hyperparameter selection.** Hidden size {32, 64} × layers {2, 3}, chosen by inner-validation
   AUPRC (log: `results/gcn_hyperparameter_selection.csv`).
5. **Bagging.** 5 models, each with its own inner split, negatives and initialisation. Each is
   early-stopped on its inner-validation AUPRC (checkpoints eligible from epoch 10, patience 30)
   and then refit on all seeds for the selected number of epochs. Their sigmoid scores are
   averaged.
6. **Evaluation.** `evaluate(scores, candidate_mask=~seed_mask, test_mask)`, identical to
   `rwr.py`. Test genes are used only here.
7. **Fresh models.** Every model is newly initialised. Seeds are fixed (global 42, split
   `42+i`, bag `+1000·b`). The configuration, versions and runtime are saved in
   `results/gcn_run_config.json`.

### Leakage controls
- Test genes are never used for features, negative sampling, hyperparameter selection, early
  stopping or tuning. Negatives are sampled from all non-seeds without filtering out test genes.
- **Leave-one-out seed features.** A seed's RWR feature excludes its own restart mass (computed
  with a batched single-seed walk), and its neighbour counts never include itself. Without this,
  seeds score about 500× higher than any held-out gene and the model would learn "is a seed".
  With it, the median log10 RWR feature is −5.26 for both seeds and test genes (split 0).
- Not used as features: `is_known_sle_gene` (GraphML), Open Targets scores, genetic scores and
  tiers.
- The primary model is fixed before evaluation. The KEGG check is external and was not used for
  any modelling decision.

### Outputs (`results/`)
| file | content |
|---|---|
| `gcn_experiment.csv` | split × method rows for the 4 variants + degree + random; exact columns of `rwr_restart_experiment.csv`, empty `restart` |
| `per_split/gcn_split{0..9}.csv` | `protein_id, score, is_seed, is_test` for every node (primary model); read by `src/plot_curves.py` |
| `gcn_split_scores.npz` | per-split scores of all 4 variants |
| `gcn_model.pt` | final bagged model: state_dicts, hyperparameters, selection log, feature names, scaler |
| `gcn_scores.csv` | all 17,525 nodes: `protein_id, gcn_score, degree, gene, is_seed` |
| `gcn_rankings.csv` | 17,227 non-seed candidates: `rank, protein_id, gene, gcn_score, degree, is_seed` |
| `gcn_hyperparameter_selection.csv`, `gcn_run_config.json` | selection log; seeds, architecture, runtime, versions |
| `performance_comparison.csv` | mean ± sd of every metric and top-K hit counts, for all methods |
| `statistical_tests.csv` | paired Wilcoxon + corrected resampled t-test (Nadeau & Bengio) |
| `hub_bias.csv`, `topk_overlap.csv` | degree bias (incl. degree-1 fraction); GCN vs RWR top-K overlap |
| `kegg_gcn.csv` | KEGG hsa05322 enrichment of the GCN ranking (Member 2's script) |
| `figures/` | training/validation curves, ROC/PR, metric boxplots, Recall@K, score vs degree |

`notebooks/gcn_analysis.ipynb` presents all of the above, with an interpretation. It does no
training.

### v1 (historical) results (10 splits, mean ± sd; 60 held-out genes per split)
| method | AUROC | AUPRC | median rank | hits@100 | hits@500 |
|---|---|---|---|---|---|
| RWR-GCN_hybrid | 0.692 ± 0.046 | 0.0146 ± 0.0047 | 4269 | 2.6 | 11.6 |
| GCN_structural | 0.668 ± 0.037 | 0.0095 ± 0.0024 | 4727 | 2.0 | 8.2 |
| MLP_hybrid | 0.691 ± 0.036 | 0.0189 ± 0.0060 | 4287 | 4.6 | 12.3 |
| MLP_structural | 0.592 ± 0.030 | 0.0065 ± 0.0019 | 6788 | 1.6 | 4.0 |
| RWR (restart 0.9) | 0.650 ± 0.031 | 0.0107 ± 0.0026 | 5389 | 2.3 | 9.0 |
| RWR_degnorm (0.5) | 0.667 ± 0.032 | 0.0151 ± 0.0088 | 4804 | 1.9 | 8.7 |
| degree | 0.530 ± 0.025 | 0.0039 ± 0.0004 | 7708 | 0.2 | 1.4 |
| random | 0.492 ± 0.034 | 0.0041 ± 0.0014 | 8512 | 0.4 | 1.5 |

- **RWR-GCN_hybrid vs RWR:** AUROC is higher on 10/10 splits (corrected t-test p = 0.018) and
  AUPRC on 9/10 (p = 0.056).
- **vs RWR_degnorm:** no significant difference.
- **Graph convolution:** it adds value on structural features (GCN vs MLP: AUROC 0.668 vs 0.592,
  p = 0.010) but not on top of the RWR-derived features (MLP_hybrid ≈ RWR-GCN_hybrid).
- **Degree bias:** the GCN's scores are not degree-biased (Spearman ρ 0.04 vs 0.71 for RWR), but
  18 of its top 30 final candidates are degree-1 proteins.
- **Significance tests:** the splits overlap, so the tests are approximate.
- **RWR restart choice:** the restart was selected on outer-test AUROC by Member 2, which makes
  the RWR baseline slightly optimistic.
