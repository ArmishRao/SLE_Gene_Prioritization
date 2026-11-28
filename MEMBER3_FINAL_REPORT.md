# Member 3: final GCN report

**Project.** Disease gene prioritisation for systemic lupus erythematosus (SLE) on a
protein-protein interaction network: classical vs. graph neural network methods.

**Scope of Member 3's contribution.** The standard GCN and the hybrid RWR-GCN, both evaluated
against Member 2's RWR.

## 1. Objective
Can a graph convolutional network, trained on the known SLE genes, rank held-out SLE genes higher
than classical network propagation (RWR) on the same STRING network?

We answer this with two GCNs:
- a **standard GCN**, which uses no seed-derived input features;
- a **hybrid RWR-GCN**, which also receives RWR-derived seed features.

Both are evaluated with the shared protocol of `src/evaluation.py`.

## 2. Data, graph and protocol (shared with RWR)
- **Network.** STRING v12.5 human, combined score ≥ 700, from
  `data/processed/high_confidence_ppi.csv`. It has **17,525 proteins and 282,864 undirected
  edges**, weighted by combined_score/1000.
  - The node order is the one produced by `rwr.load_network`.
  - The GraphML file has the same edges plus 2,174 isolated nodes, which are excluded.
- **Reference genes.** 298 SLE genes with genetic evidence (`labelled_genes.csv`).
- **Splits.** 10 predefined repeated random 80/20 splits (`data/processed/splits/`). Each split
  has **238 training seeds and 60 held-out positives**, and a **candidate universe of 17,287
  proteins** (all non-seeds). Each gene appears in the test set 1–6 times across the splits.
- **Metrics.** `evaluate()` is used unchanged:
  - AUROC and AP (`average_precision_score`);
  - median rank of the held-out genes;
  - precision, recall and hits at K = 50, 100, 200 and 500.

  Unlabeled candidates are treated as negatives *for the metrics only*. They are not confirmed
  non-SLE genes, so precision is a lower bound.
- **Status of the outer splits.** They were examined repeatedly while v1 and v2 were developed.
  All numbers below are **repeated-holdout benchmark results**, not an untouched confirmatory test.

## 3. Models

### Features
| block | definition | used by |
|---|---|---|
| structural (7) | degree; weighted degree; log(1+degree); clustering coefficient; log10 PageRank; k-core; log(1+10⁴·approx. betweenness, k=500) | both |
| bio (104) | 19 HPA immune-cell log1p(nTPM); 20 PCs of HPA tissue log1p(nTPM) (fitted on all HPA genes, unsupervised); has_expression_data; 64-d Node2Vec (unsupervised, seed 42). Missing values → column median. Coverage 99.5%. | standard GCN |
| seed-derived (3) | smoothed seed-neighbour fraction `(cnt + a)/(deg + b)`; log(1+seed-neighbour count); log10 of an RWR score (restart 0.7) from the seed set, **leave-one-out for the seeds themselves** | hybrid GCN |

- **Standardisation.** All features are z-scored. The scaler is stored in the model files.
- **Excluded inputs.** None of the following is used: `is_known_sle_gene`, Open Targets scores,
  genetic scores, tiers, or KEGG membership.

### Standard GCN (`GCN_structural+bio`)
- **Inputs.** Structural + bio features (111). No seed-derived features.
- **Layers.** L × GCNConv (edge-weighted, symmetric normalisation D^-1/2(A+I)D^-1/2) → ReLU →
  dropout 0.5, then a Linear layer giving one logit per node.
- **Final model.** Hidden size 64, 3 layers. Chosen on inner validation from {32, 64} × {2, 3}.

### Hybrid RWR-GCN (`RWR-GCN_hybrid_smoothed`)
- **Inputs.** Structural + seed-derived features (10).
- **Layers.** Same as the standard GCN.
- **Final model.** Hidden size 32, 2 layers.
- **Smoothing.** (a, b) = (0, 5), chosen on inner validation from {(0,0), (0,2), (0,5),
  (0.05,2), (0.05,5)}. On the 10 outer splits, (0, 5) was chosen 7 times.

### Training (both models)
- **Positive-unlabeled (PU) style training.** Positives are the seeds. Every epoch, 5 × #seeds
  nodes are re-sampled from the unlabeled non-seed nodes and used as negatives. The loss is
  class-balanced BCE with pos_weight equal to the ratio of negatives to positives.
- **What this is not.** This is *sampled-unlabeled training*. No formal PU risk estimator (such
  as nnPU) is used, and unlabeled genes are not assumed to be non-SLE genes.
- **Optimiser.** Adam, learning rate 0.01, weight decay 5e-4, at most 200 epochs.
- **Inner validation, per outer split and bag.**
  - The validation set is 20% of the 238 outer seeds plus 2,000 unlabeled nodes.
  - The validation seeds are removed from the seed set used to build features.
  - Validation nodes are never sampled as negatives.
- **Hyperparameters.** Chosen on bag 0's inner-validation AP. Early stopping uses inner AP
  (checkpoints from epoch 10, patience 30).
- **Bagging.** 5 bags, each with its own inner split, negatives and initialisation. Each bag is
  refit on all seeds for its early-stopped number of epochs, and the 5 sigmoid scores are averaged.
- **Seeds.** Global seed 42; split `42+i`; bag `+1000·b`; final model `42+999`.
- **Reproducibility.** Re-running v1 `RWR-GCN_hybrid` and v2 `GCN_structural+bio` with the
  final code reproduced the historical per-split scores **exactly** (maximum difference 0.0).

## 4. Selection of the final configurations
The protocol was frozen beforehand in `results/final/selection_protocol.md`.
- **Criterion.** Mean inner-validation AP over bags 1–4 and the 10 splits.
- **Rule.** Choose the simplest candidate within one Nadeau–Bengio-corrected standard error of
  the best. MLP and APPNP were not eligible.

| family | candidate | inner-val AP | diff to best | corrected SE | selected |
|---|---|---|---|---|---|
| standard | GCN_structural (7 structural) | 0.0789 | 0.0179 | 0.0086 | |
| standard | **GCN_structural+bio** | **0.0969** | — | — | ✔ |
| hybrid | RWR-GCN_hybrid (raw fraction, v1) | 0.0888 | 0.0047 | 0.0019 | |
| hybrid | **RWR-GCN_hybrid_smoothed** (new targeted run) | **0.0935** | — | — | ✔ |
| hybrid | GCN_hybrid+bio (v2) | 0.0921 | 0.0014 | 0.0051 | within 1 SE, but more complex |

- **Earlier finding, kept on record.** In the v2 cross-architecture selection, **MLP_hybrid+bio
  had the highest inner-validation AP (0.118)**, above every GCN. The feature-matched MLP
  controls below (0.124 for MLP_hybrid_smoothed) confirm this: a non-graph MLP fits these
  features at least as well as a GCN.
- **HPA and Node2Vec.** They were always added together, so no improvement can be attributed to
  HPA expression alone.

## 5. Main results (10 splits, mean ± sample SD)
`results/final/performance_comparison.csv`

**Ranking quality**
| method | AUROC | AP | median rank |
|---|---|---|---|
| Random | 0.492 ± 0.034 | 0.0041 ± 0.0014 | 8512 ± 1080 |
| Degree centrality | 0.530 ± 0.025 | 0.0039 ± 0.0004 | 7708 ± 727 |
| RWR, original (restart 0.9) | 0.650 ± 0.031 | 0.0107 ± 0.0026 | 5389 ± 1045 |
| RWR, inner-selected restart | 0.650 ± 0.031 | 0.0107 ± 0.0026 | 5389 ± 1045 |
| RWR_degnorm, original (0.5) | 0.667 ± 0.032 | 0.0151 ± 0.0088 | 4804 ± 1061 |
| RWR_degnorm, inner-selected | 0.665 ± 0.033 | 0.0149 ± 0.0086 | 4877 ± 1057 |
| **Standard GCN** | **0.679 ± 0.031** | 0.0114 ± 0.0020 | 4364 ± 947 |
| **Hybrid RWR-GCN** | **0.692 ± 0.046** | 0.0133 ± 0.0028 | 4216 ± 986 |

**Hits (held-out genes out of 60 found in the top K)**
| method | hits@50 | hits@100 | hits@200 | hits@500 |
|---|---|---|---|---|
| Random | 0.2 | 0.4 | 0.9 | 1.5 |
| Degree centrality | 0.2 | 0.2 | 0.2 | 1.4 |
| RWR, original (restart 0.9) | 1.0 | 2.3 | 3.7 | 9.0 |
| RWR, inner-selected restart | 1.0 | 2.3 | 3.7 | 9.0 |
| RWR_degnorm, original (0.5) | 1.0 | 1.9 | 3.5 | 8.7 |
| RWR_degnorm, inner-selected | 1.0 | 1.9 | 3.2 | 8.8 |
| **Standard GCN** | 1.3 | 2.2 | 4.4 | 10.4 |
| **Hybrid RWR-GCN** | 1.5 | 2.9 | 5.0 | 11.7 |

Precision@K and recall@K (mean ± SD) are in the CSV. For example, the hybrid has precision@100
0.029 ± 0.015 and recall@500 0.195 ± 0.039, against 0.023 ± 0.015 and 0.150 ± 0.035 for RWR.

**Reading.**
- Both GCNs have higher mean AUROC and recall@200–500 than RWR.
- In AP, RWR_degnorm is highest on average (0.0151), but it also has by far the largest spread
  (± 0.0088).
- **No method is better on every metric.** At K = 50–100 the methods recover only 1–3 of the 60
  held-out genes, so those differences are within noise.

## 6. Statistical comparisons
`results/final/statistical_tests.csv`

**Test used.** A paired Nadeau–Bengio corrected resampled t-test over the 10 splits, with
variance factor 1/10 + 60/238.
- *Is it appropriate?* Yes. The splits are repeated random resamples, not K-fold, which is the
  setting this correction was designed for.
- *Are the differences normal?* Shapiro–Wilk on the per-split differences gives p > 0.05 for
  every primary comparison.
- **Correction for multiple testing.** Holm's method over the 12 primary tests (6 comparisons ×
  AUROC/AP). Wilcoxon p-values are also reported, but they ignore the overlap between splits and
  are optimistic.

| primary comparison | metric | mean diff [95% CI] | wins/10 | p | p (Holm) |
|---|---|---|---|---|---|
| Standard GCN vs RWR | AUROC | +0.029 [−0.008, 0.065] | 9 | 0.108 | 1.00 |
| Standard GCN vs RWR | AP | +0.0006 [−0.0014, 0.0027] | 7 | 0.50 | 1.00 |
| Hybrid vs RWR | AUROC | +0.041 [0.009, 0.074] | 10 | **0.018** | 0.21 |
| Hybrid vs RWR | AP | +0.0026 [−0.0017, 0.0070] | 7 | 0.21 | 1.00 |
| Hybrid vs RWR_degnorm | AUROC | +0.027 [−0.003, 0.056] | 9 | 0.075 | 0.83 |
| Hybrid vs RWR_degnorm | AP | −0.0015 [−0.012, 0.009] | 6 | 0.75 | 1.00 |
| Hybrid vs Standard GCN | AUROC | +0.013 [−0.029, 0.054] | 6 | 0.51 | 1.00 |
| Hybrid vs Standard GCN | AP | +0.0020 [−0.0011, 0.0051] | 9 | 0.19 | 1.00 |
| Standard GCN vs MLP (same features) | AUROC | −0.002 [−0.036, 0.031] | 5 | 0.88 | 1.00 |
| Standard GCN vs MLP (same features) | AP | −0.0019 [−0.007, 0.003] | 2 | 0.39 | 1.00 |
| Hybrid GCN vs MLP (same features) | AUROC | +0.000 [−0.035, 0.035] | 4 | 0.997 | 1.00 |
| Hybrid GCN vs MLP (same features) | AP | −0.0083 [−0.020, 0.003] | 2 | 0.14 | 1.00 |

The RWR rows use the inner-selected restart; the comparisons against Member 2's original restart
give the same numbers.

**Interpretation.**
- The hybrid RWR-GCN beats RWR in AUROC on all 10 splits (unadjusted p = 0.018). **After Holm
  correction, no primary comparison is significant.**
- Both GCNs are far better than degree centrality (p ≈ 1e-4).
- The GCNs are not significantly better than their feature-matched MLPs, and in AP the MLPs tend
  to be higher. With 10 overlapping splits and 60 positives per split the tests have low power.
  **Non-significant does not mean equivalent.**

## 7. Degree bias
`results/final/degree_bias.csv` and `figures/degree_diagnostics.png`

| ranking | AUROC | AP | recall@100 | recall@500 | degree-1 in top 30 / 100 (mean over splits) | degree-1 in top 30 / 100 (final ranking) |
|---|---|---|---|---|---|---|
| Hybrid, raw seed fraction (v1) | 0.692 | 0.0146 | 0.043 | 0.193 | 18.2 / 20.7 | **18 / 22** |
| **Hybrid, inner-selected smoothing (primary)** | 0.692 | 0.0133 | 0.048 | 0.195 | 7.5 / 12.8 | **0 / 0** |
| Hybrid + inner-selected degree penalty (sensitivity) | 0.684 | 0.0144 | 0.052 | 0.197 | 0 / 0 | 0 / 0 |
| Standard GCN (primary) | 0.679 | 0.0114 | 0.037 | 0.173 | 0.9 / 3.2 | 0 / 0 |
| Standard GCN + degree penalty (sensitivity) | 0.671 | 0.0112 | 0.035 | 0.175 | 0.3 / 1.5 | 0 / 0 |
| RWR | 0.650 | 0.0107 | 0.038 | 0.150 | 0.8 / 4.8 | 0 / 4 |

- **Where the problem came from.** The raw seed-neighbour fraction gives a degree-1 protein whose
  only partner is a seed the maximum value, 1.0.
- **Smoothing.** Smoothing with b = 5 removes the degree-1 proteins from the final top 100 without
  loss of AUROC (difference −0.0005, p = 0.89). Within individual splits, degree-1 proteins are
  reduced but not eliminated.
- **Degree penalty.** The penalty, `score·(1−exp(−deg/c))` with c chosen on inner recall@100,
  removes them entirely but lowers AUROC by 0.008 (p = 0.28, not significant).
- **Which output is which.** The *unadjusted* rankings are the primary evaluation outputs. The
  penalised rankings are sensitivity analyses, in `results/final/sensitivity/`.
- **A caution.** A degree-1 protein is not biologically irrelevant. It is simply supported by a
  single interaction.
- **Correlation with degree.** Spearman ρ between score and degree is close to 0 for both GCNs
  (0.02–0.04), against 0.71 for RWR.

## 8. Correctness audit
`src/gcn_final_checks.py`; all checks pass. `src/gcn_checks.py` (v1) and
`src/gcn_v2_checks.py` (v2) also pass.
- **Identical inputs across methods.**
  - All methods use 17,525 nodes, 282,864 edges, the same 10 splits (238 / 60 / 17,287), and
    `evaluate()` unchanged.
  - The teammates' files are unchanged (`git status` is clean for `data/processed`, `src/rwr.py`,
    `src/evaluation.py`, `results/rwr_*`, and the other shared scripts).
- **Outer test labels.** They are never used for features, negative sampling, hyperparameter
  selection, early stopping, model selection or the degree rule.
  - Outer test genes stay in the unlabeled pool as unlabeled nodes (53 of 60 in split 0's bag 1).
    Their labels are not read and nothing is filtered on them.
- **Inner validation** comes only from outer training seeds. Seed features are recomputed for
  every inner split without the inner validation seeds (verified).
- **Leave-one-out correction.** The median log10 RWR feature is −5.26 for both training seeds and
  test genes.
- **Indirect self-label signal (not fixed, disclosed).**
  - *Mechanism.* A training seed adds +1 to the seed count of each of its neighbours. A 2–3-layer
    GCN aggregating neighbour features can therefore partly "see" its own label.
  - *Size.* In split 0, the mean seed count of a node's neighbours is 3.46 for training seeds
    (2.46 without their own contribution), against 1.95 for outer test genes.
  - *Effect on results.* This shifts the training distribution only. Inner validation mimics
    test-time conditions (validation seeds are absent from features), and outer test labels are
    never involved, so it does not inflate the reported test metrics. It may make the hybrid
    GCN's training signal partly trivial.
  - *Possible fix.* Recompute features per seed with that seed removed from its neighbours'
    counts. This is expensive and was not done.
- **Node ordering.** Adjacency, features, embeddings, masks, per-split files and score files all
  follow `rwr.load_network` order (asserted). The saved models plus the stored scalers reproduce
  the final scores.
- **Protocol-matched RWR (for coordination with Member 2).**
  - *The issue.* Member 2 chose the RWR restart by mean outer-test AUROC.
  - *The check.* `gcn_final.py rwr` re-chose it per split by inner-validation AUROC over the same
    5 inner splits. RWR got 0.9 on 10/10 splits, giving identical results. RWR_degnorm got
    0.5–0.9 (AUROC 0.665 vs 0.667).
  - *Conclusion.* The bias is negligible, but should be stated in the report. Member 2's files
    are untouched; the protocol-matched numbers are in `results/final/rwr_protocol_matched.csv`.

## 9. Supporting ablations (exploratory)
`results/final/ablation_results.csv` and `figures/ablation_comparison.png`

| method | inner AP | AUROC | AP | hits@100 | hits@500 |
|---|---|---|---|---|---|
| MLP_structural | 0.055 | 0.592 | 0.0065 | 1.6 | 4.0 |
| GCN_structural | 0.079 | 0.668 | 0.0095 | 2.0 | 8.2 |
| MLP_hybrid (raw) | 0.124 | 0.691 | 0.0189 | 4.6 | 12.3 |
| RWR-GCN_hybrid (raw, v1) | 0.089 | 0.692 | 0.0146 | 2.6 | 11.6 |
| MLP_hybrid_smoothed | 0.124 | 0.692 | 0.0217 | 4.8 | 12.6 |
| **RWR-GCN_hybrid_smoothed** | 0.094 | 0.692 | 0.0133 | 2.9 | 11.7 |
| MLP_structural+bio | 0.098 | 0.681 | 0.0133 | 2.3 | 11.4 |
| **GCN_structural+bio** | 0.097 | 0.679 | 0.0114 | 2.2 | 10.4 |
| APPNP_structural+bio | 0.100 | 0.684 | 0.0143 | 2.4 | 11.0 |
| MLP_hybrid+bio | 0.118 | 0.693 | 0.0185 | 3.4 | 12.7 |
| GCN_hybrid+bio | 0.092 | 0.691 | 0.0137 | 2.7 | 12.1 |
| APPNP_hybrid+bio | 0.111 | 0.703 | 0.0156 | 3.4 | 12.7 |
| rank ensemble RWR + degnorm + MLP_hybrid+bio | — | 0.686 | 0.0254 | 4.5 | 12.0 |

- **Graph convolution.** It clearly helps *only* with the 7 structural features (GCN 0.668 vs MLP
  0.592, corrected p = 0.010). With richer features (bio block or seed features) the GCN gives no
  gain over a feature-matched MLP.
- **APPNP and the ensemble** have the highest test numbers. They were not selected and remain
  exploratory.

## 10. Final models and rankings
Each model was trained on all 298 reference genes.
- **Scores files** contain all 17,525 proteins: `protein_id, gene, score, degree, is_seed`.
- **Ranking files** contain the 17,227 non-seed candidates: `rank, protein_id, gene, score,
  degree`.

**Top 20, standard GCN:**
1. CD4
2. IFNG
3. CD8A
4. TNF
5. IL6
6. IL2
7. STAT1
8. CD19
9. IL4
10. IL1B
11. JAK1
12. STAT3
13. CD86
14. IFNA1
15. CXCL10
16. CCL5
17. CCR7
18. SYK
19. JAK3
20. CSF2

**Top 20, hybrid RWR-GCN:**
1. IFNG
2. CD4
3. CD8A
4. JAK1
5. IL6
6. STAT1
7. TNF
8. IL2
9. STAT3
10. IFNA1
11. IL4
12. JAK3
13. IL1B
14. CD19
15. IFNAR1
16. IFNB1
17. IL13
18. CD86
19. IL17A
20. CXCL10

Both lists are dominated by well-connected immune signalling genes (degree 70–365); none is a
degree-1 protein. KEGG and fragmentation validation are deferred to the next stage. The
preliminary KEGG files (`results/kegg_rwr.csv`, `results/archive/v1_gcn/kegg_gcn.csv`,
`results/archive/v2_exploratory/kegg_gcn_v2.csv`) were not used for any decision.

## 11. Files
**Primary outputs (`results/final/`)**
- `gcn_model.pt`, `gcn_scores.csv`, `gcn_rankings.csv`: standard GCN.
- `hybrid_gcn_model.pt`, `hybrid_gcn_scores.csv`, `hybrid_gcn_rankings.csv`: hybrid RWR-GCN.
- `performance_comparison.csv`, `ablation_results.csv`, `statistical_tests.csv`,
  `degree_bias.csv`, `run_config.json`.
- `per_split/gcn_split{0..9}.csv` (standard GCN) and `per_split/hybrid_gcn_split{0..9}.csv`
  (hybrid), with columns `protein_id, score, is_seed, is_test`.
  - To use them with `src/plot_curves.py`, copy one set into `<dir>/per_split/gcn_split*.csv`
    next to the RWR files and run `--results <dir>`.

**Selection and audit**
- `selection_protocol.md`, `model_selection.csv`, `selected.json`, `rwr_protocol_matched.csv`,
  `rwr_inner_selection.csv`, `audit_indirect_label.csv`, and `runs/` (per-configuration logs,
  scores and inner-validation predictions).

**Sensitivity analyses (`sensitivity/`)**
- Degree-penalised rankings, and the raw-fraction hybrid comparator (model, scores, rankings).

**Figures (`figures/`)**
- `roc_curves.png`, `pr_curves.png`, `recall_at_k.png`, `auroc_ap_mean_sd.png`,
  `training_curves.png`, `degree_diagnostics.png`, `ablation_comparison.png`.

**Historical and exploratory files (archived unchanged)**
- `results/archive/v1_gcn/`: v1 round. Its `per_split/gcn_split*.csv` is the v1 raw-fraction hybrid.
- `results/archive/v2_exploratory/`: v2 round (MLP/APPNP/bio/ensemble, KEGG v2, figures).
- `run_config.json` and `model_selection.csv` keep the paths that were in use when they were
  written (`results/gcn_*`). Those files are now in the archive folders, byte-for-byte unchanged.
- Shared scripts should now read `results/final/`.

## 12. Reproduce (from the repo root)
```bash
pip install -r requirements.txt   # pyg-lib wheel: -f https://data.pyg.org/whl/torch-<version>+cpu.html
python src/bio_features.py        # HPA download + Node2Vec -> data/processed_m3/ (~6 min)
python src/gcn.py                 # v1 (historical) -> results/archive/v1_gcn/ (+ structural feature cache)
python src/gcn_v2.py              # v2 (exploratory) -> results/archive/v2_exploratory/
python src/gcn_final.py run --configs RWR-GCN_hybrid_smoothed            # targeted run (~14 min)
python src/gcn_final.py select                                           # frozen 1-SE rule
python src/gcn_final.py rwr                                              # protocol-matched RWR
python src/gcn_final.py run --configs GCN_structural+bio RWR-GCN_hybrid MLP_hybrid_smoothed  # ~34 min
python src/gcn_final.py final                                            # exports + final models
python src/final_report.py                                               # tables, tests, figures
python src/gcn_final_checks.py && python src/gcn_checks.py && python src/gcn_v2_checks.py
python src/gcn_final.py predict --model results/final/hybrid_gcn_model.pt --out scores.csv
```
Everything runs on CPU (4 cores, no GPU), with CUDA used automatically when it is available.

## 13. Limitations
- **The outer splits are not untouched.** They were inspected during v1 and v2 development, so
  the results are a repeated-holdout benchmark.
- **Low statistical power.** There are 10 overlapping splits with 60 positives each. After Holm
  correction no primary difference is significant.
- **Precision is a lower bound.** Unlabeled genes may be unrecognised SLE genes.
- **Indirect self-label exposure** through neighbours' seed features in the hybrid GCN (§8).
- **Inner-validation AP is slightly optimistic,** because it is the early-stopping maximum. This
  applies equally to all candidates.
- **The GCNs do not beat feature-matched MLPs.** The value of the graph convolution is shown only
  for the structural-only feature set.
- **Bio block.** HPA and Node2Vec effects cannot be separated. Node2Vec ignores edge weights.
