# SLE Gene Prioritization

Disease gene prioritisation for systemic lupus erythematosus (SLE) on the STRING human
protein-protein interaction network (combined score ≥ 700): classical network propagation vs. graph
neural networks.

| Member | Contribution |
|---|---|
| Member 1 | Gene sets, identifier mapping and the network |
| Member 2 | Random Walk with Restart (RWR), splits, evaluation, KEGG and fragmentation checks |
| Member 3 | Standard GCN and hybrid RWR-GCN |

## Methods at a glance
| role | method | where |
|---|---|---|
| **Primary** | **RWR**, classical network propagation (Member 2) | `src/rwr.py`, `results/rwr_*` |
| **Primary** | **Standard GCN** (`GCN_structural+bio`): no seed-derived inputs | `results/final/gcn_*` |
| **Primary** | **Hybrid RWR-GCN** (`RWR-GCN_hybrid_smoothed`): GCN plus RWR-derived seed features | `results/final/hybrid_gcn_*` |
| Supporting baseline | Random; degree centrality; degree-normalised RWR (`RWR_degnorm`) | `results/rwr_restart_experiment.csv`, `results/final/performance_comparison.csv` |
| Control | Feature-matched **MLP**: same inputs, no graph convolution. Tests whether convolution adds value. | `results/final/ablation_results.csv` |
| Exploratory | APPNP, the bio-feature variants (HPA expression + Node2Vec), degree penalties, rank ensemble | `results/final/ablation_results.csv`, `results/archive/v2_exploratory/` |

Configuration choices were made only within the GCN family, on inner validation, under a protocol
frozen in advance (`results/final/selection_protocol.md`). MLP and APPNP were never eligible to be
the final model.

## Main results (10 repeated 80/20 splits, mean ± SD; 60 held-out SLE genes per split)
| method | AUROC | AP | median rank | hits@100 | hits@500 |
|---|---|---|---|---|---|
| Random | 0.492 ± 0.034 | 0.0041 ± 0.0014 | 8512 | 0.4 | 1.5 |
| Degree centrality | 0.530 ± 0.025 | 0.0039 ± 0.0004 | 7708 | 0.2 | 1.4 |
| **RWR** (restart 0.9) | 0.650 ± 0.031 | 0.0107 ± 0.0026 | 5389 | 2.3 | 9.0 |
| RWR_degnorm (inner-selected restart) | 0.665 ± 0.033 | 0.0149 ± 0.0086 | 4877 | 1.9 | 8.8 |
| **Standard GCN** | 0.679 ± 0.031 | 0.0114 ± 0.0020 | 4364 | 2.2 | 10.4 |
| **Hybrid RWR-GCN** | 0.692 ± 0.046 | 0.0133 ± 0.0028 | 4216 | 2.9 | 11.7 |

- **Significance.** No primary difference is significant after Holm correction. The best case is
  hybrid vs RWR on AUROC: 10/10 split wins, unadjusted p = 0.018, Holm p = 0.21.
- **MLP controls.** Feature-matched MLPs perform at least as well as the GCNs.
- **Status of the splits.** The 10 splits were examined during development, so these are
  repeated-holdout benchmark results.
- **Full details:** [MEMBER3_FINAL_REPORT.md](MEMBER3_FINAL_REPORT.md).

## Repository structure
```
data/
  raw/                      STRING v12.5, KEGG hsa05322, Open Targets export             (Member 1)
  processed/                network, labelled genes, splits/                             (Members 1-2)
  external/                 HPA RNA downloads used by src/bio_features.py
  processed_m3/             bio_features.csv, node2vec.npy (+ ids)                       (Member 3)
src/
  rwr.py make_splits.py evaluation.py kegg_check.py validation.py
  plot_curves.py plot_restart.py make_rwr_figures.py                                     (Member 2 / shared)
  gcn.py                    GCN model, features, training loop (v1; reused by the final pipeline)
  gcn_v2.py                 smoothing, bio-feature assembly, APPNP, degree rule (reused by the final pipeline)
  bio_features.py           HPA expression + Node2Vec features
  gcn_final.py              FINAL pipeline: run / select / rwr / final / predict
  final_report.py           final tables, statistics, figures
  gcn_final_checks.py       correctness audit of the final deliverables
  compare_methods.py, gcn_checks.py         v1 analysis and checks   (outputs in results/archive/v1_gcn)
  compare_methods_v2.py, gcn_v2_checks.py   v2 analysis and checks   (outputs in results/archive/v2_exploratory)
results/
  rwr_*.csv, fig_*.png, fragmentation_rwr.csv, kegg_rwr.csv, per_split/rwr_split*.csv   (Member 2)
  gcn_structural_features.csv   shared cache of the 7 structural node features
  final/                    FINAL GCN deliverables (see below)
  archive/v1_gcn/           v1 round (historical): models, rankings, tables, figures, per_split/
  archive/v2_exploratory/   v2 round (exploratory): MLP/APPNP/bio/ensemble outputs and figures
notebooks/
  data_preparation.ipynb    (Member 1)
  gcn_analysis.ipynb        v1 analysis (historical; reads results/archive/v1_gcn)
MEMBER3_FINAL_REPORT.md     final GCN report
```

### `results/final/`
| file | content |
|---|---|
| `gcn_model.pt`, `gcn_scores.csv`, `gcn_rankings.csv` | standard GCN: model (weights, hyperparameters, scaler, feature configuration, seed list), scores for all 17,525 proteins, and the ranking of the 17,227 non-seeds |
| `hybrid_gcn_model.pt`, `hybrid_gcn_scores.csv`, `hybrid_gcn_rankings.csv` | the same for the hybrid RWR-GCN |
| `per_split/{gcn,hybrid_gcn}_split{0..9}.csv` | `protein_id, score, is_seed, is_test` for every node and split |
| `performance_comparison.csv` | main table: all metrics (AUROC, AP, median rank, precision/recall/hits @50/100/200/500), mean ± SD |
| `ablation_results.csv` | MLP controls, v1/v2 variants, APPNP, degree penalties, ensemble |
| `statistical_tests.csv` | corrected resampled t-tests, 95% CIs, effect sizes, Holm adjustment |
| `degree_bias.csv` | degree-1 diagnostics, before and after smoothing and penalty |
| `selection_protocol.md`, `model_selection.csv`, `selected.json` | frozen protocol and the inner-validation selection |
| `rwr_protocol_matched.csv`, `rwr_inner_selection.csv` | RWR with the restart chosen on inner validation |
| `audit_indirect_label.csv` | audit diagnostic (indirect self-label exposure) |
| `run_config.json` | seeds, versions, reproducibility checks |
| `runs/` | per-configuration logs, scores and inner-validation predictions |
| `sensitivity/` | degree-penalised rankings; the raw-fraction hybrid comparator |
| `figures/` | ROC, PR, Recall@K, AUROC/AP mean ± SD, training curves, degree diagnostics, ablations |

`run_config.json` and `model_selection.csv` record the paths that were in use when they were
written (`results/gcn_*`, `results/gcn_v2_*`). Those files now live in `results/archive/v1_gcn/`
and `results/archive/v2_exploratory/`, byte-for-byte unchanged.

## Using the final GCN rankings (validation stage)
Member 2's scripts take the ranking file as an argument, and the final rankings have the expected
`rank, protein_id, gene` columns:
```bash
python src/kegg_check.py --ranking results/final/hybrid_gcn_rankings.csv --name hybrid_gcn
python src/kegg_check.py --ranking results/final/gcn_rankings.csv        --name gcn_final
python src/validation.py --ranking results/final/hybrid_gcn_rankings.csv --name hybrid_gcn
python src/validation.py --ranking results/final/gcn_rankings.csv        --name gcn_final
```

`src/plot_curves.py` looks for `<dir>/per_split/{rwr,gcn}_split*.csv`. To plot a final GCN, copy
`results/per_split/rwr_split*.csv` and that model's `results/final/per_split/<model>_split*.csv`
(renamed to `gcn_split*.csv`) into a scratch `<dir>/per_split/`, then run
`python src/plot_curves.py --results <dir>`.

The default `results/per_split/` now contains only RWR files. The v1 hybrid's per-split files are
in `results/archive/v1_gcn/per_split/`.

## Reproduce (from the repo root)
```bash
pip install -r requirements.txt    # pyg-lib wheel: -f https://data.pyg.org/whl/torch-<version>+cpu.html
python src/rwr.py                  # Member 2 (RWR results)
python src/bio_features.py         # HPA + Node2Vec -> data/processed_m3/ (~6 min)
python src/gcn.py                  # v1 (historical) -> results/archive/v1_gcn/ (~65 min)
python src/gcn_v2.py               # v2 (exploratory) -> results/archive/v2_exploratory/ (~77 min)
python src/gcn_final.py run --configs RWR-GCN_hybrid_smoothed
python src/gcn_final.py select
python src/gcn_final.py rwr
python src/gcn_final.py run --configs GCN_structural+bio RWR-GCN_hybrid MLP_hybrid_smoothed
python src/gcn_final.py final
python src/final_report.py
python src/gcn_final_checks.py && python src/gcn_checks.py && python src/gcn_v2_checks.py
python src/gcn_final.py predict --model results/final/hybrid_gcn_model.pt --out scores.csv
```

`compare_methods.py` and `compare_methods_v2.py` regenerate the archived v1 and v2 tables. Every
script runs on CPU and uses CUDA automatically when it is available. Seeds are fixed, and re-runs
reproduce the stored scores exactly.

## Shared data and protocol
- **Network.** `data/processed/high_confidence_ppi.csv` loaded with `rwr.load_network`:
  17,525 proteins, 282,864 undirected edges, weight = combined_score/1000.
  - The GraphML (`sle_ppi_graph.graphml`) has the same edges plus 2,174 isolated nodes, which are
    excluded.
- **Labels.** 298 genetic-evidence SLE genes (`labelled_genes.csv`), split into 10 repeated
  stratified 80/20 splits: 238 seeds and 60 test genes each, 17,287 candidates.
  - The old `seed_genes.csv` / `test_genes.csv` are not used.
- **Evaluation.** `src/evaluation.py` `evaluate()` is shared by all methods. Unlabeled candidates
  count as negatives for the metrics only; they are not confirmed non-SLE genes.
- **GCN training.** PU-style sampled-unlabeled training with class-balanced BCE and 5-model
  bagging. Inner validation is drawn only from training seeds, and seed-derived features are
  leave-one-out.
  - Never used as inputs: `is_known_sle_gene`, Open Targets / genetic scores, KEGG membership.
