# SLE Gene Prioritization

Disease gene prioritisation for systemic lupus erythematosus (SLE) on the STRING human
protein-protein interaction network (combined score ≥ 700): classical network propagation (RWR)
vs. graph convolutional networks (GCN).

| Member | Contribution |
|---|---|
| Member 1 | Gene sets, identifier mapping and the network |
| Member 2 | Random Walk with Restart (RWR), splits, evaluation, KEGG and fragmentation checks |
| Member 3 | Standard GCN and hybrid RWR-GCN |

## Methods
| role | method | code | results |
|---|---|---|---|
| **Primary** | **RWR**, classical network propagation | `src/rwr.py` | `results/rwr_*`, `results/rwr/` |
| **Primary** | **Standard GCN** (`GCN_structural+bio`): structural + HPA expression + Node2Vec features, no seed-derived input | `src/gcn.py standard` | `results/gcn/`, `results/gcn_rankings.csv` |
| **Primary** | **Hybrid RWR-GCN** (`RWR-GCN_hybrid_smoothed`): structural + seed-derived features, including a leave-one-out RWR score | `src/gcn.py hybrid` | `results/hybrid_gcn/` |
| Baseline | Random ranking; degree only (rank by number of interactions) | `src/rwr.py` | `results/rwr_restart_experiment.csv` |

## Evaluation
Three metrics, computed by `src/evaluation.py` `evaluate()` for every method:

| metric | meaning |
|---|---|
| **AUROC** | probability that a held-out SLE gene is ranked above a random unlabeled candidate (0.5 = chance) |
| **AUPRC** | average precision over the ranking; sensitive to the top of the list (chance ≈ 60 / 17,287 = 0.0035) |
| **Recall@500** | fraction of the 60 held-out SLE genes found in the top 500 candidates |

## Main results (10 repeated 80/20 splits, mean ± SD; 60 held-out SLE genes per split)
| method | AUROC | AUPRC | Recall@500 |
|---|---|---|---|
| Random | 0.492 ± 0.034 | 0.0041 ± 0.0014 | 0.025 ± 0.018 |
| Degree only | 0.530 ± 0.025 | 0.0039 ± 0.0004 | 0.023 ± 0.023 |
| **RWR** (restart 0.9) | 0.650 ± 0.031 | 0.0107 ± 0.0026 | 0.150 ± 0.035 |
| **Standard GCN** | 0.679 ± 0.031 | 0.0114 ± 0.0020 | 0.173 ± 0.034 |
| **Hybrid RWR-GCN** | 0.692 ± 0.046 | 0.0133 ± 0.0028 | 0.195 ± 0.039 |

- **Significance.** No difference between the primary methods is significant after Holm
  correction. The best case is hybrid vs RWR on AUROC: 10/10 split wins, unadjusted p = 0.018,
  Holm p = 0.21. The Holm values in `results/comparison/statistical_tests.csv` were computed over
  the original 12 primary tests; rows for comparisons no longer reported were removed, and the
  values were not recomputed.
- **Status of the splits.** The 10 splits were examined during development, so these are
  repeated-holdout benchmark results.

## Repository structure
```
data/
  raw/            STRING v12.5, KEGG hsa05322, Open Targets export                     (Member 1)
  processed/      network, labelled genes, splits/, sle_ppi_graph.graphml (Cytoscape)  (Members 1-2)
  external/       HPA RNA downloads used by src/bio_features.py
  processed_m3/   bio_features.csv, node2vec.npy (+ ids): standard GCN inputs           (Member 3)
src/
  evaluation.py        shared metrics: AUROC, AUPRC, Recall@500
  make_splits.py       the 10 seed/test splits
  rwr.py               RWR restart experiment, baselines, final RWR ranking
  plot_restart.py, make_rwr_figures.py, plot_curves.py    figures
  plot_comparison.py   comparison figures (AUROC/AUPRC/Recall@500, Recall@K) from saved scores
  kegg_check.py        KEGG SLE pathway check for any ranking
  validation.py        network fragmentation check for any ranking
  bio_features.py      HPA expression + Node2Vec features for the standard GCN
  gcn.py               standard GCN and hybrid RWR-GCN: training, evaluation, final model, predict
notebooks/
  data_preparation.ipynb   (Member 1)
results/
  rwr_*.csv, fig_*.png, kegg_*.csv, fragmentation_*.csv, gcn_rankings.csv   top-level results
  gcn_structural_features.csv   cache of the 7 structural node features (made by src/gcn.py)
  rwr/          RWR per-split scores; restart chosen on inner validation
  gcn/          standard GCN model, scores, per-split scores
  hybrid_gcn/   hybrid RWR-GCN model, rankings, scores, per-split scores
  comparison/   cross-method tables and figures
  runs/         per-model metrics per split, training logs, model-selection protocol
```

### `results/` subfolders
| path | content |
|---|---|
| `rwr/per_split/rwr_split{0..9}.csv` | RWR `protein_id, score, degree, is_seed, is_test` for every node and split |
| `rwr/rwr_inner_selection.csv`, `rwr/rwr_protocol_matched.csv` | RWR with the restart chosen on inner validation |
| `gcn/gcn_model.pt`, `gcn/gcn_scores.csv` | standard GCN: model (weights, hyperparameters, scaler, seed list) and scores for all 17,525 proteins. The ranking of the non-seeds is `results/gcn_rankings.csv` |
| `gcn/per_split/gcn_split{0..9}.csv` | `protein_id, score, is_seed, is_test` for every node and split |
| `hybrid_gcn/hybrid_gcn_{model.pt,scores.csv,rankings.csv}` | the same for the hybrid RWR-GCN |
| `hybrid_gcn/per_split/hybrid_gcn_split{0..9}.csv` | per-split scores |
| `gcn/gcn_rankings_degree_adjusted.csv`, `hybrid_gcn/hybrid_gcn_rankings_degree_adjusted.csv`, `hybrid_gcn/hybrid_gcn_comparator_*` | stored sensitivity outputs (degree-penalised rankings; raw-fraction hybrid). Not produced by the current code |
| `comparison/performance_comparison.csv` | main table: AUROC, AUPRC, Recall@500, mean ± SD |
| `comparison/statistical_tests.csv` | corrected resampled t-tests, 95% CIs, effect sizes, Holm adjustment |
| `comparison/degree_bias.csv`, `comparison/ablation_results.csv` | degree diagnostics; GCN variants |
| `comparison/figures/` | `metrics_mean_sd.png` (AUROC, AUPRC, Recall@500), `recall_at_k.png` (both from `src/plot_comparison.py`); ROC, PR, training curves, degree diagnostics (stored) |
| `runs/<config>_experiment.csv` | AUROC, AUPRC, Recall@500 for each split |
| `runs/<config>.json`, `runs/<config>.npz` | selected settings, inner validation, training history; per-split scores |
| `runs/selection_protocol.md`, `runs/model_selection.csv`, `runs/selected.json`, `runs/run_config.json`, `runs/audit_indirect_label.csv` | how the two GCN configurations were chosen, and the leakage audit |

## Setup
```bash
pip install -r requirements.txt    # pyg-lib wheel: -f https://data.pyg.org/whl/torch-<version>+cpu.html
```
Run every command from the repository root. Every script runs on CPU and uses CUDA automatically
when it is available.

## Running RWR
```bash
python src/rwr.py                  # restart experiment + baselines + final RWR ranking
python src/plot_restart.py         # results/rwr_restart_plot.png
python src/make_rwr_figures.py     # results/fig_rwr_restart.png, results/fig_rwr_comparison.png
```

## Running the GCNs, one model at a time
Both models use the same network, the same 10 splits and the same metrics as RWR. Each command
first evaluates the model on the 10 splits, then trains the final model on all 298 SLE genes.

### Step 1: structural features (both models)
Nothing to run. `src/gcn.py` computes the 7 structural node features on first use and caches them
in `results/gcn_structural_features.csv` (a few minutes the first time; that file is already in
the repository).

### Step 2: standard GCN
The standard GCN also needs the expression and Node2Vec features. They are already in
`data/processed_m3/`; to rebuild them (about 6 minutes):
```bash
python src/bio_features.py
```
Then train and evaluate:
```bash
python src/gcn.py standard
```
Writes `results/gcn/per_split/`, `results/runs/GCN_structural_plus_bio_*`,
`results/gcn/gcn_model.pt`, `results/gcn/gcn_scores.csv` and `results/gcn_rankings.csv`, and
prints AUROC, AUPRC and Recall@500 for each split plus the mean ± SD.

### Step 3: hybrid RWR-GCN
```bash
python src/gcn.py hybrid
```
Writes `results/hybrid_gcn/per_split/`, `results/runs/RWR-GCN_hybrid_smoothed_*`,
`results/hybrid_gcn/hybrid_gcn_model.pt`, `results/hybrid_gcn/hybrid_gcn_scores.csv` and
`results/hybrid_gcn/hybrid_gcn_rankings.csv`.

### Useful options
```bash
python src/gcn.py hybrid --skip_final           # only the 10-split evaluation
python src/gcn.py hybrid --skip_splits          # only the final model and ranking
python src/gcn.py hybrid --n_splits 1 --results <scratch dir>   # quick check without touching results/
python src/gcn.py hybrid --device cuda          # force GPU
```
Seeds are fixed, so re-runs reproduce the stored scores.

### Step 4: score proteins with a saved model
```bash
python src/gcn.py predict --model results/hybrid_gcn/hybrid_gcn_model.pt --out scores.csv
```
Writes `scores.csv` (all proteins) and `scores_rankings.csv` (non-seed candidates).

## Validation of a ranking
```bash
python src/kegg_check.py --ranking results/hybrid_gcn/hybrid_gcn_rankings.csv --name hybrid_gcn
python src/kegg_check.py --ranking results/gcn_rankings.csv --name gcn
python src/validation.py --ranking results/gcn_rankings.csv --name gcn
python src/plot_curves.py          # ROC and Recall@K for RWR, standard GCN and hybrid
python src/plot_comparison.py      # results/comparison/figures/metrics_mean_sd.png, recall_at_k.png
python src/plot_kegg.py            # results/comparison/figures/kegg_topk.png (needs the 3 kegg_*.csv)
```

## Shared data and protocol
- **Network.** `data/processed/high_confidence_ppi.csv` loaded with `rwr.load_network`:
  17,525 proteins, 282,864 undirected edges, weight = combined_score/1000.
  - The GraphML (`sle_ppi_graph.graphml`) has the same edges plus 2,174 isolated nodes, which are
    excluded.
- **Labels.** 298 genetic-evidence SLE genes (`labelled_genes.csv`), split into 10 repeated
  stratified 80/20 splits: 238 seeds and 60 test genes each, 17,287 candidates.
- **Evaluation.** `src/evaluation.py` `evaluate()` is shared by all methods. Unlabeled candidates
  count as negatives for the metrics only; they are not confirmed non-SLE genes.
- **GCN training.** PU-style sampled-unlabeled training with class-balanced BCE and 5-model
  bagging. Inner validation is drawn only from training seeds, and seed-derived features are
  leave-one-out.
  - Never used as inputs: `is_known_sle_gene`, Open Targets / genetic scores, KEGG membership.
