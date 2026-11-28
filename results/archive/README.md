# Archived GCN results (Member 3)

These are development rounds that came **before** the final GCN deliverables in `results/final/`.
The files are unchanged copies; only their location changed, from `results/` and
`results/figures/v2/`. The final scripts read them as inputs: `gcn_final.py` reads the v1/v2
inner-validation logs and scores, and `final_report.py` reads them for the ablation table.

## `v1_gcn/`: first GCN round (historical)
- **Produced by:** `src/gcn.py`, `src/compare_methods.py`, `src/kegg_check.py`.
- **Checked by:** `src/gcn_checks.py`.
- **Variants:** `GCN_structural`, `RWR-GCN_hybrid` (raw seed fraction, the v1 primary model),
  `MLP_structural`, `MLP_hybrid`.
- **Superseded files:**
  - `gcn_model.pt`, `gcn_scores.csv`, `gcn_rankings.csv` and `per_split/gcn_split*.csv` belong to
    the *v1* hybrid. It is not the final hybrid: the final hybrid uses an inner-validation-selected
    smoothed seed fraction.
  - Its ranking contains 18 degree-1 proteins in the top 30.
- **Analysis:** `notebooks/gcn_analysis.ipynb` presents this round.

## `v2_exploratory/`: second round (exploratory)
- **Produced by:** `src/gcn_v2.py`, `src/compare_methods_v2.py`.
- **Checked by:** `src/gcn_v2_checks.py`.
- **Variants:** GCN, MLP and APPNP with HPA expression + Node2Vec features, a degree fix and a
  rank ensemble.
- **Cross-architecture selection.** It picked `MLP_hybrid+bio`, which had the best
  inner-validation AP. That finding is kept on record, but the MLP is a control, not a project
  method.
- **Files:** `gcn_v2_model.pt`, `gcn_v2_scores.csv` and `gcn_v2_rankings.csv` are that **MLP**'s
  outputs. They are **not** GCN rankings.

The final standard GCN and hybrid RWR-GCN, with their tables, statistics and figures, are in
`results/final/` and `MEMBER3_FINAL_REPORT.md`.
