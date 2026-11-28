# Frozen selection protocol: final GCN configurations (Member 3)

Written before any of the within-family comparisons below were computed. Implemented in
`src/gcn_final.py select`. Outer-test metrics and KEGG results are not read by the selection code.

## Scope
- The primary methods are RWR (Member 2), **standard GCN** and **hybrid RWR-GCN**.
- Selection takes place only *within* the GCN family. MLP and APPNP are controls/ablations and
  cannot be selected.
- Earlier finding, kept on record: in the v2 cross-architecture selection, MLP_hybrid+bio had the
  highest inner-validation AUPRC (0.118). That result stands. It is not used here because the
  research question concerns GCNs.

## Candidates (ordered from simplest to most complex)
| family | id | candidate | features | source of logs |
|---|---|---|---|---|
| standard GCN | S1 | `GCN_structural` | 7 structural | v1 run |
| standard GCN | S2 | `GCN_structural+bio` | 7 structural + 40 HPA + 64 Node2Vec | v2 run |
| hybrid GCN | H1 | `RWR-GCN_hybrid` | 7 structural + raw seed fraction, seed count, LOO RWR | v1 run |
| hybrid GCN | H2 | `RWR-GCN_hybrid_smoothed` | as H1, seed fraction smoothed `(cnt+a)/(deg+b)`, (a,b) chosen on inner validation | **new targeted run** |
| hybrid GCN | H3 | `GCN_hybrid+bio` | as H2 + 40 HPA + 64 Node2Vec | v2 run |

H2 is the only new experiment needed for selection. It separates the effect of smoothing from the
effect of the bio block, which v2 changed together.

## Criterion
- **Score.** Inner-validation AUPRC, averaged over bags 1–4 of each outer split and then over
  the 10 splits. Bag 0 is excluded because it was used to choose hyperparameters and smoothing.
- **Inner validation set.** 20% of that split's 238 outer training seeds, plus 2,000 unlabeled
  nodes.
- **Pairing.** v1, v2 and the new runs use identical inner splits (same seeds `42+i`,
  `+1000·b`; same `val_frac` and `val_unlabeled`), so the comparisons are paired by split.

## Decision rule (one-standard-error rule, favouring simplicity)
1. Within each family, find the candidate with the highest mean score.
2. For every simpler candidate `c`, compute the per-split differences `d = best − c` and the
   Nadeau–Bengio-corrected standard error `SE = sqrt((1/10 + 60/238) · var(d))`.
3. Select the **simplest** candidate with `mean(d) ≤ SE`.

## Not part of selection
- **Degree penalty.** The rule `score·(1−exp(−deg/c))` or "minimum degree 2" is a sensitivity
  analysis. Its rule is chosen per split on inner recall@100 (tie-break: inner AUPRC). The
  unadjusted ranking is the primary evaluation output.
- **Degree-one comparison for the hybrid GCN.**
  - If H1 or H2 is selected, the comparison is H1 (raw fraction) vs H2 (validation-selected
    smoothing).
  - If H3 is selected, one extra run, H3 with the raw fraction, is added for that comparison only.
- **Protocol-matched RWR.** The restart probability is chosen per outer split by mean
  inner-validation AUROC over the same 5 inner splits, from Member 2's restart grid. Candidates
  are all nodes except the inner training seeds; positives are the inner-validation seeds. This
  keeps Member 2's criterion (AUROC) but uses inner data only. Member 2's original
  (outer-selected) RWR is reported alongside, unchanged.

## Status of the outer splits
The 10 outer splits were already examined while v1 and v2 were developed. The final numbers are
therefore **repeated-holdout benchmark results**, not an untouched confirmatory test.
