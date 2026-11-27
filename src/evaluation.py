"""Shared metrics for RWR (Member 2), GCN (Member 3) and baselines.

Convention: candidates = every network node that is NOT a training seed.
Positives = held-out test genes. All other candidates are 'unlabeled' and
treated as negatives for ranking metrics (standard in disease-gene prioritisation).
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

KS = (50, 100, 200, 500)

def evaluate(scores, candidate_mask, test_mask):
    """scores: array over all nodes; candidate_mask/test_mask: boolean arrays."""
    s = scores[candidate_mask]
    y = test_mask[candidate_mask].astype(int)
    order = np.argsort(-s, kind="stable")
    y_sorted = y[order]
    n_pos = int(y.sum())
    out = {"n_candidates": len(s), "n_test": n_pos,
           "auroc": roc_auc_score(y, s),
           "auprc": average_precision_score(y, s)}
    ranks = np.where(y_sorted == 1)[0] + 1
    out["median_rank"] = float(np.median(ranks))
    for k in KS:
        hits = int(y_sorted[:k].sum())
        out[f"precision@{k}"] = hits / k
        out[f"recall@{k}"] = hits / n_pos
    return out
