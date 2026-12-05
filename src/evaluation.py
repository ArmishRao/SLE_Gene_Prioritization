"""Shared metrics for RWR (Member 2), GCN (Member 3) and baselines: AUROC, AUPRC, Recall@500.

Convention: candidates = every network node that is NOT a training seed.
Positives = held-out test genes. All other candidates are 'unlabeled' and
treated as negatives for ranking metrics (standard in disease-gene prioritisation).
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

K = 500
METRICS = ["auroc", "auprc", f"recall@{K}"]

def evaluate(scores, candidate_mask, test_mask):
    """scores: array over all nodes; candidate_mask/test_mask: boolean arrays."""
    s = scores[candidate_mask]
    y = test_mask[candidate_mask].astype(int)
    top = np.argsort(-s, kind="stable")[:K]
    return {"n_candidates": len(s), "n_test": int(y.sum()),
            "auroc": roc_auc_score(y, s),
            "auprc": average_precision_score(y, s),
            f"recall@{K}": y[top].sum() / y.sum()}
