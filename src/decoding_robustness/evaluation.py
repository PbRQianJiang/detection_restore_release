"""Pooled and equal-weight macro AUROC helpers."""

import numpy as np
from sklearn.metrics import roc_auc_score


def pooled_auc(labels, scores):
    """Compute one AUROC after pooling all supplied strata."""
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(labels) != len(scores) or len(labels) == 0:
        raise ValueError("labels and scores must be non-empty and have the same length")
    if len(np.unique(labels)) != 2:
        raise ValueError("AUROC requires both classes")
    return float(roc_auc_score(labels, scores))


def macro_auc_by_group(labels, scores, groups):
    """Return per-group AUROC and their unweighted mean."""
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    groups = np.asarray(groups, dtype=object).reshape(-1)
    if not (len(labels) == len(scores) == len(groups)):
        raise ValueError("labels, scores, and groups must have the same length")
    values = {}
    for group in sorted(set(groups.tolist()), key=str):
        mask = groups == group
        values[group] = pooled_auc(labels[mask], scores[mask])
    if not values:
        raise ValueError("at least one group is required")
    return values, float(np.mean(list(values.values())))
