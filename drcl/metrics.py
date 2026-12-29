"""Metrics. R[i, j] = accuracy on task j after task i."""
from __future__ import annotations

import numpy as np


def final_acc(R):
    """Average accuracy."""
    R = np.asarray(R, float)
    return float(np.nanmean(R[-1]))


def bwt(R):
    """Backward transfer."""
    R = np.asarray(R, float)
    T = R.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([R[-1, j] - R[j, j] for j in range(T - 1)]))


def forgetting(R):
    """Average forgetting."""
    R = np.asarray(R, float)
    T = R.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([np.nanmax(R[j:T - 1, j]) - R[-1, j] for j in range(T - 1)]))


def avg_incremental_acc(R):
    """Average incremental accuracy."""
    R = np.asarray(R, float)
    return float(np.mean([np.mean(R[t, :t + 1]) for t in range(R.shape[0])]))


def group_forgetting(R, group, t):
    """Forgetting of a group of tasks."""
    R = np.asarray(R, float)
    vals = [np.nanmax(R[k:t, k]) - R[t, k] for k in group if k < t]
    return float(np.mean(vals)) if vals else float("nan")


def summary(R):
    return {"acc": final_acc(R), "bwt": bwt(R), "forgetting": forgetting(R),
            "a_inc": avg_incremental_acc(R)}
