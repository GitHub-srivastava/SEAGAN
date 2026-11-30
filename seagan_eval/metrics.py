"""Scores of the predicted limitation states against the true states."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from .data import CLASSES


def scores(curves, predictions) -> dict:
    """Macro F1-score and accuracy over all points, F1-score of each class, and the exact-curve rate
    (share of curves with every point labeled correctly)."""
    y = np.concatenate([c["y"] for c in curves])
    p = np.concatenate([np.asarray(q) for q in predictions])
    out = {"macro_f1": f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0),
           "accuracy": float((y == p).mean())}
    for k, f in zip(CLASSES, f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)):
        out[f"f1_{k}"] = float(f)
    out["exact_curve"] = float(np.mean([np.array_equal(c["y"], q) for c, q in zip(curves, predictions)]))
    return out
