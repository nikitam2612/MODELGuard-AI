import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, confusion_matrix, brier_score_loss)

def evaluate_binary_classifier(y_true, probabilities, threshold=0.5):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and probabilities must have equal non-zero lengths.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("This MVP supports binary targets encoded as 0 and 1.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y, p)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

def threshold_table(y_true, probabilities, thresholds=None):
    thresholds = thresholds if thresholds is not None else np.arange(0.2, 0.81, 0.05)
    return [evaluate_binary_classifier(y_true, probabilities, float(t)) for t in thresholds]
