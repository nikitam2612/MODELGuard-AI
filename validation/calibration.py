import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

def calibration_summary(y_true, probabilities, n_bins=10):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("Inputs must have equal non-zero lengths.")
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration requires both target classes.")
    fraction_positive, mean_predicted = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    return {
        "brier_score": float(brier_score_loss(y, p)),
        "mean_predicted_by_bin": mean_predicted.tolist(),
        "fraction_positive_by_bin": fraction_positive.tolist(),
        "bins": int(len(mean_predicted)),
    }
