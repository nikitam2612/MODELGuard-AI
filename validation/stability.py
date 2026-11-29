import numpy as np
import pandas as pd

def population_stability_index(reference, current, bins=10):
    ref = pd.Series(reference).dropna().astype(float)
    cur = pd.Series(current).dropna().astype(float)
    if ref.empty or cur.empty:
        raise ValueError("Reference and current samples must contain values.")
    if ref.nunique() < 2:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

def feature_psi_report(reference_df, current_df, features=None):
    features = features or [c for c in reference_df.select_dtypes(include="number").columns if c in current_df.columns]
    return {c: population_stability_index(reference_df[c], current_df[c]) for c in features}
