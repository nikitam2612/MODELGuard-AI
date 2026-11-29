import pandas as pd
import numpy as np

def assess_data_quality(df: pd.DataFrame, target: str | None = None) -> dict:
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input data must be a non-empty pandas DataFrame.")
    missing = df.isna().sum()
    duplicate_rows = int(df.duplicated().sum())
    numeric = df.select_dtypes(include=np.number)
    infinite_cells = int(np.isinf(numeric.to_numpy()).sum()) if not numeric.empty else 0
    constant_columns = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    target_valid = target is None or target in df.columns
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_by_column": {str(k): int(v) for k, v in missing.items() if v > 0},
        "missing_cells": int(missing.sum()),
        "duplicate_rows": duplicate_rows,
        "infinite_cells": infinite_cells,
        "constant_columns": constant_columns,
        "target_present": bool(target_valid),
        "passed": bool(duplicate_rows == 0 and infinite_cells == 0 and target_valid),
    }
