import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from .data_quality import assess_data_quality
from .performance import evaluate_binary_classifier, threshold_table
from .calibration import calibration_summary
from .stability import feature_psi_report
from .risk_assessment import build_findings


def run_validation(df, target, test_size=0.20, validation_size=0.20,
                   random_state=42, monitoring_df=None):
    """Train on train data, select/tune on validation, and evaluate once on test."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found.")
    if not 0 < test_size < 0.5 or not 0 < validation_size < 0.5 or test_size + validation_size >= 0.8:
        raise ValueError("Test and validation fractions must be positive and leave at least 20% for training.")
    clean = df.dropna(subset=[target]).copy()
    if clean[target].nunique() != 2:
        raise ValueError("Target must contain exactly two classes.")
    y = clean[target].astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must be encoded as 0 and 1.")
    X = clean.drop(columns=[target]).select_dtypes(include=np.number)
    if X.empty:
        raise ValueError("At least one numeric feature is required.")
    X = X.replace([np.inf, -np.inf], np.nan)
    quality = assess_data_quality(df, target)

    # First hold out the final test set, then split the development sample.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    val_fraction_of_dev = validation_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=val_fraction_of_dev,
        random_state=random_state, stratify=y_dev)

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=random_state, n_jobs=-1))
        ])
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        val_metrics = evaluate_binary_classifier(y_val, val_probs)
        val_thresholds = threshold_table(y_val, val_probs)
        # Choose threshold using validation F1 only. Deterministic tie-break: threshold closest to 0.50.
        best_threshold_row = max(val_thresholds, key=lambda row: (row["f1"], -abs(row["threshold"] - 0.5)))
        chosen_threshold = best_threshold_row["threshold"]

        # The final test set is evaluated once at the validation-selected threshold.
        test_probs = model.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_binary_classifier(y_test, test_probs, threshold=chosen_threshold)
        calibration = calibration_summary(y_test, test_probs)
        importance = permutation_importance(model, X_test, y_test, n_repeats=5,
            random_state=random_state, scoring="roc_auc", n_jobs=-1)
        feature_importance = sorted(
            [{"feature": str(f), "importance": float(v)} for f, v in zip(X.columns, importance.importances_mean)],
            key=lambda item: item["importance"], reverse=True
        )
        results[name] = {
            "validation_metrics": val_metrics,
            "metrics": test_metrics,
            "selected_threshold": float(chosen_threshold),
            "threshold_analysis": val_thresholds,
            "calibration": calibration,
            "feature_importance": feature_importance,
            "probabilities": test_probs.tolist(),
            "y_test": y_test.tolist()
        }
        fitted[name] = model

    # Challenger selection is based on validation ROC-AUC, never final test metrics.
    best_name = max(results, key=lambda n: results[n]["validation_metrics"]["roc_auc"] or 0)
    best = results[best_name]

    monitoring_psi = {}
    monitoring_status = "not_provided"
    if monitoring_df is not None:
        common_features = [c for c in X.columns if c in monitoring_df.columns]
        if not common_features:
            raise ValueError("Monitoring dataset has no matching numeric predictor columns.")
        current = monitoring_df[common_features].select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan)
        reference = X_train[common_features]
        monitoring_psi = feature_psi_report(reference, current, common_features)
        monitoring_status = "separate_monitoring_dataset"

    findings = build_findings(quality, best["metrics"], best["calibration"], monitoring_psi)
    return {
        "data_quality": quality,
        "models": results,
        "selected_model": best_name,
        "psi": monitoring_psi,
        "monitoring_status": monitoring_status,
        "findings": findings,
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "features": list(X.columns),
        "target": target,
        "target_prevalence": float(y.mean()),
        "split_method": "stratified_random_three_way_split",
        "selection_metric": "validation ROC-AUC",
        "threshold_selection": "validation F1; final test untouched until evaluation",
        "limitations": [
            "This prototype trains challenger models; it does not validate an externally supplied production model artifact.",
            "Random splits are not a substitute for out-of-time validation on chronological data.",
            "Monitoring PSI is only calculated when a separate monitoring dataset is supplied.",
            "Fairness, causal analysis, stress testing, reject inference, and regulatory approval are out of scope."
        ]
    }
