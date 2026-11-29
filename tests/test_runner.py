import pandas as pd
from validation.runner import run_validation


def test_runner_uses_three_way_split_and_validation_selection():
    df = pd.read_csv("data/sample_credit_data.csv")
    result = run_validation(df, "default")
    assert set(result["models"]) == {"Logistic Regression", "Random Forest"}
    assert result["train_rows"] > result["validation_rows"] > 0
    assert result["test_rows"] > 0
    assert result["train_rows"] + result["validation_rows"] + result["test_rows"] == len(df)
    assert result["selection_metric"] == "validation ROC-AUC"
    assert result["monitoring_status"] == "not_provided"
    assert result["psi"] == {}
    for model in result["models"].values():
        assert model["selected_threshold"] in [row["threshold"] for row in model["threshold_analysis"]]
        assert model["metrics"]["threshold"] == model["selected_threshold"]
        assert "roc_auc" in model["validation_metrics"]


def test_runner_uses_separate_monitoring_dataset_for_psi():
    df = pd.read_csv("data/sample_credit_data.csv")
    monitoring = df.drop(columns=["default"]).copy()
    result = run_validation(df, "default", monitoring_df=monitoring)
    assert result["monitoring_status"] == "separate_monitoring_dataset"
    assert set(result["psi"]) == set(result["features"])
