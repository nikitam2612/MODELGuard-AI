import pytest
from validation.performance import evaluate_binary_classifier, threshold_table

def test_metrics_are_in_valid_ranges():
    result = evaluate_binary_classifier([0,0,1,1], [0.1,0.4,0.6,0.9], 0.5)
    assert result["roc_auc"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["tp"] == 2 and result["tn"] == 2

def test_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        evaluate_binary_classifier([0,1], [0.2,1.5])

def test_threshold_table_returns_multiple_thresholds():
    rows = threshold_table([0,1,0,1], [0.1,0.8,0.4,0.7], [0.3,0.5,0.7])
    assert len(rows) == 3
