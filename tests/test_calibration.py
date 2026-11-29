from validation.calibration import calibration_summary

def test_calibration_summary_returns_brier_and_bins():
    result = calibration_summary([0,1,0,1,0,1], [0.1,0.8,0.2,0.7,0.3,0.9], n_bins=3)
    assert 0 <= result["brier_score"] <= 1
    assert result["bins"] > 0
