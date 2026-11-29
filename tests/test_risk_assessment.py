from validation.risk_assessment import build_findings

def test_high_psi_creates_high_severity_finding():
    findings = build_findings(
        {"missing_cells":0,"duplicate_rows":0,"infinite_cells":0},
        {"roc_auc":0.8,"recall":0.8},
        {"brier_score":0.1},
        {"income":0.31}
    )
    assert any(f["severity"] == "HIGH" and f["area"] == "Monitoring stability" for f in findings)
