def _finding(severity, area, finding, evidence, recommendation):
    return {"severity": severity, "area": area, "finding": finding,
            "evidence": evidence, "recommendation": recommendation}


def build_findings(data_quality, metrics, calibration, psi_by_feature, target_prevalence=None):
    findings = []
    if data_quality.get("missing_cells", 0):
        findings.append(_finding("MEDIUM", "Data quality", "Missing values detected",
            f"{data_quality['missing_cells']} missing cells across the dataset.",
            "Profile missingness by feature and segment; document and justify the imputation strategy."))
    if data_quality.get("duplicate_rows", 0):
        findings.append(_finding("HIGH", "Data quality", "Duplicate records detected",
            f"{data_quality['duplicate_rows']} duplicate rows detected.",
            "Determine whether duplicates are valid repeated observations or data defects; quantify impact before model use."))
    if data_quality.get("infinite_cells", 0):
        findings.append(_finding("HIGH", "Data quality", "Infinite numeric values detected",
            f"{data_quality['infinite_cells']} infinite numeric cells detected.",
            "Trace source transformations and resolve invalid numeric values before model use."))
    auc = metrics.get("roc_auc")
    if auc is not None and auc < 0.65:
        findings.append(_finding("HIGH", "Performance", "ROC-AUC is below the illustrative 0.65 review threshold",
            f"Final test ROC-AUC = {auc:.3f}.",
            "Review feature quality, model specification, sample representativeness and intended use."))
    if metrics.get("recall", 1) < 0.5:
        findings.append(_finding("MEDIUM", "Decision threshold", "Recall is below the illustrative 0.50 review threshold",
            f"Final test recall = {metrics.get('recall', 0):.3f} at threshold {metrics.get('threshold', 0.5):.2f}.",
            "Assess the business cost of missed positive cases; any threshold change must be retuned on validation data, not test data."))
    if calibration and calibration.get("brier_score", 0) > 0.25:
        findings.append(_finding("MEDIUM", "Calibration", "Brier score is above the illustrative 0.25 review threshold",
            f"Final test Brier score = {calibration['brier_score']:.3f}.",
            "Review probability calibration, prevalence and calibration stability across relevant segments."))
    for feature, psi in psi_by_feature.items():
        if psi >= 0.25:
            findings.append(_finding("HIGH", "Monitoring stability", f"Material distribution shift flagged for {feature}",
                f"PSI = {psi:.3f} versus the training reference distribution.",
                "Investigate population and data-pipeline changes; assess impact on outcomes and model performance."))
        elif psi >= 0.10:
            findings.append(_finding("MEDIUM", "Monitoring stability", f"Moderate distribution shift flagged for {feature}",
                f"PSI = {psi:.3f} versus the training reference distribution.",
                "Monitor the feature, investigate potential causes and determine whether escalation is warranted."))
    if not findings:
        findings.append(_finding("INFO", "Overall", "No configured rule thresholds were breached",
            "No implemented illustrative rule fired for the supplied data and diagnostics.",
            "This is not evidence of model approval. Complete qualitative review, outcome analysis and ongoing monitoring."))
    return findings
