
# MODELGuard AI — Credit Risk Model Validation Framework

**An educational model risk validation and monitoring prototype built with Python, scikit-learn, pandas and Streamlit.**

MODELGuard AI demonstrates an independent challenger-model evaluation workflow for binary credit-risk classification. It assesses data quality, compares candidate models, evaluates discrimination and probability calibration, examines feature stability, and generates evidence-based validation findings with recommended actions.

> **Disclaimer:** This is an independent portfolio project using synthetic demonstration data. It is not an American Express system, a regulatory-certified validation platform, a production model approval tool, or a substitute for qualified independent review.

## Project objective

Predictive models can demonstrate strong development performance while still presenting material risks in business use. Data-quality issues, weak discrimination, poor calibration, unstable feature distributions and inappropriate decision thresholds can undermine model reliability.

MODELGuard AI demonstrates a structured validation workflow designed to make these potential risks visible and support more transparent model assessment.

## Key capabilities

| Area | Implemented functionality |
|---|---|
| Data quality | Missing values, duplicate rows, infinite values, constant columns and target checks |
| Challenger benchmarking | Logistic Regression and Random Forest |
| Evaluation design | Stratified training, validation and untouched final test partitions |
| Model selection | Validation-set ROC-AUC comparison |
| Threshold analysis | Validation-set F1-based threshold selection and sensitivity analysis |
| Discrimination | ROC-AUC, PR-AUC, precision, recall and F1 |
| Classification diagnostics | Confusion matrix and threshold-dependent metrics |
| Calibration | Brier score and quantile-bin calibration analysis |
| Explainability | Permutation feature importance |
| Stability monitoring | Feature-level Population Stability Index (PSI) |
| Risk assessment | Rule-based findings with severity, supporting evidence and recommended actions |
| Reporting | Interactive Streamlit dashboard and downloadable JSON report |
| Quality assurance | Automated pytest test suite |

## Technical architecture

```text
                 CSV Dataset
                      |
                      v
              Data Quality Checks
                      |
                      v
              Stratified Data Split
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
        Train      Validation   Final Test
          |           |           ^
          |           v           |
          |    Challenger Selection
          |    Threshold Selection  |
          |           |             |
          +-----------+-------------+
                      |
                      v
           Final Test Evaluation
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Performance Calibration  Explainability
          |           |           |
          +-----------+-----------+
                      |
                      v
             Feature Stability (PSI)
                      |
                      v
             Validation Findings
                      |
                      v
             Streamlit Dashboard
                      |
                      v
                JSON Report
```

## Technology stack

- **Language:** Python
- **Data processing:** pandas, NumPy
- **Machine learning:** scikit-learn
- **Statistical analysis:** SciPy
- **Visualization:** Matplotlib
- **Dashboard:** Streamlit
- **Testing:** pytest
- **Model utilities:** joblib

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/nikitam2612/MODELGuard-AI.git
cd MODELGuard-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Launch the application

```bash
python -m streamlit run app.py
```

Open the local Streamlit URL displayed in the terminal.

The application loads the bundled synthetic demonstration dataset by default. Users can upload their own appropriately structured CSV files for separate assessments.

### 5. Execute automated tests

```bash
python -m pytest -q
```

The test suite covers data-quality checks, performance metrics, probability validation, threshold analysis, calibration, PSI behaviour, risk findings and end-to-end validation execution.

## Validation methodology

### 1. Data quality assessment

Evaluates missing values, duplicate records, infinite numeric values, constant columns and target-column validity before model assessment.

### 2. Challenger model benchmarking

Trains Logistic Regression and Random Forest challenger models using a reproducible stratified data split.

The dataset is partitioned into:

- Training set: model fitting
- Validation set: challenger selection and threshold tuning
- Final test set: independent final performance evaluation

The selected challenger is determined using validation ROC-AUC. The classification threshold is selected using validation-set F1.

The final test partition remains untouched during model and threshold selection.

### 3. Discrimination and classification analysis

Evaluates:

- ROC-AUC for ranking discrimination
- PR-AUC for precision-recall performance
- Precision and recall
- F1-score
- Confusion matrix
- Threshold sensitivity

Threshold selection should ultimately reflect documented business objectives and the relative impact of false-positive and false-negative decisions.

### 4. Probability calibration

Uses the Brier score and quantile-bin calibration analysis to examine the alignment between predicted probabilities and observed outcomes.

A lower Brier score generally indicates better probabilistic accuracy, but interpretation should consider event prevalence and relevant benchmarks.

### 5. Model explainability

Permutation feature importance measures the change in evaluation performance when individual features are shuffled.

It provides a global diagnostic and should not be interpreted as evidence of causality or a complete explanation of individual predictions.

### 6. Population stability monitoring

Calculates feature-level Population Stability Index (PSI) by comparing training-reference distributions against a separately supplied monitoring population.

The application intentionally does not use the random final test partition as a substitute for a separate monitoring population.

Illustrative PSI guideposts:

| PSI | Indicative interpretation |
|---|---|
| Below 0.10 | Low distribution shift |
| 0.10–0.25 | Moderate distribution shift |
| 0.25 or above | High distribution shift |

These are illustrative conventions, not universal regulatory thresholds. PSI alone does not establish model performance deterioration.

### 7. Validation findings and recommendations

Generates transparent rule-based findings with severity indicators, supporting evidence and recommended actions.

Findings are prompts for investigation rather than automatic model approval or rejection decisions.

## Input data requirements

The application currently supports binary classification with numeric predictors.

- Target variable must be encoded as `0` and `1`.
- At least one numeric predictor is required.
- The bundled sample dataset uses `default` as its target.
- Missing numeric predictor values are median-imputed within model pipelines.
- A separate monitoring CSV can be provided for PSI analysis without requiring a target column.

Do not upload confidential, identifiable or unauthorized customer information.

## Project structure

```text
MODELGuard-AI-upgraded/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── sample_credit_data.csv
│
├── validation/
│   ├── data_quality.py
│   ├── performance.py
│   ├── calibration.py
│   ├── stability.py
│   ├── risk_assessment.py
│   └── runner.py
│
├── tests/
│   ├── test_data_quality.py
│   ├── test_performance.py
│   ├── test_calibration.py
│   ├── test_stability.py
│   ├── test_risk_assessment.py
│   └── test_runner.py
│
├── reports/
├── screenshots/
└── .gitignore
```

## Current limitations

- Uses synthetic demonstration data by default.
- Supports binary classification and numeric predictors only.
- Trains challenger models rather than loading and independently validating an existing production model artifact.
- Uses stratified holdout evaluation rather than full out-of-time validation.
- Does not implement formal fairness analysis, causal analysis, stress testing, reject inference or comprehensive outcomes analysis.
- Does not provide regulatory mapping, governance approval or production deployment controls.
- Rule-based findings require expert interpretation and review.

## Roadmap

- Out-of-time validation and temporal backtesting.
- Statistical confidence intervals and bootstrap evaluation.
- Fairness diagnostics across appropriate groups.
- Feature-level missingness and outlier monitoring.
- Model documentation and versioned validation evidence.
- Support for externally supplied model artifacts and prediction files.
- Expanded monitoring and governance workflows.


## Screenshots

### 1. Validation overview
![Validation overview](screenshots/01-validation-overview.png)

### 2. Discrimination and classification diagnostics
![Discrimination diagnostics](screenshots/02-discrimination-diagnostics.png)

### 3. Threshold sensitivity
![Threshold sensitivity](screenshots/03-threshold-sensitivity.png)

### 4. Probability calibration
![Probability calibration](screenshots/04-probability-calibration.png)

### 5. Stability, feature importance and validation findings
![Model validation findings](screenshots/05-psi-feature-importance-findings-limitations.png)

## Responsible use

MODELGuard AI is intended for educational demonstration, portfolio presentation and technical discussion.

It must not be used to make real lending decisions. Any real-world application requires appropriate data permissions, privacy and security controls, documented model governance, independent validation and qualified domain-expert approval.
