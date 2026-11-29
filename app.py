
import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix
from validation.runner import run_validation


st.set_page_config(
    page_title="MODELGuard AI",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ MODELGuard AI")
st.caption(
    "Credit-risk model validation & monitoring | Educational prototype"
)

st.warning(
    "Prototype only: outputs are indicative diagnostics, not regulatory "
    "validation, production approval, or a substitute for expert review."
)


# ---------------------------------------------------------
# 1. VALIDATION SETUP
# ---------------------------------------------------------

with st.sidebar:
    st.header("Validation setup")

    uploaded = st.file_uploader(
        "Upload a CSV dataset",
        type=["csv"]
    )

    st.caption(
        "Target must be binary and encoded as 0/1. "
        "Numeric predictors are currently supported."
    )

    test_size_pct = st.slider(
        "Final test size (%)",
        min_value=15,
        max_value=30,
        value=20,
        step=5
    )

    validation_size_pct = st.slider(
        "Validation size (%)",
        min_value=15,
        max_value=30,
        value=20,
        step=5
    )

    monitoring_upload = st.file_uploader(
        "Optional separate monitoring CSV (no target required)",
        type=["csv"],
        key="monitoring_csv"
    )

    random_state = st.number_input(
        "Random seed",
        min_value=0,
        max_value=99999,
        value=42,
        step=1
    )


# ---------------------------------------------------------
# 2. LOAD DATASET
# ---------------------------------------------------------

if uploaded:
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        st.stop()

else:
    st.info(
        "Using the bundled synthetic demonstration dataset. "
        "Upload your own CSV to run a separate assessment."
    )

    try:
        df = pd.read_csv("data/sample_credit_data.csv")

    except FileNotFoundError:
        st.error(
            "Demo dataset not found. Please upload a CSV dataset."
        )
        st.stop()


if df.empty or len(df.columns) < 2:
    st.error(
        "The dataset must contain at least one predictor "
        "and one target column."
    )
    st.stop()


# ---------------------------------------------------------
# 3. DATASET OVERVIEW
# ---------------------------------------------------------

st.subheader("Dataset overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Observations", f"{len(df):,}")
col2.metric("Columns", len(df.columns))
col3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
col4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")


with st.expander("Preview dataset", expanded=False):
    st.dataframe(
        df.head(12),
        width="stretch"
    )


target_default = (
    list(df.columns).index("default")
    if "default" in df.columns
    else len(df.columns) - 1
)

target = st.selectbox(
    "Select binary target column (0 = negative, 1 = positive)",
    options=list(df.columns),
    index=target_default
)


# ---------------------------------------------------------
# 4. RUN VALIDATION
# ---------------------------------------------------------

if st.button(
    "Run validation assessment",
    type="primary",
    width="stretch"
):

    with st.spinner(
        "Assessing data quality, training challenger models "
        "and calculating diagnostics..."
    ):

        try:
            monitoring_df = (
                pd.read_csv(monitoring_upload)
                if monitoring_upload
                else None
            )

            report = run_validation(
                df,
                target,
                test_size=test_size_pct / 100,
                validation_size=validation_size_pct / 100,
                random_state=int(random_state),
                monitoring_df=monitoring_df
            )

            st.session_state["report"] = report

            st.session_state["report_dataset_name"] = (
                uploaded.name
                if uploaded
                else "sample_credit_data.csv (synthetic demo)"
            )

        except Exception as exc:
            st.error(
                f"Validation could not be completed: {exc}"
            )
            st.stop()


# ---------------------------------------------------------
# 5. DISPLAY VALIDATION REPORT
# ---------------------------------------------------------

if "report" in st.session_state:

    r = st.session_state["report"]

    st.divider()

    # -----------------------------------------------------
    # VALIDATION OVERVIEW
    # -----------------------------------------------------

    st.subheader("1. Validation overview")

    st.caption(
        f"Dataset: {st.session_state.get('report_dataset_name', 'Uploaded dataset')} "
        f"| Target: {r['target']} "
        f"| Split: {r['train_rows']:,} train / "
        f"{r['validation_rows']:,} validation / "
        f"{r['test_rows']:,} final test rows"
    )

    selected = r["selected_model"]

    metrics = r["models"][selected]["metrics"]

    a, b, c, d, e = st.columns(5)

    a.metric("Challenger model", selected)
    b.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    c.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
    d.metric("Recall", f"{metrics['recall']:.3f}")
    e.metric("Brier score", f"{metrics['brier_score']:.3f}")

    st.caption(
        "Model selected using validation ROC-AUC; threshold tuned "
        "on validation F1. Final test data is reserved for evaluation. "
        "This is not an approval decision."
    )


    # -----------------------------------------------------
    # DATA QUALITY
    # -----------------------------------------------------

    st.subheader("2. Data-quality assessment")

    q = r["data_quality"]

    q1, q2, q3, q4 = st.columns(4)

    q1.metric("Missing cells", f"{q['missing_cells']:,}")
    q2.metric("Duplicate rows", f"{q['duplicate_rows']:,}")
    q3.metric("Infinite numeric cells", f"{q['infinite_cells']:,}")
    q4.metric("Constant columns", len(q["constant_columns"]))

    if q["missing_by_column"]:

        st.dataframe(
            pd.DataFrame([
                {
                    "Feature": k,
                    "Missing values": v
                }
                for k, v in q["missing_by_column"].items()
            ]),
            hide_index=True,
            width="stretch"
        )

    else:
        st.success(
            "No missing values detected in the uploaded dataset."
        )

    if q["constant_columns"]:

        st.warning(
            "Constant columns: "
            + ", ".join(q["constant_columns"])
        )


    # -----------------------------------------------------
    # CHALLENGER MODEL COMPARISON
    # -----------------------------------------------------

    st.subheader("3. Challenger model comparison")

    comparison = pd.DataFrame({

        name: {

            "Validation ROC-AUC":
                data["validation_metrics"]["roc_auc"],

            "Final test ROC-AUC":
                data["metrics"]["roc_auc"],

            "Final test PR-AUC":
                data["metrics"]["pr_auc"],

            "Final test precision":
                data["metrics"]["precision"],

            "Final test recall":
                data["metrics"]["recall"],

            "Final test F1":
                data["metrics"]["f1"],

            "Final test Brier":
                data["metrics"]["brier_score"],

            "Validation-selected threshold":
                data["selected_threshold"]

        }

        for name, data in r["models"].items()

    }).T

    st.dataframe(
        comparison.round(4),
        width="stretch"
    )


    # -----------------------------------------------------
    # DISCRIMINATION AND CLASSIFICATION DIAGNOSTICS
    # -----------------------------------------------------

    st.subheader(
        "4. Discrimination and classification diagnostics"
    )

    left, right = st.columns(2)

    with left:

        fig, ax = plt.subplots()

        for name, result in r["models"].items():

            y_true = result["y_test"]
            probs = result["probabilities"]

            fpr, tpr, _ = roc_curve(
                y_true,
                probs
            )

            ax.plot(
                fpr,
                tpr,
                label=(
                    f"{name} "
                    f"(AUC={result['metrics']['roc_auc']:.3f})"
                )
            )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="No-discrimination baseline"
        )

        ax.set(
            xlabel="False positive rate",
            ylabel="True positive rate",
            title="ROC curve"
        )

        ax.legend()

        st.pyplot(fig)

        plt.close(fig)


    with right:

        tn = metrics["tn"]
        fp = metrics["fp"]
        fn = metrics["fn"]
        tp = metrics["tp"]

        cm = pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"]
        )

        st.markdown(
            "**Selected model confusion matrix "
            "(threshold = validation-selected)**"
        )

        st.dataframe(
            cm,
            width="stretch"
        )

        st.caption(
            "False negatives are positive cases missed at the "
            "default threshold; false positives are negative "
            "cases flagged as positive."
        )


    # -----------------------------------------------------
    # THRESHOLD SENSITIVITY
    # -----------------------------------------------------

    st.subheader("5. Threshold sensitivity")

    threshold_df = pd.DataFrame(
        r["models"][selected]["threshold_analysis"]
    )

    st.dataframe(
        threshold_df[
            [
                "threshold",
                "precision",
                "recall",
                "f1",
                "tn",
                "fp",
                "fn",
                "tp"
            ]
        ].round(4),
        hide_index=True,
        width="stretch"
    )

    fig, ax = plt.subplots()

    ax.plot(
        threshold_df["threshold"],
        threshold_df["precision"],
        marker="o",
        label="Precision"
    )

    ax.plot(
        threshold_df["threshold"],
        threshold_df["recall"],
        marker="o",
        label="Recall"
    )

    ax.plot(
        threshold_df["threshold"],
        threshold_df["f1"],
        marker="o",
        label="F1"
    )

    ax.set(
        xlabel="Classification threshold",
        ylabel="Score",
        ylim=(0, 1),
        title="Threshold trade-off"
    )

    ax.legend()

    st.pyplot(fig)

    plt.close(fig)


    # -----------------------------------------------------
    # PROBABILITY CALIBRATION
    # -----------------------------------------------------

    st.subheader("6. Probability calibration")

    cal = r["models"][selected]["calibration"]

    cal_left, cal_right = st.columns([2, 1])

    with cal_left:

        fig, ax = plt.subplots()

        ax.plot(
            cal["mean_predicted_by_bin"],
            cal["fraction_positive_by_bin"],
            marker="o",
            label="Observed"
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Perfect calibration"
        )

        ax.set(
            xlabel="Mean predicted probability",
            ylabel="Observed positive fraction",
            title="Calibration curve",
            xlim=(0, 1),
            ylim=(0, 1)
        )

        ax.legend()

        st.pyplot(fig)

        plt.close(fig)

    with cal_right:

        st.metric(
            "Brier score",
            f"{cal['brier_score']:.4f}"
        )

        st.caption(
            "Lower Brier score indicates better probabilistic "
            "accuracy. Compare alongside prevalence and use-case context."
        )


    # -----------------------------------------------------
    # FEATURE STABILITY (PSI) - FIXED
    # -----------------------------------------------------

    st.subheader("7. Feature stability (PSI)")

    psi_rows = [

        {
            "Feature": k,
            "PSI": v,

            "Indicative flag":
                "High" if v >= 0.25
                else "Moderate" if v >= 0.10
                else "Low"

        }

        for k, v in r["psi"].items()

    ]

    psi_df = pd.DataFrame(
        psi_rows,
        columns=[
            "Feature",
            "PSI",
            "Indicative flag"
        ]
    )

    if not psi_df.empty:

        psi_df = psi_df.sort_values(
            "PSI",
            ascending=False
        )

        st.dataframe(
            psi_df.round(4),
            hide_index=True,
            width="stretch"
        )


    if r["monitoring_status"] == "separate_monitoring_dataset":

        st.caption(
            "PSI compares training reference data with the "
            "separately uploaded monitoring dataset. Indicative "
            "conventions: below 0.10 low, 0.10–0.25 moderate, "
            "0.25 or higher high. These are not universal "
            "regulatory thresholds."
        )

    else:

        st.info(
            "No separate monitoring dataset supplied. PSI is not "
            "calculated from the random test split. Upload a "
            "later/current population sample to assess distribution shift."
        )


    # -----------------------------------------------------
    # FEATURE IMPORTANCE
    # -----------------------------------------------------

    st.subheader("8. Feature importance (permutation)")

    fi = pd.DataFrame(
        r["models"][selected]["feature_importance"]
    )

    if not fi.empty:

        st.bar_chart(
            fi.head(15).set_index("feature")
        )

    st.caption(
        "Permutation importance measures the change in final "
        "test ROC-AUC when a feature is shuffled; it is not causal evidence."
    )


    # -----------------------------------------------------
    # VALIDATION FINDINGS
    # -----------------------------------------------------

    st.subheader(
        "9. Validation findings and recommended actions"
    )

    findings = pd.DataFrame(
        r["findings"]
    )

    if not findings.empty:

        st.dataframe(
            findings,
            hide_index=True,
            width="stretch"
        )

        severity_counts = (
            findings["severity"].value_counts().to_dict()
        )

    else:

        severity_counts = {}

        st.info(
            "No validation findings were generated by the configured rules."
        )

    st.caption(
        "Finding counts: "
        + " | ".join(
            f"{k}: {v}"
            for k, v in severity_counts.items()
        )
    )


    # -----------------------------------------------------
    # SCOPE AND LIMITATIONS
    # -----------------------------------------------------

    st.subheader("10. Scope and limitations")

    st.info(
        "This prototype trains two challenger algorithms using "
        "a stratified train/validation/test split. Model selection "
        "and threshold tuning use validation data; final test data "
        "is reserved for evaluation. It does not ingest an existing "
        "production model, establish conceptual soundness, perform "
        "out-of-time backtesting, fairness or causal analysis, stress "
        "testing, reject-inference analysis, or regulatory approval. "
        "Review feature definitions, data lineage, intended use, "
        "governance and business impact separately."
    )


    # -----------------------------------------------------
    # DOWNLOAD VALIDATION REPORT
    # -----------------------------------------------------

    st.download_button(
        "Download validation report (JSON)",
        data=json.dumps(r, indent=2),
        file_name="modelguard_validation_report.json",
        mime="application/json",
        width="stretch"
    )


else:

    st.markdown("### Assessment workflow")

    st.markdown(
        "1. Upload a dataset or use the bundled synthetic example.\n"
        "2. Select the binary outcome column.\n"
        "3. Choose a holdout size and random seed in the sidebar.\n"
        "4. Run the assessment to review diagnostics and download a JSON report."
    )
