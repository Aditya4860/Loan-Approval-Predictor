import json
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from loan_predictor import config
from loan_predictor.data import RAW_DTYPES
from loan_predictor.drift import STABLE, drift_report
from loan_predictor.features import invalid_inputs
from loan_predictor.predict import (
    load_model_bundle,
    missing_columns,
    predict_applicant,
    predictions_table,
    sensitivity_curve,
    what_if,
)

SINGLE, BATCH, WHAT_IF = "Single applicant", "Batch CSV", "What-if"
CREDIT_CHOICES = {"Meets guidelines": 1.0, "Does not meet guidelines": 0.0, "Unknown": None}
NUMERIC_WHAT_IF = {
    "Loan amount (₹ thousands)": (config.LOAN_AMOUNT, 10.0, 250.0),
    "Applicant monthly income (₹)": (config.APPLICANT_INCOME, 500.0, 30000.0),
    "Co-applicant monthly income (₹)": (config.COAPPLICANT_INCOME, 0.0, 15000.0),
}
CATEGORICAL_WHAT_IF = {
    "Credit history": config.CREDIT_HISTORY,
    "Loan term (months)": config.LOAN_TERM,
    "Employment status": config.EMPLOYMENT_STATUS,
    "Education": config.EDUCATION,
    "Property area": config.PROPERTY_AREA,
    "Marital status": config.MARITAL_STATUS,
    "Dependents": config.DEPENDENTS,
}
SWEEP_POINTS = 40

st.set_page_config(page_title="Loan approval predictor", page_icon=":material/account_balance:")


@st.cache_resource
def get_bundle() -> dict[str, Any]:
    """Load the trained model and SHAP explainer once per server process."""
    return load_model_bundle()


@st.cache_data
def read_test_metrics() -> dict[str, Any] | None:
    """Headline test metrics from reports/metrics.json, if evaluation has been run."""
    if not config.METRICS_PATH.exists():
        return None
    return json.loads(config.METRICS_PATH.read_text())


def applicant_inputs(prefix: str) -> dict[str, Any]:
    """Every model input as a widget, returning a dict keyed by dataset column."""
    money, profile = st.columns(2)
    with money:
        applicant_income = st.number_input(
            "Applicant monthly income (₹)", 0, 1_000_000, 5000, 500, key=f"{prefix}_income"
        )
        coapplicant_income = st.number_input(
            "Co-applicant monthly income (₹)", 0, 1_000_000, 1500, 500, key=f"{prefix}_coincome"
        )
        loan_amount = st.number_input(
            "Loan amount (₹ thousands)", 1, 100_000, 30, 5, key=f"{prefix}_loan"
        )
        loan_term = st.selectbox(
            "Loan term (months)", config.LOAN_TERM_OPTIONS, index=4, key=f"{prefix}_term"
        )
        credit = st.selectbox("Credit history", list(CREDIT_CHOICES), key=f"{prefix}_credit")
    with profile:
        employment = st.selectbox(
            "Employment status",
            config.CATEGORY_LEVELS[config.EMPLOYMENT_STATUS],
            key=f"{prefix}_employment",
        )
        education = st.selectbox(
            "Education", config.CATEGORY_LEVELS[config.EDUCATION], key=f"{prefix}_education"
        )
        area = st.selectbox(
            "Property area",
            config.CATEGORY_LEVELS[config.PROPERTY_AREA],
            index=1,
            key=f"{prefix}_area",
        )
        married = st.selectbox(
            "Married",
            config.CATEGORY_LEVELS[config.MARITAL_STATUS],
            index=1,
            key=f"{prefix}_married",
        )
        dependents = st.selectbox(
            "Dependents", config.CATEGORY_LEVELS[config.DEPENDENTS], key=f"{prefix}_dependents"
        )
    return {
        config.APPLICANT_INCOME: float(applicant_income),
        config.COAPPLICANT_INCOME: float(coapplicant_income),
        config.LOAN_AMOUNT: float(loan_amount),
        config.LOAN_TERM: int(loan_term),
        config.CREDIT_HISTORY: CREDIT_CHOICES[credit],
        config.EMPLOYMENT_STATUS: employment,
        config.MARITAL_STATUS: married,
        config.DEPENDENTS: dependents,
        config.EDUCATION: education,
        config.PROPERTY_AREA: area,
    }


def show_decision(result: dict[str, Any]) -> None:
    """Decision banner plus probability and affordability metrics."""
    if result["approved"]:
        st.success("Approve", icon=":material/check_circle:")
    else:
        st.error("Reject", icon=":material/cancel:")
    with st.container(horizontal=True):
        st.metric("Approval probability", f"{result['approval_probability']:.1%}", border=True)
        st.metric("Predicted risk", f"{result['risk_probability']:.1%}", border=True)
        st.metric("Reject at risk ≥", f"{result['threshold']:.0%}", border=True)
    with st.container(horizontal=True):
        st.metric("EMI (principal only)", f"₹{result['emi']:,.0f}", border=True)
        st.metric("Debt-to-income", f"{result['dti']:.1%}", border=True)
        st.metric("Loan-to-income", f"{result['lti']:.2f}x", border=True)


def show_unusual_inputs(result: dict[str, Any]) -> None:
    """Warn when an input lies outside the range most training applicants had."""
    for item in result["unusual_inputs"]:
        st.warning(item["text"], icon=":material/explore_off:")


def show_reasons(result: dict[str, Any]) -> None:
    """The SHAP-based reasons behind one decision, in plain language."""
    st.subheader("Why", divider="gray")
    for reason in result["reasons"]:
        icon = (
            ":material/trending_up:"
            if reason["direction"] == "increases_risk"
            else ":material/trending_down:"
        )
        st.markdown(f"{icon} {reason['text']}")
    st.caption(
        "Reasons are the inputs with the largest SHAP contributions to this applicant's "
        "predicted risk. They describe the model, not a causal effect."
    )


def single_mode(bundle: dict[str, Any]) -> None:
    """Score one applicant entered in a form."""
    with st.form("single_form"):
        applicant = applicant_inputs("single")
        submitted = st.form_submit_button("Predict", type="primary", icon=":material/insights:")
    if submitted:
        result = predict_applicant(applicant, bundle)
        show_decision(result)
        show_unusual_inputs(result)
        show_reasons(result)


def read_uploaded_csv(source: Any) -> pd.DataFrame:
    """Read a CSV with Dependents kept as text."""
    return pd.read_csv(source, dtype={config.DEPENDENTS: RAW_DTYPES[config.DEPENDENTS]})


def without_invalid_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """List rows with invalid values and drop them; blank values stay, the model imputes them."""
    problems = invalid_inputs(frame)
    if problems.empty:
        return frame
    invalid_rows = problems["row"].unique()
    st.warning(
        f"{len(invalid_rows)} of {len(frame)} rows have invalid values and were not scored. "
        "Fix them and upload the file again. Blank cells are allowed: the model imputes them.",
        icon=":material/warning:",
    )
    st.dataframe(
        problems.assign(row=frame.index.get_indexer(problems["row"]) + 1),
        column_config={"row": st.column_config.NumberColumn("Data row", format="%d")},
        hide_index=True,
        key="invalid_rows",
    )
    return frame.drop(index=invalid_rows)


def batch_mode(bundle: dict[str, Any]) -> None:
    """Score every row of an uploaded CSV, or of the bundled sample file."""
    st.caption("Required columns: " + ", ".join(config.FEATURE_COLUMNS))
    uploaded = st.file_uploader("Applicant CSV", type=["csv"])
    use_sample = st.button("Use the sample file", icon=":material/description:", key="use_sample")
    if uploaded is None and not use_sample:
        return
    frame = read_uploaded_csv(uploaded if uploaded is not None else config.SAMPLE_BATCH_PATH)
    absent = missing_columns(frame)
    if absent:
        st.error(f"Missing required columns: {', '.join(absent)}", icon=":material/error:")
        return
    frame = without_invalid_rows(frame)
    if frame.empty:
        return
    table = predictions_table(frame, bundle)
    approved = int((table["decision"] == "approve").sum())
    with st.container(horizontal=True):
        st.metric("Applicants", len(table), border=True)
        st.metric("Approved", approved, border=True)
        st.metric("Rejected", len(table) - approved, border=True)
    st.dataframe(
        table,
        column_config={
            "risk_probability": st.column_config.ProgressColumn(
                "Risk", format="percent", min_value=0.0, max_value=1.0
            ),
            "approval_probability": st.column_config.NumberColumn("Approval", format="percent"),
            "top_reasons": st.column_config.TextColumn("Top reasons", width="large"),
            "unusual_inputs": st.column_config.TextColumn("Outside training range", width="large"),
        },
        hide_index=True,
    )
    st.download_button(
        "Download predictions",
        table.to_csv(index=False).encode("utf-8"),
        file_name="loan_predictions.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    show_drift(drift_report(frame, bundle.get("reference_distribution", {})))


def show_drift(report: dict[str, Any]) -> None:
    """Population stability of each input in the batch against the training applicants."""
    st.subheader("Does this batch look like the training data?", divider="gray")
    if not report["checked"]:
        st.caption(f"{report['detail']} This batch has {report['rows']} rows.")
        return
    shifted = [item for item in report["features"] if item["level"] != STABLE]
    if shifted:
        st.warning(
            f"{report['detail']}. Predictions for this batch rest on inputs that differ from "
            "training, so check them before relying on them.",
            icon=":material/query_stats:",
        )
    else:
        st.success("No input shifted beyond the usual PSI limit of 0.1.", icon=":material/check:")
    st.dataframe(
        pd.DataFrame(report["features"])[["label", "psi", "level"]],
        column_config={
            "label": "Input",
            "psi": st.column_config.NumberColumn("PSI", format="%.3f"),
            "level": "Reading",
        },
        hide_index=True,
        key="drift_table",
    )
    st.caption(
        "Population Stability Index against training: under 0.1 stable, 0.1 to 0.25 a moderate "
        "shift, above 0.25 a major shift."
    )


def changed_value_input(label: str, base: dict[str, Any]) -> Any:
    """A widget for the new value of the chosen field, defaulting to the base value."""
    if label in NUMERIC_WHAT_IF:
        column, _, _ = NUMERIC_WHAT_IF[label]
        return float(
            st.number_input(f"New {label.lower()}", 0.0, 1_000_000.0, base[column], key="new")
        )
    column = CATEGORICAL_WHAT_IF[label]
    if column == config.CREDIT_HISTORY:
        choice = st.selectbox("New credit history", list(CREDIT_CHOICES), key="new_credit")
        return CREDIT_CHOICES[choice]
    options = (
        config.LOAN_TERM_OPTIONS if column == config.LOAN_TERM else config.CATEGORY_LEVELS[column]
    )
    return st.selectbox(f"New {label.lower()}", options, key="new_choice")


def sweep_chart(base: dict[str, Any], label: str, bundle: dict[str, Any]) -> alt.Chart:
    """Approval probability across a numeric field's range, with the approval cut-off marked."""
    column, low, high = NUMERIC_WHAT_IF[label]
    values = np.linspace(low, high, SWEEP_POINTS).round(0).tolist()
    curve = sensitivity_curve(base, column, values, bundle)
    curve["field"] = curve[column]
    line = (
        alt.Chart(curve)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("field:Q", title=label),
            y=alt.Y(
                "approval_probability:Q",
                title="Approval probability",
                scale=alt.Scale(domain=[0, 1]),
            ),
            tooltip=[
                alt.Tooltip("field:Q", title=label),
                alt.Tooltip("approval_probability:Q", format=".1%"),
                "decision:N",
            ],
        )
    )
    cutoff = 1.0 - bundle["threshold"]
    rule = (
        alt.Chart(pd.DataFrame({"cutoff": [cutoff]}))
        .mark_rule(strokeDash=[4, 4])
        .encode(y="cutoff:Q")
    )
    return training_band(bundle, column, low, high) + line + rule


def training_band(bundle: dict[str, Any], column: str, low: float, high: float) -> alt.Chart:
    """A shaded band over the part of the sweep that most training applicants fall in."""
    typical_low, typical_high = bundle.get("training_ranges", {}).get(column, [low, high])
    band = pd.DataFrame({"start": [max(low, typical_low)], "end": [min(high, typical_high)]})
    return (
        alt.Chart(band)
        .mark_rect(opacity=0.12)
        .encode(
            x="start:Q",
            x2="end:Q",
            tooltip=[
                alt.Tooltip("start:Q", title="Typical from"),
                alt.Tooltip("end:Q", title="to"),
            ],
        )
    )


def what_if_mode(bundle: dict[str, Any]) -> None:
    """Change one input and compare probability, decision and reasons before and after."""
    st.caption("Set a base applicant, then change one input to see what moves the decision.")
    with st.expander("Base applicant", expanded=True, icon=":material/person:"):
        base = applicant_inputs("whatif")
    label = st.selectbox("Input to change", [*NUMERIC_WHAT_IF, *CATEGORICAL_WHAT_IF], key="field")
    column = NUMERIC_WHAT_IF[label][0] if label in NUMERIC_WHAT_IF else CATEGORICAL_WHAT_IF[label]
    new_value = changed_value_input(label, base)
    comparison = what_if(base, {column: new_value}, bundle)
    before, after = comparison["before"], comparison["after"]
    with st.container(horizontal=True):
        st.metric(
            "Approval probability, before", f"{before['approval_probability']:.1%}", border=True
        )
        st.metric(
            "Approval probability, after",
            f"{after['approval_probability']:.1%}",
            delta=f"{comparison['approval_probability_change'] * 100:+.1f} pts",
            border=True,
        )
        st.metric("Decision, before", before["decision"].title(), border=True)
        st.metric("Decision, after", after["decision"].title(), border=True)
    if comparison["decision_changed"]:
        st.warning(
            f"Changing {label.lower()} flips the decision to {after['decision']}.",
            icon=":material/swap_horiz:",
        )
    show_unusual_inputs(after)
    show_reasons(after)
    if label in NUMERIC_WHAT_IF:
        st.subheader("Sensitivity", divider="gray")
        st.altair_chart(sweep_chart(base, label, bundle))
        st.caption(
            "Dashed line: approval probability needed for approval at the cost-based threshold. "
            "Shaded band: the range 98% of training applicants fall in; outside it the curve "
            "is an extrapolation."
        )


st.title("Loan approval predictor")
metrics = read_test_metrics()
if metrics is not None:
    test = metrics["test"]["metrics"]
    model_name = metrics["model"]["model_name"].replace("_", " ")
    threshold = metrics["model"]["threshold"]
    st.caption(
        f"Calibrated {model_name} · test ROC-AUC {test['roc_auc']:.3f} · "
        f"rejects when predicted risk ≥ {threshold:.0%} · trained on synthetic data"
    )

try:
    model_bundle = get_bundle()
except FileNotFoundError as error:
    st.error(str(error), icon=":material/error:")
    st.stop()

mode = st.segmented_control(
    "Mode", [SINGLE, BATCH, WHAT_IF], default=SINGLE, required=True, key="mode"
)
if mode == SINGLE:
    single_mode(model_bundle)
elif mode == BATCH:
    batch_mode(model_bundle)
else:
    what_if_mode(model_bundle)
