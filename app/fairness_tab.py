import altair as alt
import pandas as pd
import streamlit as st
from components import percent_column

from loan_predictor import config
from loan_predictor.dashboard import gap_table, group_rates_table, load_report

AUDITS = {
    "Held-out test set": "test_audits",
    "Training set, out-of-fold": "training_audits",
}
RATE_LABELS = {
    "approval_rate": "Approval rate",
    "creditworthy_approved": "Creditworthy applicants approved",
    "risky_approved": "Risky applicants approved",
}


def show_verdict(gaps: pd.DataFrame) -> None:
    """Which gaps between groups survive correction for testing many of them at once."""
    significant = gaps[gaps["significant"]]
    if significant.empty:
        st.success(
            f"No gap between groups survives Holm correction at the "
            f"{config.FAIRNESS_ALPHA:.0%} level on this data.",
            icon=":material/balance:",
        )
        return
    for _, row in significant.iterrows():
        st.warning(
            f"{row['attribute']}: the gap in {row['rate'].lower()} is {row['gap']:.1%} "
            f"(95% CI {row['ci_lower']:.1%} to {row['ci_upper']:.1%}, "
            f"Holm p = {row['p_value_holm']:.3f}).",
            icon=":material/balance:",
        )


def rates_chart(rates: pd.DataFrame) -> alt.Chart:
    """Per-group rates for one attribute, one bar group per rate."""
    long = rates.melt(
        id_vars=["group", "applicants"],
        value_vars=list(RATE_LABELS),
        var_name="rate",
        value_name="value",
    ).assign(rate=lambda frame: frame["rate"].map(RATE_LABELS))
    return (
        alt.Chart(long)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("group:N", title=None),
            x=alt.X(
                "value:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])
            ),
            color=alt.Color("group:N", legend=None),
            row=alt.Row("rate:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
            tooltip=["group:N", "rate:N", alt.Tooltip("value:Q", format=".1%"), "applicants:Q"],
        )
        .properties(height=alt.Step(18))
    )


def render() -> None:
    """The Fairness tab."""
    fairness = load_report(config.FAIRNESS_METRICS_PATH)
    if fairness is None:
        st.info("Run `make evaluate` to create reports/fairness_metrics.json.")
        return
    st.caption(
        "Approval and error rates by applicant group, from the fairness audit. Gaps carry "
        "bootstrap intervals and permutation p-values corrected with Holm's method, because "
        "many gaps are tested at once."
    )
    audit_label = st.segmented_control(
        "Data", list(AUDITS), default=next(iter(AUDITS)), required=True, key="fairness_audit"
    )
    audit = AUDITS[audit_label]
    gaps = gap_table(fairness, audit)
    show_verdict(gaps)
    rates = group_rates_table(fairness, audit)
    attribute = st.selectbox("Attribute", rates["attribute"].unique(), key="fairness_attribute")
    selected = rates[rates["attribute"] == attribute]
    st.altair_chart(rates_chart(selected))
    st.dataframe(
        selected.drop(columns="attribute"),
        column_config={
            "group": "Group",
            "applicants": "Applicants",
            "approval_rate": percent_column("Approval rate"),
            "historical_approval_rate": percent_column("Historical approval rate"),
            "creditworthy_approved": percent_column("Creditworthy approved"),
            "risky_approved": percent_column("Risky approved"),
        },
        hide_index=True,
        key="fairness_rates",
    )
    st.subheader("Largest gap per attribute and rate", divider="gray")
    st.dataframe(
        gaps,
        column_config={
            "attribute": "Attribute",
            "rate": "Rate",
            "gap": percent_column("Gap"),
            "ci_lower": percent_column("95% CI from"),
            "ci_upper": percent_column("to"),
            "p_value_holm": st.column_config.NumberColumn("Holm p", format="%.3f"),
            "significant": st.column_config.CheckboxColumn("Significant"),
        },
        hide_index=True,
        key="fairness_gaps",
    )
    if config.FAIRNESS_REPORT_PATH.exists():
        with st.expander("Full fairness report", icon=":material/description:"):
            st.markdown(config.FAIRNESS_REPORT_PATH.read_text(encoding="utf-8"))
