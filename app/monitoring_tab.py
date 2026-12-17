from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from components import percent_column, show_drift

from loan_predictor import config
from loan_predictor.dashboard import load_report
from loan_predictor.decision_log import (
    decision_log_frame,
    decision_log_path,
    decision_log_summary,
    decisions_by_day,
)
from loan_predictor.drift import drift_report

RECENT_ROWS = 50


def log_lines(uploaded: Any) -> tuple[list[str], str] | None:
    """Lines of an uploaded log, or of the API's configured log, with where they came from."""
    if uploaded is not None:
        return uploaded.getvalue().decode("utf-8").splitlines(), uploaded.name
    path = decision_log_path()
    if path is not None and path.exists():
        return path.read_text(encoding="utf-8").splitlines(), str(path)
    return None


def show_reference_check() -> None:
    """Evidence that the drift check is quiet on similar data and fires on a known shift."""
    summary = load_report(config.MONITORING_PATH)
    if summary is None:
        return
    with st.expander("How the checks behave on known data", icon=":material/science:"):
        test, control = summary["test_set"], summary["loan_amount_multiplied"]
        unusual = summary["unusual_inputs_on_test_set"]
        st.markdown(
            f"- Held-out test set: largest PSI {test['max_psi']:.3f} "
            f"({test['max_psi_feature'].lower()}), below the 0.1 limit.\n"
            f"- Same applicants with loans multiplied by {control['factor']:g}: PSI "
            f"{control['max_psi']:.2f} for {control['max_psi_feature'].lower()}.\n"
            f"- {unusual['share_with_any']:.1%} of test applicants have an input outside the "
            "training range."
        )


def show_summary(log: pd.DataFrame) -> None:
    """Headline numbers of the logged decisions."""
    summary = decision_log_summary(log)
    with st.container(horizontal=True):
        st.metric("Decisions", f"{summary['decisions']:,}", border=True)
        st.metric("Approval rate", f"{summary['approval_rate']:.1%}", border=True)
        st.metric("Mean predicted risk", f"{summary['mean_risk']:.1%}", border=True)
        st.metric(
            "With an out-of-range input", f"{summary['share_with_unusual_inputs']:.1%}", border=True
        )
    st.caption(f"From {summary['first']:%d %b %Y %H:%M} to {summary['last']:%d %b %Y %H:%M} UTC.")


def show_charts(log: pd.DataFrame) -> None:
    """Decisions per day and the distribution of predicted risk."""
    daily = decisions_by_day(log)
    left, right = st.columns(2)
    with left:
        st.markdown("**Decisions per day**")
        st.altair_chart(
            alt.Chart(daily)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("day:T", title=None),
                y=alt.Y("decisions:Q", title="Decisions"),
                tooltip=["day:T", "decisions:Q", alt.Tooltip("approval_rate:Q", format=".1%")],
            )
        )
    with right:
        st.markdown("**Predicted risk**")
        st.altair_chart(
            alt.Chart(log)
            .mark_bar()
            .encode(
                x=alt.X("risk_probability:Q", bin=alt.Bin(maxbins=20), title="Predicted risk"),
                y=alt.Y("count():Q", title="Decisions"),
                color=alt.Color("decision:N", title="Decision"),
            )
        )


def render(bundle: dict[str, Any]) -> None:
    """The Monitoring tab: decisions logged by the API, their drift and range flags."""
    st.caption(
        f"Reads the API's decision log (set {config.DECISION_LOG_ENV} before starting the API) "
        "or a log file you upload. Outcomes are not known yet when a decision is made, so this "
        "watches the inputs and decisions, not accuracy."
    )
    uploaded = st.file_uploader("Decision log (.jsonl)", type=["jsonl"], key="log_upload")
    source = log_lines(uploaded)
    show_reference_check()
    if source is None:
        st.info(
            f"No decision log yet. Start the API with {config.DECISION_LOG_ENV}="
            "logs/decisions.jsonl, send it some requests, then come back.",
            icon=":material/info:",
        )
        return
    lines, origin = source
    log = decision_log_frame(lines)
    if log.empty:
        st.info(f"{origin} has no decisions yet.", icon=":material/info:")
        return
    st.caption(f"Source: {origin}")
    show_summary(log)
    show_charts(log)
    report = drift_report(log[config.FEATURE_COLUMNS], bundle.get("reference_distribution", {}))
    show_drift(report, "Do logged applicants look like the training data?", "log_drift")
    st.subheader("Most recent decisions", divider="gray")
    st.dataframe(
        log.sort_values("logged_at", ascending=False).head(RECENT_ROWS),
        column_config={"risk_probability": percent_column("Risk")},
        hide_index=True,
        key="recent_decisions",
    )
