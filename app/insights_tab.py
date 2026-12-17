from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from loan_predictor import config
from loan_predictor.dashboard import (
    baseline_comparison_table,
    cheapest_threshold,
    cost_tradeoff,
    held_out_metric_rows,
    load_report,
)
from loan_predictor.metrics import bayes_threshold

FIGURES = {
    "ROC curve": "roc.png",
    "Precision-recall": "pr.png",
    "Calibration": "calibration.png",
    "Confusion matrix": "confusion_matrix.png",
    "Threshold cost (training)": "threshold_cost.png",
}


def show_headline(metrics: dict[str, Any]) -> None:
    """Metric tiles for the held-out test set, each with its 95% interval."""
    test = metrics["test"]
    tiles = [
        ("ROC-AUC", "roc_auc", ".3f"),
        ("PR-AUC", "pr_auc", ".3f"),
        ("Risky applicants rejected", "recall", ".1%"),
        ("Expected cost per applicant", "expected_cost_per_applicant", ".3f"),
    ]
    with st.container(horizontal=True):
        for label, key, spec in tiles:
            interval = test["ci95"][key]
            st.metric(
                label,
                format(test["metrics"][key], spec),
                border=True,
                help=f"95% bootstrap interval {interval['lower']:{spec}} to "
                f"{interval['upper']:{spec}}",
            )


def show_tables(metrics: dict[str, Any]) -> None:
    """All test metrics, then the comparison with the original model."""
    st.dataframe(
        held_out_metric_rows(metrics),
        column_config={
            "metric": "Metric",
            "value": st.column_config.NumberColumn("Value", format="%.3f"),
            "ci_lower": st.column_config.NumberColumn("95% CI from", format="%.3f"),
            "ci_upper": st.column_config.NumberColumn("to", format="%.3f"),
        },
        hide_index=True,
        key="test_metrics",
    )
    st.subheader("Against the original model", divider="gray")
    st.dataframe(
        baseline_comparison_table(metrics),
        column_config={
            "metric": "Metric",
            "original": st.column_config.NumberColumn("Original", format="%.3f"),
            "final": st.column_config.NumberColumn("Final", format="%.3f"),
            "change": st.column_config.NumberColumn("Change", format="%+.3f"),
            "change_ci_lower": st.column_config.NumberColumn("95% CI from", format="%+.3f"),
            "change_ci_upper": st.column_config.NumberColumn("to", format="%+.3f"),
        },
        hide_index=True,
        key="baseline_comparison",
    )
    st.caption("Both models scored on the same held-out applicants; intervals are paired.")


def show_figures() -> None:
    """The evaluation figures written by make evaluate."""
    available = {name: config.FIGURES_DIR / file for name, file in FIGURES.items()}
    available = {name: path for name, path in available.items() if path.exists()}
    if not available:
        return
    st.subheader("Figures", divider="gray")
    for tab, path in zip(st.tabs(list(available)), available.values(), strict=True):
        with tab:
            st.image(str(path))


def tradeoff_chart(tradeoff: pd.DataFrame, marks: dict[str, float]) -> alt.Chart:
    """Expected cost against threshold, with the chosen thresholds marked."""
    line = (
        alt.Chart(tradeoff)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("threshold:Q", title="Reject when predicted risk is at least"),
            y=alt.Y("expected_cost:Q", title="Expected cost per applicant"),
            tooltip=[
                alt.Tooltip("threshold:Q", format=".2f"),
                alt.Tooltip("expected_cost:Q", format=".3f"),
                alt.Tooltip("approval_rate:Q", format=".1%"),
                alt.Tooltip("risky_rejected:Q", format=".1%", title="risky rejected"),
            ],
        )
    )
    rules = (
        alt.Chart(pd.DataFrame({"threshold": list(marks.values()), "mark": list(marks)}))
        .mark_rule(strokeDash=[4, 4])
        .encode(x="threshold:Q", color=alt.Color("mark:N", title=None), tooltip=["mark:N"])
    )
    return line + rules


def show_cost_explorer(deployed_threshold: float) -> None:
    """Change the cost of each error and see the threshold and approval rate it implies."""
    st.subheader("What if the costs were different?", divider="gray")
    if not config.TEST_PREDICTIONS_PATH.exists():
        st.info("Run `make evaluate` to create the test predictions this explorer uses.")
        return
    predictions = pd.read_csv(config.TEST_PREDICTIONS_PATH)
    left, right = st.columns(2)
    cost_approval = left.slider(
        "Cost of approving a risky applicant",
        1.0,
        20.0,
        config.COST_FALSE_APPROVAL,
        0.5,
        key="cost_false_approval",
    )
    cost_rejection = right.slider(
        "Cost of rejecting a good applicant",
        0.5,
        5.0,
        config.COST_FALSE_REJECTION,
        0.5,
        key="cost_false_rejection",
    )
    tradeoff = cost_tradeoff(
        predictions["is_high_risk"], predictions["risk_probability"], cost_approval, cost_rejection
    )
    best = cheapest_threshold(tradeoff)
    theory = bayes_threshold(cost_approval, cost_rejection)
    with st.container(horizontal=True):
        st.metric("Theoretical threshold", f"{theory:.2f}", border=True)
        st.metric("Cheapest on this sample", f"{best['threshold']:.2f}", border=True)
        st.metric("Approval rate there", f"{best['approval_rate']:.1%}", border=True)
        st.metric("Risky applicants rejected", f"{best['risky_rejected']:.1%}", border=True)
    marks = {"theoretical": theory, "deployed": deployed_threshold}
    st.altair_chart(tradeoff_chart(tradeoff, marks))
    st.caption(
        "Computed on the held-out test predictions for illustration only. The deployed threshold "
        "was chosen on out-of-fold training predictions; choosing it here would fit the test set. "
        "To change the policy, edit the costs in config.py and run `make train`."
    )


def render(bundle: dict[str, Any]) -> None:
    """The Model insights tab."""
    metrics = load_report(config.METRICS_PATH)
    if metrics is None:
        st.info("Run `make evaluate` to create reports/metrics.json.")
        return
    st.caption(
        f"{metrics['test']['rows']:,} held-out applicants, scored once after all choices were "
        "made on the training split. Hover a tile for its 95% interval."
    )
    show_headline(metrics)
    show_tables(metrics)
    show_figures()
    show_cost_explorer(bundle["threshold"])
