from typing import Any

import pandas as pd
import streamlit as st

from loan_predictor.drift import STABLE


def show_drift(report: dict[str, Any], title: str, key: str) -> None:
    """Population stability of each input against the training applicants."""
    st.subheader(title, divider="gray")
    if not report["checked"]:
        st.caption(f"{report['detail']} This set has {report['rows']} rows.")
        return
    shifted = [item for item in report["features"] if item["level"] != STABLE]
    if shifted:
        st.warning(
            f"{report['detail']}. Predictions here rest on inputs that differ from training, "
            "so check them before relying on them.",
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
        key=key,
    )
    st.caption(
        "Population Stability Index against training: under 0.1 stable, 0.1 to 0.25 a moderate "
        "shift, above 0.25 a major shift."
    )


def percent_column(label: str) -> Any:
    """A table column shown as a percentage."""
    return st.column_config.NumberColumn(label, format="percent")
