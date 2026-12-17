from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from loan_predictor import config
from loan_predictor.explain import (
    build_explainer,
    contributions_by_field,
    readable_and_encoded,
    reasons_for_rows,
)
from loan_predictor.features import DTI, EMI, LTI
from loan_predictor.ranges import unusual_inputs

APPROVE = "approve"
REJECT = "reject"


def load_model_bundle(path: Path | None = None) -> dict[str, Any]:
    """Load the trained artifact (default: config.MODEL_PATH) once per process, with explainer."""
    return cached_bundle(Path(path or config.MODEL_PATH))


@lru_cache(maxsize=4)
def cached_bundle(path: Path) -> dict[str, Any]:
    """Read one artifact from disk and attach a SHAP explainer to it."""
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `make train` first.")
    bundle = joblib.load(path)
    return {**bundle, "explainer": build_explainer(bundle)}


def missing_columns(frame: pd.DataFrame) -> list[str]:
    """Required input columns that are absent from the frame."""
    return [column for column in config.FEATURE_COLUMNS if column not in frame.columns]


def require_columns(frame: pd.DataFrame) -> None:
    """Raise a ValueError naming every missing input column."""
    absent = missing_columns(frame)
    if absent:
        raise ValueError(f"Missing required columns: {', '.join(absent)}.")


def scores_from(risk: np.ndarray, readable: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Decision, probabilities and affordability ratios per row."""
    return pd.DataFrame(
        {
            "decision": np.where(risk >= threshold, REJECT, APPROVE),
            "risk_probability": risk,
            "approval_probability": 1.0 - risk,
            EMI: readable[EMI].to_numpy(),
            DTI: readable[DTI].to_numpy(),
            LTI: readable[LTI].to_numpy(),
        },
        index=readable.index,
    )


def score_frame(frame: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    """Risk probability, approval probability, decision and affordability ratios per row."""
    require_columns(frame)
    inputs = frame[config.FEATURE_COLUMNS]
    readable, _ = readable_and_encoded(bundle, inputs)
    risk = bundle["model"].predict_proba(inputs)[:, 1]
    return scores_from(risk, readable, bundle["threshold"])


def result_from_row(
    scores: pd.Series, reasons: list[dict], unusual: list[dict], threshold: float
) -> dict[str, Any]:
    """Assemble the response for one applicant."""
    return {
        "decision": scores["decision"],
        "approved": scores["decision"] == APPROVE,
        "risk_probability": round(float(scores["risk_probability"]), 4),
        "approval_probability": round(float(scores["approval_probability"]), 4),
        "threshold": threshold,
        "emi": round(float(scores[EMI]), 2),
        "dti": round(float(scores[DTI]), 4),
        "lti": round(float(scores[LTI]), 4),
        "reasons": reasons,
        "unusual_inputs": unusual,
    }


def predict_applicant(
    applicant: dict[str, Any], bundle: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Decision, probabilities, ratios and top SHAP reasons for one applicant."""
    frame = pd.DataFrame([{column: applicant.get(column) for column in config.FEATURE_COLUMNS}])
    return predict_applicants(frame, bundle)[0]


def predict_applicants(
    frame: pd.DataFrame, bundle: dict[str, Any] | None = None, with_reasons: bool = True
) -> list[dict[str, Any]]:
    """Predictions for many applicants, each in the same shape as predict_applicant."""
    active = bundle or load_model_bundle()
    require_columns(frame)
    inputs = frame[config.FEATURE_COLUMNS]
    readable, encoded = readable_and_encoded(active, inputs)
    scores = scores_from(active["model"].predict_proba(inputs)[:, 1], readable, active["threshold"])
    contributions = (
        ranked_contributions(contributions_by_field(active["explainer"], encoded), readable)
        if with_reasons
        else [[] for _ in range(len(frame))]
    )
    ranges = active.get("training_ranges", {})
    return [
        {
            **result_from_row(
                scores.iloc[position],
                contributions[position][: config.TOP_REASONS],
                unusual_inputs(readable.iloc[position], ranges),
                active["threshold"],
            ),
            "contributions": contributions[position],
        }
        for position in range(len(frame))
    ]


def ranked_contributions(
    contributions: pd.DataFrame, readable: pd.DataFrame
) -> list[list[dict[str, Any]]]:
    """Every field's contribution per row, largest effect first; the top ones are the reasons."""
    return reasons_for_rows(contributions, readable, top_k=len(contributions.columns))


def predictions_table(frame: pd.DataFrame, bundle: dict[str, Any] | None = None) -> pd.DataFrame:
    """The input rows with decision, probabilities, ratios and the top reason appended."""
    results = predict_applicants(frame, bundle)
    table = frame.copy()
    for column in ["decision", "risk_probability", "approval_probability", EMI, DTI, LTI]:
        table[column] = [result[column] for result in results]
    table["top_reasons"] = [
        "; ".join(reason["text"] for reason in result["reasons"]) for result in results
    ]
    table["unusual_inputs"] = [
        "; ".join(item["text"] for item in result["unusual_inputs"]) for result in results
    ]
    return table


def what_if(
    base: dict[str, Any], overrides: dict[str, Any], bundle: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Compare the prediction for a base applicant with one after changing some inputs."""
    before = predict_applicant(base, bundle)
    after = predict_applicant({**base, **overrides}, bundle)
    return {
        "before": before,
        "after": after,
        "approval_probability_change": round(
            after["approval_probability"] - before["approval_probability"], 4
        ),
        "decision_changed": before["decision"] != after["decision"],
    }


def sensitivity_curve(
    base: dict[str, Any],
    field: str,
    values: list[float],
    bundle: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Approval probability and decision as one numeric field sweeps through values."""
    active = bundle or load_model_bundle()
    frame = pd.DataFrame([{**base, field: value} for value in values])
    scores = score_frame(frame, active)
    return pd.DataFrame(
        {
            field: values,
            "approval_probability": scores["approval_probability"].to_numpy(),
            "decision": scores["decision"].to_numpy(),
        }
    )
