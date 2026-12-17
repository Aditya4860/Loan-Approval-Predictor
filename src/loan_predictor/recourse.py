from typing import Any

import numpy as np
import pandas as pd

from loan_predictor import config
from loan_predictor.explain import FEATURE_LABELS
from loan_predictor.predict import APPROVE, load_model_bundle, predict_applicant, score_frame
from loan_predictor.ranges import formatted

GRID_POINTS = 40


def present(value: Any) -> bool:
    """True when a raw input holds a usable value."""
    return value is not None and not (isinstance(value, float) and np.isnan(value))


def loan_candidates(applicant: dict[str, Any], ranges: dict[str, list[float]]) -> list[dict]:
    """Smaller loans down to the training minimum, smallest reduction first."""
    current = applicant.get(config.LOAN_AMOUNT)
    floor = ranges.get(config.LOAN_AMOUNT, [config.RECOURSE_MIN_LOAN, None])[0]
    if not present(current) or current <= floor:
        return []
    values = np.unique(np.round(np.linspace(floor, current, GRID_POINTS)[:-1]))[::-1]
    return [
        {config.LOAN_AMOUNT: float(value), "effort": (current - value) / current}
        for value in values
        if value < current
    ]


def term_candidates(applicant: dict[str, Any], ranges: dict[str, list[float]]) -> list[dict]:
    """Longer standard terms within the training range, shortest extension first."""
    current = applicant.get(config.LOAN_TERM)
    ceiling = ranges.get(config.LOAN_TERM, [None, max(config.LOAN_TERM_OPTIONS)])[1]
    if not present(current):
        return []
    return [
        {config.LOAN_TERM: term, "effort": (term - current) / current}
        for term in config.LOAN_TERM_OPTIONS
        if current < term <= ceiling
    ]


def coapplicant_candidates(applicant: dict[str, Any], ranges: dict[str, list[float]]) -> list[dict]:
    """More co-applicant income up to the training maximum, smallest addition first."""
    current = applicant.get(config.COAPPLICANT_INCOME) or 0.0
    income = (applicant.get(config.APPLICANT_INCOME) or 0.0) + current
    ceiling = ranges.get(config.COAPPLICANT_INCOME, [None, current])[1]
    if ceiling <= current:
        return []
    values = np.unique(np.round(np.linspace(current, ceiling, GRID_POINTS + 1)[1:], -2))
    return [
        {config.COAPPLICANT_INCOME: float(value), "effort": (value - current) / max(income, 1.0)}
        for value in values
        if value > current
    ]


def credit_candidates(applicant: dict[str, Any]) -> list[dict]:
    """Meeting credit guidelines when not yet met; it takes months, so it ranks last."""
    if applicant.get(config.CREDIT_HISTORY) == 1.0:
        return []
    return [{config.CREDIT_HISTORY: 1.0, "effort": 0.0}]


def single_change_candidates(
    applicant: dict[str, Any], ranges: dict[str, list[float]]
) -> list[dict]:
    """Every one-input change worth scoring."""
    return [
        *loan_candidates(applicant, ranges),
        *term_candidates(applicant, ranges),
        *coapplicant_candidates(applicant, ranges),
        *credit_candidates(applicant),
    ]


def paired_candidates(applicant: dict[str, Any], ranges: dict[str, list[float]]) -> list[dict]:
    """A smaller loan combined with a longer term, for when no single change is enough."""
    return [
        {**loan, **term, "effort": loan["effort"] + term["effort"]}
        for loan in loan_candidates(applicant, ranges)
        for term in term_candidates(applicant, ranges)
    ]


def scored(
    applicant: dict[str, Any], candidates: list[dict], bundle: dict[str, Any]
) -> pd.DataFrame:
    """Each candidate with its approval probability and decision."""
    if not candidates:
        return pd.DataFrame()
    changes = [{key: value for key, value in c.items() if key != "effort"} for c in candidates]
    frame = pd.DataFrame([{**applicant, **change} for change in changes])
    scores = score_frame(frame[config.FEATURE_COLUMNS], bundle)
    table = pd.DataFrame(candidates)
    table["changes"] = changes
    table["approval_probability"] = scores["approval_probability"].to_numpy()
    table["decision"] = scores["decision"].to_numpy()
    return table


def change_text(feature: str, before: Any, after: Any) -> str:
    """One suggested change in plain words."""
    if feature == config.LOAN_AMOUNT:
        return f"Borrow {formatted(feature, after)} instead of {formatted(feature, before)}"
    if feature == config.LOAN_TERM:
        return f"Choose a {after:.0f}-month term instead of {before:.0f} months"
    if feature == config.COAPPLICANT_INCOME:
        return (
            f"Add co-applicant income of {formatted(feature, after)} "
            f"(now {formatted(feature, before or 0.0)})"
        )
    return "Bring your credit history up to the lender's guidelines"


def as_option(applicant: dict[str, Any], row: pd.Series) -> dict[str, Any]:
    """A scored candidate in the shape the app and API return."""
    changes = [
        {
            "feature": feature,
            "label": FEATURE_LABELS.get(feature, feature),
            "current": applicant.get(feature),
            "suggested": value,
            "text": change_text(feature, applicant.get(feature), value),
        }
        for feature, value in row["changes"].items()
    ]
    return {
        "changes": changes,
        "approval_probability": round(float(row["approval_probability"]), 4),
        "text": " and ".join(change["text"] for change in changes) + ".",
    }


def cheapest_per_feature(table: pd.DataFrame) -> pd.DataFrame:
    """The least effortful approving candidate for each set of changed inputs."""
    if table.empty:
        return table
    approving = table[table["decision"] == APPROVE].copy()
    approving["changed"] = approving["changes"].map(lambda change: tuple(sorted(change)))
    approving["slow"] = approving["changes"].map(lambda change: config.CREDIT_HISTORY in change)
    cheapest = approving.sort_values("effort").drop_duplicates("changed")
    return cheapest.sort_values(["slow", "effort"])


def recourse_options(
    applicant: dict[str, Any], bundle: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The smallest changes an applicant controls that would turn a rejection into an approval."""
    active = bundle or load_model_bundle()
    base = {column: applicant.get(column) for column in config.FEATURE_COLUMNS}
    if predict_applicant(base, active)["decision"] == APPROVE:
        return {"already_approved": True, "options": [], "detail": "Already approved."}
    ranges = active.get("training_ranges", {})
    found = cheapest_per_feature(scored(base, single_change_candidates(base, ranges), active))
    if found.empty:
        found = cheapest_per_feature(scored(base, paired_candidates(base, ranges), active))
    options = [
        as_option(base, row) for _, row in found.head(config.MAX_RECOURSE_OPTIONS).iterrows()
    ]
    detail = (
        f"{len(options)} way(s) to reach approval within the range of past applicants."
        if options
        else "No change within the range of past applicants reaches approval."
    )
    return {"already_approved": False, "options": options, "detail": detail}
