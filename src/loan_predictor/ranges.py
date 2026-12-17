from typing import Any

import pandas as pd

from loan_predictor import config
from loan_predictor.explain import FEATURE_LABELS, describe_value
from loan_predictor.features import DTI, add_engineered_features, clean_raw_inputs

RANGE_CHECKED_FEATURES = [
    config.APPLICANT_INCOME,
    config.COAPPLICANT_INCOME,
    config.LOAN_AMOUNT,
    config.LOAN_TERM,
    DTI,
]


def training_ranges(features: pd.DataFrame) -> dict[str, list[float]]:
    """The central range of each checked input among training applicants, from config quantiles."""
    readable = add_engineered_features(clean_raw_inputs(features))
    low, high = config.TRAINING_RANGE_QUANTILES
    return {
        feature: [float(readable[feature].quantile(low)), float(readable[feature].quantile(high))]
        for feature in RANGE_CHECKED_FEATURES
    }


def formatted(feature: str, value: float) -> str:
    """A value in the same words the explanations use."""
    return describe_value(feature, pd.Series({feature: value}))


def unusual_input(feature: str, value: float, low: float, high: float) -> dict[str, Any]:
    """One input outside its training range, with a sentence saying so."""
    low_quantile, high_quantile = config.TRAINING_RANGE_QUANTILES
    side, share = ("lower", 1.0 - low_quantile) if value < low else ("higher", high_quantile)
    label = FEATURE_LABELS.get(feature, feature)
    return {
        "feature": feature,
        "label": label,
        "value": formatted(feature, value),
        "typical_range": [formatted(feature, low), formatted(feature, high)],
        "text": (
            f"{label} ({formatted(feature, value)}) is {side} than for {share:.0%} of training "
            "applicants "
            f"(typical range {formatted(feature, low)} to {formatted(feature, high)}), "
            "so this prediction is less certain."
        ),
    }


def unusual_inputs(readable: pd.Series, ranges: dict[str, list[float]]) -> list[dict[str, Any]]:
    """Inputs of one applicant that fall outside the range seen in training."""
    return [
        unusual_input(feature, float(readable[feature]), low, high)
        for feature, (low, high) in ranges.items()
        if pd.notna(readable[feature]) and not low <= readable[feature] <= high
    ]
