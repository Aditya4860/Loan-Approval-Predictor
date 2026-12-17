from typing import Any

import numpy as np
import pandas as pd

from loan_predictor import config
from loan_predictor.explain import FEATURE_LABELS
from loan_predictor.features import add_engineered_features, clean_raw_inputs
from loan_predictor.ranges import RANGE_CHECKED_FEATURES

MISSING_BUCKET = "missing"
DRIFT_CATEGORICAL_FEATURES = [config.CREDIT_HISTORY, *config.CATEGORICAL_COLUMNS]
STABLE, MODERATE, MAJOR = "stable", "moderate shift", "major shift"


def comparable_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Cleaned and engineered inputs, before imputation, so missing values stay visible."""
    return add_engineered_features(clean_raw_inputs(frame))


def numeric_edges(values: pd.Series) -> list[float]:
    """Inner bin edges at training deciles, with repeated edges merged."""
    quantiles = np.linspace(0, 1, config.DRIFT_BINS + 1)[1:-1]
    return sorted({float(edge) for edge in values.dropna().quantile(quantiles)})


def numeric_buckets(values: pd.Series, edges: list[float]) -> pd.Series:
    """Bucket label per value: the bin index, or the missing bucket."""
    positions = pd.Series(np.searchsorted(edges, values, side="left"), index=values.index)
    return positions.astype(str).where(values.notna(), MISSING_BUCKET)


def categorical_buckets(values: pd.Series) -> pd.Series:
    """Bucket label per value: the level itself, or the missing bucket."""
    return values.astype(object).where(values.notna(), MISSING_BUCKET).astype(str)


def bucket_shares(buckets: pd.Series) -> dict[str, float]:
    """Share of rows in each bucket."""
    return {str(key): float(share) for key, share in buckets.value_counts(normalize=True).items()}


def buckets_for(feature: str, values: pd.Series, edges: list[float] | None) -> pd.Series:
    """Numeric features use training edges; categorical ones use their levels."""
    return categorical_buckets(values) if edges is None else numeric_buckets(values, edges)


def reference_distribution(features: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Training bucket shares per monitored input, saved with the model for drift checks."""
    values = comparable_values(features)
    reference = {}
    for feature in [*RANGE_CHECKED_FEATURES, *DRIFT_CATEGORICAL_FEATURES]:
        edges = numeric_edges(values[feature]) if feature in RANGE_CHECKED_FEATURES else None
        shares = bucket_shares(buckets_for(feature, values[feature], edges))
        reference[feature] = {"edges": edges, "shares": shares}
    return reference


def population_stability_index(expected: dict[str, float], actual: dict[str, float]) -> float:
    """PSI between two bucket-share maps; empty buckets get a small floor to stay finite."""
    floor = config.DRIFT_SHARE_FLOOR
    total = 0.0
    for bucket in set(expected) | set(actual):
        expected_share = max(expected.get(bucket, 0.0), floor)
        actual_share = max(actual.get(bucket, 0.0), floor)
        total += (actual_share - expected_share) * np.log(actual_share / expected_share)
    return float(total)


def drift_level(psi: float) -> str:
    """Conventional credit-scoring reading of a PSI value."""
    moderate, major = config.DRIFT_PSI_LEVELS
    if psi >= major:
        return MAJOR
    return MODERATE if psi >= moderate else STABLE


def drift_report(frame: pd.DataFrame, reference: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """PSI of each monitored input in a batch against training, largest shift first."""
    if not reference:
        return {"checked": False, "rows": len(frame), "detail": "Model has no reference data."}
    if len(frame) < config.DRIFT_MIN_ROWS:
        return {
            "checked": False,
            "rows": len(frame),
            "detail": f"Drift needs at least {config.DRIFT_MIN_ROWS} rows to be meaningful.",
        }
    values = comparable_values(frame)
    features = []
    for feature, stored in reference.items():
        actual = bucket_shares(buckets_for(feature, values[feature], stored["edges"]))
        psi = population_stability_index(stored["shares"], actual)
        features.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS.get(feature, feature),
                "psi": round(psi, 4),
                "level": drift_level(psi),
            }
        )
    features.sort(key=lambda item: item["psi"], reverse=True)
    shifted = [item["label"] for item in features if item["level"] != STABLE]
    return {
        "checked": True,
        "rows": len(frame),
        "detail": "Shifted: " + ", ".join(shifted) if shifted else "No input shifted.",
        "features": features,
    }
