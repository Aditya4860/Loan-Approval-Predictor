import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from loan_predictor import config
from loan_predictor.data import load_training_frame
from loan_predictor.evaluate import load_bundle
from loan_predictor.features import (
    CREDIT_HISTORY_MISSING,
    DTI,
    EMI,
    LTI,
    TOTAL_MONTHLY_INCOME,
    human_readable_features,
    preprocessing_part,
)
from loan_predictor.plots import plot_feature_importance

FEATURE_LABELS = {
    config.APPLICANT_INCOME: "Applicant income",
    config.COAPPLICANT_INCOME: "Co-applicant income",
    config.LOAN_AMOUNT: "Loan amount",
    config.LOAN_TERM: "Loan term",
    config.CREDIT_HISTORY: "Credit history",
    config.EMPLOYMENT_STATUS: "Employment status",
    config.MARITAL_STATUS: "Marital status",
    config.DEPENDENTS: "Number of dependents",
    config.EDUCATION: "Education",
    config.PROPERTY_AREA: "Property area",
    TOTAL_MONTHLY_INCOME: "Total household income",
    EMI: "Monthly instalment (EMI)",
    DTI: "Debt-to-income ratio",
    LTI: "Loan-to-income ratio",
}
MERGED_INTO = {CREDIT_HISTORY_MISSING: config.CREDIT_HISTORY}
SHAP_FORMAT_NOTICE = "LightGBM binary classifier with TreeExplainer shap values output"


def fitted_pipeline(bundle: dict[str, Any]) -> Pipeline:
    """The preprocessing-plus-classifier pipeline inside the calibrated wrapper."""
    return bundle["model"].calibrated_classifiers_[0].estimator


def build_explainer(bundle: dict[str, Any]) -> shap.Explainer:
    """TreeExplainer for tree ensembles, LinearExplainer for logistic regression."""
    pipeline = fitted_pipeline(bundle)
    classifier = pipeline.named_steps["model"]
    if isinstance(classifier, LogisticRegression):
        background = preprocessing_part(pipeline).transform(bundle["explainer_background"])
        return shap.LinearExplainer(classifier, background)
    return shap.TreeExplainer(classifier)


def positive_class_values(raw_values: Any) -> np.ndarray:
    """Normalise SHAP output shapes to one row per applicant, log-odds of high risk."""
    if isinstance(raw_values, list):
        return np.asarray(raw_values[1])
    values = np.asarray(raw_values)
    if values.ndim == 3:
        return values[:, :, 1]
    return values


def source_feature(column: str) -> str:
    """Map a transformed column (including one-hot columns) back to the applicant field."""
    for categorical in config.CATEGORICAL_COLUMNS:
        if column.startswith(f"{categorical}_"):
            return categorical
    return MERGED_INTO.get(column, column)


def readable_and_encoded(
    bundle: dict[str, Any], frame: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inputs after cleaning, imputation and feature engineering, then after encoding."""
    preprocessor = preprocessing_part(fitted_pipeline(bundle))
    readable = human_readable_features(preprocessor, frame)
    return readable, preprocessor[-1].transform(readable)


def contributions_by_field(explainer: shap.Explainer, encoded: pd.DataFrame) -> pd.DataFrame:
    """SHAP values of encoded inputs, summed per original field."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=SHAP_FORMAT_NOTICE)
        values = positive_class_values(explainer.shap_values(encoded))
    contributions = pd.DataFrame(values, columns=encoded.columns, index=encoded.index)
    return contributions.T.groupby(source_feature, sort=False).sum().T


def grouped_contributions(
    bundle: dict[str, Any], explainer: shap.Explainer, frame: pd.DataFrame
) -> pd.DataFrame:
    """SHAP values summed per original field: one column per field, one row per applicant."""
    _, encoded = readable_and_encoded(bundle, frame)
    return contributions_by_field(explainer, encoded)


def format_rupees(amount: float) -> str:
    """Rupee amount with thousands separators."""
    return f"₹{amount:,.0f}"


def describe_value(feature: str, readable: pd.Series) -> str:
    """Human-readable value of one field for one applicant."""
    value = readable[feature]
    if feature == config.CREDIT_HISTORY:
        if readable[CREDIT_HISTORY_MISSING] == 1.0:
            return "unknown"
        return "meets guidelines" if value == 1.0 else "does not meet guidelines"
    if feature in (config.APPLICANT_INCOME, config.COAPPLICANT_INCOME, TOTAL_MONTHLY_INCOME, EMI):
        return f"{format_rupees(value)}/month"
    if feature == config.LOAN_AMOUNT:
        return format_rupees(value * config.LOAN_AMOUNT_UNIT_RUPEES)
    if feature == config.LOAN_TERM:
        return f"{value:.0f} months"
    if feature == DTI:
        return f"{value:.1%} of income"
    if feature == LTI:
        return f"{value:.2f}x annual income"
    return str(value).replace("_", " ")


def reason_text(feature: str, value_text: str, contribution: float) -> str:
    """One plain-language sentence for one contribution."""
    effect = "increased" if contribution > 0 else "decreased"
    return f"{FEATURE_LABELS.get(feature, feature)} ({value_text}) {effect} the risk"


def top_reasons(
    contributions: pd.Series, readable: pd.Series, top_k: int = config.TOP_REASONS
) -> list[dict[str, Any]]:
    """The fields that moved this applicant's risk the most, in either direction."""
    ranked = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
    reasons = []
    for feature, contribution in ranked.head(top_k).items():
        value_text = describe_value(feature, readable)
        reasons.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS.get(feature, feature),
                "value": value_text,
                "direction": "increases_risk" if contribution > 0 else "decreases_risk",
                "contribution": round(float(contribution), 4),
                "text": reason_text(feature, value_text, contribution),
            }
        )
    return reasons


def explain_frame(
    bundle: dict[str, Any],
    explainer: shap.Explainer,
    frame: pd.DataFrame,
    top_k: int = config.TOP_REASONS,
) -> list[list[dict[str, Any]]]:
    """Top reasons for every applicant in a frame."""
    readable, encoded = readable_and_encoded(bundle, frame)
    return reasons_for_rows(contributions_by_field(explainer, encoded), readable, top_k)


def reasons_for_rows(
    contributions: pd.DataFrame, readable: pd.DataFrame, top_k: int = config.TOP_REASONS
) -> list[list[dict[str, Any]]]:
    """Top reasons per row, from contributions and readable inputs that share one index."""
    return [
        top_reasons(contributions.loc[index], readable.loc[index], top_k)
        for index in readable.index
    ]


def global_importance(
    bundle: dict[str, Any], explainer: shap.Explainer, frame: pd.DataFrame
) -> dict[str, float]:
    """Mean absolute SHAP contribution per field, largest first, labelled for readers."""
    mean_abs = grouped_contributions(bundle, explainer, frame).abs().mean()
    ordered = mean_abs.sort_values(ascending=False)
    return {FEATURE_LABELS.get(name, name): float(value) for name, value in ordered.items()}


def write_global_importance(
    bundle: dict[str, Any], frame: pd.DataFrame, figures_dir: Path, json_path: Path
) -> dict[str, float]:
    """Save the global importance plot and its numbers."""
    importance = global_importance(bundle, build_explainer(bundle), frame)
    plot_feature_importance(
        importance,
        "What drives predicted risk (mean |SHAP|, training sample)",
        figures_dir / "shap_importance.png",
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(importance, indent=2))
    return importance


def main() -> None:
    """Compute global SHAP importance on a sample of training applicants."""
    training = load_training_frame()
    sample = training.sample(
        min(config.GLOBAL_IMPORTANCE_ROWS, len(training)), random_state=config.RANDOM_SEED
    )
    importance = write_global_importance(
        load_bundle(),
        sample[config.FEATURE_COLUMNS],
        config.FIGURES_DIR,
        config.SHAP_IMPORTANCE_PATH,
    )
    print(json.dumps(importance, indent=2))


if __name__ == "__main__":
    main()
