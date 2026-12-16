import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from loan_predictor import config
from loan_predictor.data import encode_target, ensure_split_indices, load_raw_data
from loan_predictor.metrics import (
    bootstrap_confidence_intervals,
    classification_metrics,
    confusion_counts,
    expected_cost_per_applicant,
)

LEGACY_NUMERIC = [*config.RAW_NUMERIC_COLUMNS, config.CREDIT_HISTORY, "emi", "dti", "lti"]
LEGACY_THRESHOLD_ON_APPROVAL = 0.5


def legacy_impute_on_full_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the legacy imputation, which used statistics from all 5,000 rows."""
    imputed = frame.copy()
    for column in [config.LOAN_AMOUNT, config.CREDIT_HISTORY]:
        imputed[column] = imputed[column].fillna(imputed[column].median())
    for column in config.CATEGORICAL_COLUMNS:
        imputed[column] = imputed[column].fillna(imputed[column].mode()[0])
    return imputed


def legacy_risk_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the legacy EMI, DTI and LTI formulas, including their unit mix-up."""
    featured = frame.copy()
    income = featured[config.APPLICANT_INCOME] + featured[config.COAPPLICANT_INCOME]
    featured["emi"] = featured[config.LOAN_AMOUNT] * 1000 / featured[config.LOAN_TERM]
    featured["dti"] = featured["emi"] / (income / 12)
    featured["lti"] = featured[config.LOAN_AMOUNT] / income
    return featured


def legacy_model() -> tuple[ColumnTransformer, GradientBoostingClassifier]:
    """Return the legacy preprocessor and the GradientBoosting model it selected."""
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), LEGACY_NUMERIC),
            (
                "nominal",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                config.CATEGORICAL_COLUMNS,
            ),
        ]
    )
    model = GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=4, random_state=config.RANDOM_SEED
    )
    return preprocessor, model


def approved_positive_view(y_approved: np.ndarray, approval_probability: np.ndarray) -> dict:
    """Metrics as the legacy README reported them, with approval as the positive class."""
    predicted_approved = (approval_probability >= LEGACY_THRESHOLD_ON_APPROVAL).astype(int)
    return {
        "accuracy": float(accuracy_score(y_approved, predicted_approved)),
        "precision": float(precision_score(y_approved, predicted_approved)),
        "recall": float(recall_score(y_approved, predicted_approved)),
        "f1": float(f1_score(y_approved, predicted_approved)),
        "roc_auc": float(roc_auc_score(y_approved, approval_probability)),
    }


def always_approve_reference(y_high_risk: np.ndarray) -> dict:
    """Score of the trivial policy that approves every applicant."""
    y_approved = 1 - y_high_risk
    return {
        "accuracy": float(y_approved.mean()),
        "f1_approved_positive": float(f1_score(y_approved, np.ones_like(y_approved))),
        "expected_cost_per_applicant": expected_cost_per_applicant(
            y_high_risk, np.zeros_like(y_high_risk)
        ),
    }


def main() -> None:
    """Retrain the legacy recipe on the shared split and write reports/baseline.json."""
    raw = load_raw_data()
    indices = ensure_split_indices(raw)
    featured = legacy_risk_features(legacy_impute_on_full_dataset(raw))
    feature_columns = LEGACY_NUMERIC + config.CATEGORICAL_COLUMNS
    train, test = featured.iloc[indices["train"]], featured.iloc[indices["test"]]
    y_train_approved = 1 - encode_target(train[config.TARGET_COLUMN]).to_numpy()
    y_test_high_risk = encode_target(test[config.TARGET_COLUMN]).to_numpy()

    preprocessor, model = legacy_model()
    model.fit(preprocessor.fit_transform(train[feature_columns]), y_train_approved)
    approval_probability = model.predict_proba(preprocessor.transform(test[feature_columns]))[:, 1]
    risk_scores = 1.0 - approval_probability
    rejected = (approval_probability < LEGACY_THRESHOLD_ON_APPROVAL).astype(int)

    baseline = {
        "description": "Legacy GradientBoosting recipe retrained deterministically on the "
        "shared split; preprocessing reproduced as originally written.",
        "model": "GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=4)",
        "positive_class": config.POSITIVE_CLASS_DESCRIPTION,
        "decision_rule": "approve when P(approved) >= 0.5",
        "n_train": len(train),
        "n_test": len(test),
        "test_metrics": classification_metrics(y_test_high_risk, risk_scores, rejected),
        "test_metrics_ci95": bootstrap_confidence_intervals(
            y_test_high_risk, risk_scores, rejected
        ),
        "confusion_matrix": confusion_counts(y_test_high_risk, rejected),
        "legacy_reported_view_approved_positive": approved_positive_view(
            1 - y_test_high_risk, approval_probability
        ),
        "always_approve_reference": always_approve_reference(y_test_high_risk),
        "cost_matrix": {
            "false_approval": config.COST_FALSE_APPROVAL,
            "false_rejection": config.COST_FALSE_REJECTION,
        },
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.BASELINE_PATH.write_text(json.dumps(baseline, indent=2))
    pd.DataFrame(
        {"row_position": indices["test"], "risk_probability": risk_scores, "rejected": rejected}
    ).to_csv(config.BASELINE_PREDICTIONS_PATH, index=False)
    print(json.dumps(baseline["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
