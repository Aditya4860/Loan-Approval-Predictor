import argparse
import json
import logging
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from loan_predictor import config, tracking
from loan_predictor.credit_card import (
    DELAY_COLUMNS,
    EXCLUDED_COLUMNS,
    SEX,
    SEX_LABELS,
    build_credit_card_preprocessor,
    drop_repeated_clients,
    fetch_archive,
    model_inputs,
    read_archive,
    split_clients,
)
from loan_predictor.estimators import build_model_pipeline
from loan_predictor.fairness import audit_attribute
from loan_predictor.metrics import (
    bootstrap_confidence_intervals,
    classification_metrics,
    confusion_counts,
    decisions_at_threshold,
    expected_cost_per_applicant,
    paired_bootstrap_differences,
)
from loan_predictor.train import calibrated_model, develop_model

build_credit_card_pipeline = partial(
    build_model_pipeline, build_preprocessing=build_credit_card_preprocessor
)


def late_payment_rule(frame: pd.DataFrame) -> np.ndarray:
    """One-line reference policy: reject anyone behind on the latest monthly payment."""
    return (frame[DELAY_COLUMNS[0]] > 0).astype(int).to_numpy()


def audit_by_sex(
    test: pd.DataFrame, target: np.ndarray, risk: np.ndarray, rejected: np.ndarray
) -> dict[str, Any]:
    """Approval and error rates by sex, which the model never sees as an input."""
    predictions = pd.DataFrame(
        {
            SEX: test[SEX].map(SEX_LABELS).to_numpy(),
            "is_high_risk": target,
            "risk_probability": risk,
            "rejected": rejected,
        }
    )
    return audit_attribute(predictions, SEX)


def score_test_clients(
    model: Any, threshold: float, test: pd.DataFrame, features: pd.DataFrame, target: np.ndarray
) -> dict[str, Any]:
    """Held-out metrics for the model, the late-payment rule and approving everyone."""
    risk = model.predict_proba(features)[:, 1]
    rejected = decisions_at_threshold(risk, threshold)
    rule = late_payment_rule(test)
    return {
        "rows": len(target),
        "high_risk_rows": int(target.sum()),
        "high_risk_rate": float(target.mean()),
        "metrics": classification_metrics(target, risk, rejected),
        "ci95": bootstrap_confidence_intervals(target, risk, rejected),
        "confusion_matrix": confusion_counts(target, rejected),
        "late_payment_rule": classification_metrics(target, rule, rule),
        "model_minus_rule_ci95": paired_bootstrap_differences(
            target, (risk, rejected), (rule, rule)
        ),
        "always_approve_cost": expected_cost_per_applicant(target, np.zeros_like(target)),
        "audit_by_sex": audit_by_sex(test, target, risk, rejected),
    }


def run_real_data_benchmark(
    clients: pd.DataFrame, n_trials: int, report_path: Path
) -> dict[str, Any]:
    """Apply the project's full recipe to the credit card data and write the report."""
    unique_clients = drop_repeated_clients(clients)
    train, test = split_clients(unique_clients)
    features, target = model_inputs(train)
    test_features, test_target = model_inputs(test)
    developed = develop_model(features, target, n_trials, build_credit_card_pipeline)
    threshold = developed["threshold"]["threshold"]
    method = developed["calibration"]["chosen_method"]
    model = calibrated_model(developed["pipeline"], method).fit(features, target)
    winner = developed["winner"]
    report = {
        "dataset": {
            "name": config.CREDIT_CARD_NAME,
            "source": config.CREDIT_CARD_PAGE,
            "sha256": config.CREDIT_CARD_SHA256,
            "rows": len(clients),
            "repeated_rows_dropped": len(clients) - len(unique_clients),
            "training_rows": len(train),
            "columns_not_used": EXCLUDED_COLUMNS,
        },
        "comparison": developed["comparison"],
        "tuning": developed["tuned"],
        "finalists_on_fresh_folds": developed["fresh_folds"],
        "winner": {key: winner[key] for key in ["model", "imbalance_strategy", "params"]},
        "calibration": {
            "chosen_method": method,
            "scores": developed["calibration"]["scores"],
        },
        "threshold": threshold,
        "out_of_fold_at_chosen_threshold": developed["oof_metrics"],
        "test": score_test_clients(model, threshold, test, test_features, test_target.to_numpy()),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    """Command-line options for the real-data benchmark."""
    parser = argparse.ArgumentParser(description="Benchmark the recipe on real credit data.")
    parser.add_argument("--trials", type=int, default=config.OPTUNA_TRIALS_PER_MODEL)
    return parser.parse_args()


def main() -> None:
    """Download the data if needed, run the benchmark and print the held-out metrics."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args = parse_args()
    clients = read_archive(fetch_archive())
    tracking.configure_tracking()
    with tracking.start_parent_run("real-data"):
        report = run_real_data_benchmark(clients, args.trials, config.REAL_DATA_REPORT_PATH)
    print(json.dumps(report["test"]["metrics"], indent=2))


if __name__ == "__main__":
    main()
