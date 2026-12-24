import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from loan_predictor import config
from loan_predictor.data import encode_target, load_test_frame
from loan_predictor.metrics import (
    bayes_threshold,
    bootstrap_confidence_intervals,
    classification_metrics,
    confusion_counts,
    decisions_at_threshold,
    paired_bootstrap_differences,
)
from loan_predictor.plots import (
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_precision_recall_curve,
    plot_roc_curve,
)
from loan_predictor.synthetic import rule_high_risk_probability

COMPARED_METRICS = [
    "roc_auc",
    "pr_auc",
    "ks",
    "recall",
    "precision",
    "f1",
    "accuracy",
    "brier",
    "expected_cost_per_applicant",
    "approval_rate",
]


def load_bundle(path: Path = config.MODEL_PATH) -> dict[str, Any]:
    """Load the saved model artifact produced by training."""
    return joblib.load(path)


def predict_risk(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    """Calibrated probability that each applicant is high risk."""
    return bundle["model"].predict_proba(frame[config.FEATURE_COLUMNS])[:, 1]


def build_test_predictions(
    test_frame: pd.DataFrame, target: np.ndarray, risk: np.ndarray, rejected: np.ndarray
) -> pd.DataFrame:
    """Per-applicant test outcomes with sensitive attributes, used by the fairness audit."""
    predictions = test_frame[config.SENSITIVE_ATTRIBUTES].copy()
    predictions["is_high_risk"] = target
    predictions["risk_probability"] = risk
    predictions["rejected"] = rejected
    return predictions.reset_index(names="row_position")


def paired_change_intervals(
    test_frame: pd.DataFrame,
    target: np.ndarray,
    risk: np.ndarray,
    rejected: np.ndarray,
    predictions_path: Path,
) -> dict[str, dict[str, float]]:
    """Bootstrap intervals for final minus baseline, pairing both models on each applicant."""
    if not predictions_path.exists():
        return {}
    baseline = pd.read_csv(predictions_path).set_index("row_position")
    aligned = baseline.loc[test_frame.index]
    reference = (aligned["risk_probability"].to_numpy(), aligned["rejected"].to_numpy())
    return paired_bootstrap_differences(target, (risk, rejected), reference)


def compare_with_baseline(
    final: dict[str, float], baseline_path: Path, intervals: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """Side-by-side baseline and final test metrics on the identical test rows."""
    if not baseline_path.exists():
        return {}
    baseline = json.loads(baseline_path.read_text())["test_metrics"]
    return {
        name: {
            "baseline": baseline[name],
            "final": final[name],
            "change": final[name] - baseline[name],
            "change_ci95": intervals.get(name),
        }
        for name in COMPARED_METRICS
    }


def relative_cost_reduction(comparison: dict[str, Any]) -> float | None:
    """Fractional drop in expected cost per applicant versus the baseline."""
    if not comparison:
        return None
    cost = comparison["expected_cost_per_applicant"]
    return (cost["baseline"] - cost["final"]) / cost["baseline"]


def save_test_figures(
    target: np.ndarray,
    risk: np.ndarray,
    metrics: dict[str, Any],
    threshold: float,
    figures_dir: Path,
) -> list[Path]:
    """ROC, precision-recall, confusion matrix and calibration plots for the test set."""
    return [
        plot_roc_curve(
            target, risk, metrics["test"]["metrics"]["roc_auc"], figures_dir / "roc.png"
        ),
        plot_precision_recall_curve(
            target, risk, metrics["test"]["metrics"]["pr_auc"], figures_dir / "pr.png"
        ),
        plot_confusion_matrix(
            metrics["test"]["confusion_matrix"], threshold, figures_dir / "confusion_matrix.png"
        ),
        plot_calibration_curves(
            target,
            {"final model": risk},
            "Calibration, held-out test set",
            figures_dir / "calibration.png",
        ),
    ]


def build_metrics_report(
    bundle: dict[str, Any],
    test_frame: pd.DataFrame,
    target: np.ndarray,
    risk: np.ndarray,
    cv_results: dict[str, Any],
    baseline_path: Path,
) -> dict[str, Any]:
    """Assemble every reported number: test metrics with intervals, CV results and comparisons."""
    threshold = bundle["threshold"]
    rejected = decisions_at_threshold(risk, threshold)
    test_metrics = classification_metrics(target, risk, rejected)
    ceiling_risk = rule_high_risk_probability(
        test_frame, cv_results["noise_ceiling"]["unaffordable_rate"]
    )
    ceiling = classification_metrics(
        target, ceiling_risk, decisions_at_threshold(ceiling_risk, bayes_threshold())
    )
    intervals = paired_change_intervals(
        test_frame, target, risk, rejected, baseline_path.with_name("baseline_test_predictions.csv")
    )
    comparison = compare_with_baseline(test_metrics, baseline_path, intervals)
    return {
        "model": {
            key: bundle[key]
            for key in [
                "model_name",
                "imbalance_strategy",
                "params",
                "calibration_method",
                "threshold",
                "training_rows",
                "positive_class",
                "cost_false_approval",
                "cost_false_rejection",
            ]
        },
        "test": {
            "rows": len(target),
            "high_risk_rows": int(target.sum()),
            "high_risk_rate": float(target.mean()),
            "metrics": test_metrics,
            "ci95": bootstrap_confidence_intervals(target, risk, rejected),
            "confusion_matrix": confusion_counts(target, rejected),
            "metrics_at_threshold_0_5": classification_metrics(
                target, risk, decisions_at_threshold(risk, 0.5)
            ),
        },
        "cross_validation": {
            "scheme": cv_results["dataset"]["cv_scheme"],
            "winner_metrics_at_0_5": cv_results["winner"]["metrics"],
            "out_of_fold_at_chosen_threshold": cv_results["out_of_fold_at_chosen_threshold"],
            "calibration": cv_results["calibration"],
            "threshold_selection": {
                key: value
                for key, value in cv_results["threshold"].items()
                if key not in ("grid", "cost_curve")
            },
        },
        "noise_ceiling": {
            "training_split": cv_results["noise_ceiling"],
            "test_split": {name: ceiling[name] for name in ["roc_auc", "pr_auc", "ks", "brier"]},
        },
        "baseline_comparison": comparison,
        "expected_cost_reduction_vs_baseline": relative_cost_reduction(comparison),
    }


def evaluate(
    model_path: Path = config.MODEL_PATH,
    cv_results_path: Path = config.CV_RESULTS_PATH,
    baseline_path: Path = config.BASELINE_PATH,
    metrics_path: Path = config.METRICS_PATH,
    predictions_path: Path = config.TEST_PREDICTIONS_PATH,
    figures_dir: Path = config.FIGURES_DIR,
) -> dict[str, Any]:
    """Score the held-out test set once and write metrics, predictions and figures."""
    bundle = load_bundle(model_path)
    cv_results = json.loads(cv_results_path.read_text())
    test_frame = load_test_frame()
    target = encode_target(test_frame[config.TARGET_COLUMN]).to_numpy()
    risk = predict_risk(bundle, test_frame)
    report = build_metrics_report(bundle, test_frame, target, risk, cv_results, baseline_path)
    rejected = decisions_at_threshold(risk, bundle["threshold"])
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    build_test_predictions(test_frame, target, risk, rejected).to_csv(predictions_path, index=False)
    save_test_figures(target, risk, report, bundle["threshold"], figures_dir)
    metrics_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    """Command-line entry point for final evaluation."""
    report = evaluate()
    print(json.dumps(report["test"]["metrics"], indent=2))


if __name__ == "__main__":
    main()
