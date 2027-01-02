import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from loan_predictor import config
from loan_predictor.data import encode_target, load_training_frame
from loan_predictor.evaluate import (
    COMPARED_METRICS,
    build_metrics_report,
    build_test_predictions,
    compare_with_baseline,
    predict_risk,
    relative_cost_reduction,
)
from loan_predictor.metrics import (
    bootstrap_confidence_intervals,
    classification_metrics,
    expected_cost_per_applicant,
    ks_statistic,
    paired_bootstrap_differences,
)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_training_frame().sample(300, random_state=config.RANDOM_SEED)


def baseline_file(tmp_path: Path, cost: float) -> Path:
    metrics = dict.fromkeys(COMPARED_METRICS, 0.5)
    metrics["expected_cost_per_applicant"] = cost
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"test_metrics": metrics}))
    return path


def test_expected_cost_weights_false_approvals_five_times_more() -> None:
    y_true = np.array([1, 0])
    assert expected_cost_per_applicant(y_true, np.array([0, 0])) == pytest.approx(2.5)
    assert expected_cost_per_applicant(y_true, np.array([1, 1])) == pytest.approx(0.5)


def test_classification_metrics_treat_rejection_as_positive() -> None:
    y_true = np.array([1, 1, 0, 0])
    metrics = classification_metrics(y_true, np.array([0.9, 0.2, 0.1, 0.8]), np.array([1, 0, 0, 1]))
    assert metrics["recall"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["approval_rate"] == 0.5


def test_ks_is_one_for_perfect_separation_and_zero_for_constant_scores() -> None:
    y_true = np.array([0, 0, 1, 1])
    assert ks_statistic(y_true, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert ks_statistic(y_true, np.full(4, 0.5)) == pytest.approx(0.0)


def test_ks_matches_the_two_sample_statistic_with_tied_scores() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    risk = np.round(np.clip(rng.normal(0.4 + 0.2 * y_true, 0.2), 0, 1), 1)
    expected = ks_2samp(risk[y_true == 0], risk[y_true == 1], alternative="greater").statistic
    assert ks_statistic(y_true, risk) == pytest.approx(expected)


def test_bootstrap_interval_contains_point_estimate() -> None:
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 400)
    risk = np.clip(y_true * 0.6 + rng.uniform(0, 0.4, 400), 0, 1)
    rejected = (risk >= 0.5).astype(int)
    point = classification_metrics(y_true, risk, rejected)["roc_auc"]
    interval = bootstrap_confidence_intervals(y_true, risk, rejected, n_resamples=200)["roc_auc"]
    assert interval["lower"] <= point <= interval["upper"]


def test_paired_differences_are_zero_for_identical_models() -> None:
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, 200)
    risk = rng.uniform(size=200)
    model = (risk, (risk >= 0.5).astype(int))
    interval = paired_bootstrap_differences(y_true, model, model, n_resamples=50)["roc_auc"]
    assert interval == {"lower": 0.0, "upper": 0.0}


def test_compare_with_baseline_reports_signed_changes(tmp_path: Path) -> None:
    final = dict.fromkeys(COMPARED_METRICS, 0.6)
    comparison = compare_with_baseline(final, baseline_file(tmp_path, 0.4), {})
    assert comparison["roc_auc"]["change"] == pytest.approx(0.1)
    assert comparison["expected_cost_per_applicant"]["change"] == pytest.approx(0.2)


def test_compare_with_baseline_is_empty_without_a_baseline(tmp_path: Path) -> None:
    assert compare_with_baseline({}, tmp_path / "absent.json", {}) == {}


def test_relative_cost_reduction() -> None:
    comparison = {"expected_cost_per_applicant": {"baseline": 0.4, "final": 0.3}}
    assert relative_cost_reduction(comparison) == pytest.approx(0.25)
    assert relative_cost_reduction({}) is None


def test_build_test_predictions_keeps_sensitive_attributes(sample: pd.DataFrame) -> None:
    target = encode_target(sample[config.TARGET_COLUMN]).to_numpy()
    frame = build_test_predictions(sample, target, np.full(len(sample), 0.3), np.ones(len(sample)))
    assert set(config.SENSITIVE_ATTRIBUTES) <= set(frame.columns)
    assert {"row_position", "is_high_risk", "risk_probability", "rejected"} <= set(frame.columns)


def test_build_metrics_report_contains_intervals_and_ceiling(
    tree_bundle: dict, sample: pd.DataFrame, tmp_path: Path
) -> None:
    target = encode_target(sample[config.TARGET_COLUMN]).to_numpy()
    risk = predict_risk(tree_bundle, sample)
    cv_results = {
        "dataset": {"cv_scheme": "StratifiedKFold(5 folds)"},
        "winner": {"metrics": {}},
        "out_of_fold_at_chosen_threshold": {},
        "calibration": {"chosen_method": "sigmoid"},
        "threshold": {"threshold": 0.2, "grid": [], "cost_curve": []},
        "noise_ceiling": {"unaffordable_rate": 0.19, "roc_auc": 0.9},
    }
    report = build_metrics_report(
        tree_bundle, sample, target, risk, cv_results, baseline_file(tmp_path, 0.4)
    )
    assert report["test"]["rows"] == len(sample)
    assert set(report["test"]["ci95"]) == set(report["test"]["metrics"])
    assert 0.5 < report["noise_ceiling"]["test_split"]["roc_auc"] <= 1.0
    assert "grid" not in report["cross_validation"]["threshold_selection"]
