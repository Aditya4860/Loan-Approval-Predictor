from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.dashboard import (
    baseline_comparison_table,
    cheapest_threshold,
    cost_tradeoff,
    gap_table,
    group_rates_table,
    held_out_metric_rows,
    load_report,
)
from loan_predictor.metrics import bayes_threshold

needs_reports = pytest.mark.skipif(
    not config.METRICS_PATH.exists() or not config.FAIRNESS_METRICS_PATH.exists(),
    reason="needs the committed reports",
)


def test_missing_reports_load_as_none(tmp_path: Path) -> None:
    assert load_report(tmp_path / "absent.json") is None


@needs_reports
def test_metric_tables_carry_intervals_around_each_value() -> None:
    metrics = load_report(config.METRICS_PATH)
    table = held_out_metric_rows(metrics)
    assert "ROC-AUC" in table["metric"].tolist()
    assert (table["ci_lower"] <= table["value"]).all()
    assert (table["value"] <= table["ci_upper"]).all()
    comparison = baseline_comparison_table(metrics)
    assert np.allclose(comparison["final"] - comparison["original"], comparison["change"])


def test_cost_tradeoff_on_perfect_scores_has_zero_cost_at_a_middle_threshold() -> None:
    labels = np.array([0, 0, 0, 1, 1])
    risk = np.array([0.05, 0.1, 0.2, 0.8, 0.9])
    tradeoff = cost_tradeoff(labels, risk, 5.0, 1.0)
    assert tradeoff["approval_rate"].is_monotonic_increasing
    best = cheapest_threshold(tradeoff)
    assert best["expected_cost"] == 0.0
    assert best["risky_rejected"] == 1.0


@needs_reports
def test_cheapest_threshold_on_the_test_set_is_near_the_theoretical_one() -> None:
    predictions = pd.read_csv(config.TEST_PREDICTIONS_PATH)
    tradeoff = cost_tradeoff(predictions["is_high_risk"], predictions["risk_probability"], 5.0, 1.0)
    assert abs(cheapest_threshold(tradeoff)["threshold"] - bayes_threshold(5.0, 1.0)) < 0.15


@needs_reports
def test_fairness_tables_cover_every_audited_attribute() -> None:
    fairness = load_report(config.FAIRNESS_METRICS_PATH)
    rates = group_rates_table(fairness)
    assert set(rates["attribute"]) == {
        attribute.replace("_", " ") for attribute in fairness["test_audits"]
    }
    assert rates["approval_rate"].between(0, 1).all()
    gaps = gap_table(fairness, "training_audits")
    assert gaps["p_value_holm"].is_monotonic_increasing
    assert gaps["significant"].dtype == bool
