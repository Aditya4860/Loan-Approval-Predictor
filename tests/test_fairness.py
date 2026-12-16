import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.data import load_training_frame, split_features_target
from loan_predictor.evaluate import predict_risk
from loan_predictor.fairness import (
    FIGURE_NAME,
    approval_gap,
    audit_all,
    audit_attribute,
    blinded,
    decision_frame,
    findings,
    group_metrics,
    holm_adjusted,
    percent,
    permutation_p_value,
    proxy_strength,
    run_audit,
)


@pytest.fixture(scope="module")
def training() -> pd.DataFrame:
    return load_training_frame()


@pytest.fixture(scope="module")
def scored(training: pd.DataFrame, tree_bundle: dict) -> pd.DataFrame:
    features, target = split_features_target(training.tail(600))
    risk = predict_risk(tree_bundle, features)
    return decision_frame(features, target, risk, tree_bundle["threshold"])


def test_approval_gap_is_highest_minus_lowest_group_rate() -> None:
    approved = np.array([1, 1, 0, 0, 1, 0])
    groups = np.array(["a", "a", "a", "b", "b", "b"])
    assert approval_gap(approved, groups) == pytest.approx(1 / 3)


def test_permutation_test_separates_a_real_gap_from_none() -> None:
    rng = np.random.default_rng(config.RANDOM_SEED)
    groups = np.repeat(["a", "b"], 300)
    dependent = (rng.random(600) < np.where(groups == "a", 0.8, 0.5)).astype(int)
    independent = (rng.random(600) < 0.7).astype(int)
    assert permutation_p_value(dependent, groups) < 0.01
    assert permutation_p_value(independent, groups) > 0.05


def test_holm_adjustment_matches_hand_computation() -> None:
    assert holm_adjusted([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_group_metrics_treat_approval_as_the_positive_outcome() -> None:
    predictions = pd.DataFrame(
        {
            "group": ["a", "a", "a", "a"],
            "is_high_risk": [0, 0, 1, 1],
            "rejected": [0, 1, 0, 1],
        }
    )
    rates = group_metrics(predictions, "group").by_group.loc["a"]
    assert rates["approval_rate"] == pytest.approx(0.5)
    assert rates["true_positive_rate"] == pytest.approx(0.5)
    assert rates["false_positive_rate"] == pytest.approx(0.5)
    assert rates["historical_approval_rate"] == pytest.approx(0.5)


def test_audit_gap_matches_the_group_table(scored: pd.DataFrame) -> None:
    audit = audit_attribute(scored, config.PROPERTY_AREA)
    rates = [row["approval_rate"] for row in audit["by_group"].values()]
    gap = audit["gaps"]["approval_rate"]
    assert gap["gap"] == pytest.approx(max(rates) - min(rates))
    assert gap["ci95"]["lower"] <= gap["ci95"]["upper"]
    assert 0.0 < gap["p_value"] <= 1.0


def test_audit_all_covers_every_attribute_and_only_raises_p_values(
    scored: pd.DataFrame,
) -> None:
    audits = audit_all(scored)
    assert list(audits) == config.SENSITIVE_ATTRIBUTES
    for audit in audits.values():
        for stats in audit["gaps"].values():
            assert stats["p_value_holm"] >= stats["p_value"]


def test_small_groups_are_flagged_for_noisy_fpr(scored: pd.DataFrame) -> None:
    audit = audit_attribute(scored, config.DEPENDENTS)
    risky = scored.groupby(config.DEPENDENTS)["is_high_risk"].sum()
    assert set(audit["small_groups_for_fpr"]) == {str(g) for g, n in risky.items() if n < 30}


def test_findings_lists_only_gaps_below_the_significance_level() -> None:
    audits = {
        "A": {"gaps": {"approval_rate": {"p_value": 0.01, "p_value_holm": 0.2}}},
        "B": {"gaps": {"approval_rate": {"p_value": 0.001, "p_value_holm": 0.01}}},
    }
    assert findings(audits, adjusted=True) == ["B approval rate"]
    assert findings(audits, adjusted=False) == ["A approval rate", "B approval rate"]


def test_blinded_sets_one_constant_and_leaves_the_input_alone(training: pd.DataFrame) -> None:
    features = training.head(50)[config.FEATURE_COLUMNS]
    before = features.copy()
    result = blinded(features, config.EDUCATION)
    assert result[config.EDUCATION].nunique() == 1
    pd.testing.assert_frame_equal(features, before)


def test_proxy_strength_detects_a_planted_proxy_and_not_an_independent_one(
    training: pd.DataFrame,
) -> None:
    features = training.head(600)[config.FEATURE_COLUMNS].copy()
    income = features[config.APPLICANT_INCOME]
    planted = features.assign(
        **{config.PROPERTY_AREA: np.where(income > income.median(), "Urban", "Rural")}
    )
    assert proxy_strength(planted, config.PROPERTY_AREA) > 0.9
    assert proxy_strength(features, config.MARITAL_STATUS) < 0.62


def test_run_audit_writes_a_report_built_from_its_results(
    training: pd.DataFrame, scored: pd.DataFrame, tree_bundle: dict, tmp_path: Path
) -> None:
    results = run_audit(scored, tree_bundle, training.head(800), reports_dir=tmp_path)
    report = (tmp_path / config.FAIRNESS_REPORT_PATH.name).read_text(encoding="utf-8")
    saved = json.loads((tmp_path / config.FAIRNESS_METRICS_PATH.name).read_text())
    assert (tmp_path / config.FIGURES_DIR.name / FIGURE_NAME).exists()
    assert saved["training_rows"] == 800
    assert set(saved["unawareness_experiment"]) == {
        config.EDUCATION,
        config.EMPLOYMENT_STATUS,
        config.PROPERTY_AREA,
    }
    for attribute, audit in results["test_audits"].items():
        assert f"### {attribute}" in report
        assert percent(audit["gaps"]["approval_rate"]["gap"]) in report
    assert "nan" not in report.lower()
