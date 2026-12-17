from pathlib import Path

import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.predict import (
    APPROVE,
    REJECT,
    load_model_bundle,
    predict_applicant,
    predict_applicants,
    predictions_table,
    sensitivity_curve,
    what_if,
)

RESULT_KEYS = {
    "decision",
    "approved",
    "risk_probability",
    "approval_probability",
    "threshold",
    "emi",
    "dti",
    "lti",
    "reasons",
    "unusual_inputs",
    "contributions",
}


def test_predict_applicant_returns_complete_result(tree_bundle: dict, good_applicant: dict) -> None:
    result = predict_applicant(good_applicant, tree_bundle)
    assert set(result) == RESULT_KEYS
    assert result["decision"] in (APPROVE, REJECT)
    assert result["approved"] == (result["decision"] == APPROVE)
    assert result["risk_probability"] + result["approval_probability"] == pytest.approx(
        1.0, abs=1e-3
    )
    assert len(result["reasons"]) == config.TOP_REASONS


def test_good_applicant_is_safer_than_risky_applicant(
    tree_bundle: dict, good_applicant: dict, risky_applicant: dict
) -> None:
    good = predict_applicant(good_applicant, tree_bundle)
    risky = predict_applicant(risky_applicant, tree_bundle)
    assert good["risk_probability"] < risky["risk_probability"]
    assert good["decision"] == APPROVE
    assert risky["decision"] == REJECT


def test_decision_follows_the_threshold(tree_bundle: dict, risky_applicant: dict) -> None:
    result = predict_applicant(risky_applicant, tree_bundle)
    expected = REJECT if result["risk_probability"] >= tree_bundle["threshold"] else APPROVE
    assert result["decision"] == expected


def test_missing_optional_values_are_imputed(tree_bundle: dict, good_applicant: dict) -> None:
    applicant = {**good_applicant, "Credit_History": None, "LoanAmount": None}
    result = predict_applicant(applicant, tree_bundle)
    assert 0.0 <= result["risk_probability"] <= 1.0


def test_zero_income_applicant_is_scored_not_rejected_with_an_error(
    tree_bundle: dict, good_applicant: dict
) -> None:
    applicant = {**good_applicant, "ApplicantIncome": 0.0, "CoapplicantIncome": 0.0}
    result = predict_applicant(applicant, tree_bundle)
    assert result["dti"] == config.DTI_CAP


def test_predict_applicants_preserves_order(
    tree_bundle: dict, good_applicant: dict, risky_applicant: dict
) -> None:
    frame = pd.DataFrame([risky_applicant, good_applicant])
    results = predict_applicants(frame, tree_bundle)
    assert results[0]["risk_probability"] > results[1]["risk_probability"]


def test_predict_applicants_rejects_missing_columns(tree_bundle: dict) -> None:
    incomplete = pd.DataFrame([dict.fromkeys(config.FEATURE_COLUMNS, 1)])
    with pytest.raises(ValueError, match="Missing required columns: LoanAmount"):
        predict_applicants(incomplete.drop(columns="LoanAmount"), tree_bundle)


def test_predictions_table_scores_the_sample_batch_file(tree_bundle: dict) -> None:
    sample = pd.read_csv(config.SAMPLE_BATCH_PATH, dtype={config.DEPENDENTS: "str"})
    table = predictions_table(sample, tree_bundle)
    assert len(table) == len(sample)
    assert table["top_reasons"].str.contains("the risk").all()


def test_what_if_reports_probability_change(tree_bundle: dict, good_applicant: dict) -> None:
    comparison = what_if(good_applicant, {"Credit_History": 0.0}, tree_bundle)
    assert comparison["approval_probability_change"] < 0
    assert comparison["after"]["risk_probability"] > comparison["before"]["risk_probability"]


def test_what_if_without_changes_is_identical(tree_bundle: dict, good_applicant: dict) -> None:
    comparison = what_if(good_applicant, {}, tree_bundle)
    assert comparison["approval_probability_change"] == 0
    assert not comparison["decision_changed"]


def test_sensitivity_curve_has_one_row_per_value(tree_bundle: dict, good_applicant: dict) -> None:
    curve = sensitivity_curve(good_applicant, "LoanAmount", [50.0, 500.0, 5000.0], tree_bundle)
    assert curve["LoanAmount"].tolist() == [50.0, 500.0, 5000.0]
    assert curve["approval_probability"].between(0, 1).all()


def test_load_model_bundle_explains_how_to_fix_a_missing_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make train"):
        load_model_bundle(tmp_path / "absent.joblib")
