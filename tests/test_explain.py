import numpy as np
import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.explain import (
    FEATURE_LABELS,
    describe_value,
    explain_frame,
    global_importance,
    grouped_contributions,
    positive_class_values,
    reason_text,
    source_feature,
    top_reasons,
)


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        ("Property_Area_Rural", config.PROPERTY_AREA),
        ("Dependents_3+", config.DEPENDENTS),
        ("Education_Not Graduate", config.EDUCATION),
        ("Credit_History_missing", config.CREDIT_HISTORY),
        ("dti", "dti"),
        ("ApplicantIncome", config.APPLICANT_INCOME),
    ],
)
def test_source_feature_maps_transformed_columns_back(column: str, expected: str) -> None:
    assert source_feature(column) == expected


def test_positive_class_values_handles_every_shap_output_shape() -> None:
    two_d = np.ones((2, 3))
    assert positive_class_values(two_d).shape == (2, 3)
    assert positive_class_values([np.zeros((2, 3)), two_d]).sum() == 6
    assert positive_class_values(np.stack([np.zeros((2, 3)), two_d], axis=2)).sum() == 6


def test_reason_text_states_the_direction() -> None:
    assert reason_text("dti", "12.0% of income", 0.4) == (
        "Debt-to-income ratio (12.0% of income) increased the risk"
    )
    assert reason_text("Credit_History", "meets guidelines", -1.2).endswith("decreased the risk")


def test_describe_value_reports_unknown_credit_history() -> None:
    readable = pd.Series({config.CREDIT_HISTORY: 1.0, "Credit_History_missing": 1.0})
    assert describe_value(config.CREDIT_HISTORY, readable) == "unknown"


def test_top_reasons_are_sorted_by_absolute_contribution() -> None:
    contributions = pd.Series({"dti": 0.2, config.CREDIT_HISTORY: -1.5, config.EDUCATION: 0.6})
    readable = pd.Series(
        {
            "dti": 0.1,
            config.CREDIT_HISTORY: 1.0,
            "Credit_History_missing": 0.0,
            config.EDUCATION: "Graduate",
        }
    )
    reasons = top_reasons(contributions, readable, top_k=2)
    assert [reason["feature"] for reason in reasons] == [config.CREDIT_HISTORY, config.EDUCATION]
    assert reasons[0]["direction"] == "decreases_risk"


@pytest.mark.parametrize("bundle_name", ["tree_bundle", "linear_bundle"])
def test_grouped_contributions_have_one_column_per_input_field(
    bundle_name: str, request: pytest.FixtureRequest, applicant_frame: pd.DataFrame
) -> None:
    bundle = request.getfixturevalue(bundle_name)
    contributions = grouped_contributions(bundle, bundle["explainer"], applicant_frame)
    expected = {*config.FEATURE_COLUMNS, "total_monthly_income", "emi", "dti", "lti"}
    assert set(contributions.columns) == expected


def test_bad_credit_history_increases_risk(tree_bundle: dict, risky_applicant: dict) -> None:
    frame = pd.DataFrame([risky_applicant])
    contributions = grouped_contributions(tree_bundle, tree_bundle["explainer"], frame)
    assert contributions[config.CREDIT_HISTORY].iloc[0] > 0


def test_explain_frame_returns_readable_reasons_per_row(
    linear_bundle: dict, good_applicant: dict, risky_applicant: dict
) -> None:
    frame = pd.DataFrame([good_applicant, risky_applicant])
    explanations = explain_frame(linear_bundle, linear_bundle["explainer"], frame)
    assert len(explanations) == 2
    assert all(len(reasons) == config.TOP_REASONS for reasons in explanations)
    assert all(reason["text"].endswith("the risk") for reason in explanations[1])


def test_global_importance_ranks_credit_history_first(tree_bundle: dict) -> None:
    sample = pd.read_csv(config.RAW_DATA_PATH, dtype={config.DEPENDENTS: "str"}).sample(
        300, random_state=config.RANDOM_SEED
    )[config.FEATURE_COLUMNS]
    importance = global_importance(tree_bundle, tree_bundle["explainer"], sample)
    assert next(iter(importance)) == FEATURE_LABELS[config.CREDIT_HISTORY]
    assert list(importance.values()) == sorted(importance.values(), reverse=True)
