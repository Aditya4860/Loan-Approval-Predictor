import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.predict import APPROVE, load_model_bundle, predict_applicant
from loan_predictor.recourse import (
    cheapest_per_feature,
    coapplicant_candidates,
    credit_candidates,
    loan_candidates,
    recourse_options,
    term_candidates,
)

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="needs the committed model")

BASE = {
    config.APPLICANT_INCOME: 3000.0,
    config.COAPPLICANT_INCOME: 0.0,
    config.LOAN_AMOUNT: 120.0,
    config.LOAN_TERM: 360,
    config.CREDIT_HISTORY: 1.0,
    config.EMPLOYMENT_STATUS: "Salaried",
    config.MARITAL_STATUS: "No",
    config.DEPENDENTS: "0",
    config.EDUCATION: "Graduate",
    config.PROPERTY_AREA: "Urban",
}
RANGES = {
    config.LOAN_AMOUNT: [10.0, 144.0],
    config.LOAN_TERM: [120.0, 480.0],
    config.COAPPLICANT_INCOME: [0.0, 11000.0],
}


@pytest.fixture(scope="module")
def bundle() -> dict:
    return load_model_bundle()


def applied(option: dict) -> dict:
    return {**BASE, **{change["feature"]: change["suggested"] for change in option["changes"]}}


def test_every_suggestion_really_turns_the_rejection_into_an_approval(bundle: dict) -> None:
    assert predict_applicant(BASE, bundle)["decision"] != APPROVE
    recourse = recourse_options(BASE, bundle)
    assert not recourse["already_approved"]
    assert recourse["options"]
    for option in recourse["options"]:
        result = predict_applicant(applied(option), bundle)
        assert result["decision"] == APPROVE
        assert result["approval_probability"] == pytest.approx(option["approval_probability"])


def test_suggestions_only_touch_inputs_the_applicant_controls(bundle: dict) -> None:
    controllable = {
        config.LOAN_AMOUNT,
        config.LOAN_TERM,
        config.COAPPLICANT_INCOME,
        config.CREDIT_HISTORY,
    }
    for option in recourse_options(BASE, bundle)["options"]:
        assert {change["feature"] for change in option["changes"]} <= controllable
        assert option["text"].endswith(".")


def test_suggested_values_stay_inside_the_training_range(bundle: dict) -> None:
    ranges = bundle["training_ranges"]
    for option in recourse_options(BASE, bundle)["options"]:
        for change in option["changes"]:
            if change["feature"] in ranges:
                low, high = ranges[change["feature"]]
                assert low <= change["suggested"] <= high


def test_approved_applicants_need_no_recourse(bundle: dict) -> None:
    approved = {**BASE, config.LOAN_AMOUNT: 20.0, config.APPLICANT_INCOME: 9000.0}
    recourse = recourse_options(approved, bundle)
    assert recourse["already_approved"]
    assert recourse["options"] == []


def test_credit_history_is_ranked_after_quicker_changes() -> None:
    table = pd.DataFrame(
        {
            "changes": [
                {config.CREDIT_HISTORY: 1.0},
                {config.LOAN_AMOUNT: 30.0},
                {config.LOAN_AMOUNT: 20.0},
                {config.LOAN_TERM: 480},
            ],
            "effort": [0.0, 0.25, 0.5, 0.33],
            "decision": [APPROVE, APPROVE, APPROVE, "reject"],
        }
    )
    ranked = cheapest_per_feature(table)
    assert [list(change) for change in ranked["changes"]] == [
        [config.LOAN_AMOUNT],
        [config.CREDIT_HISTORY],
    ]
    assert ranked.iloc[0]["changes"][config.LOAN_AMOUNT] == 30.0


def test_bad_credit_alone_is_fixed_by_meeting_the_guidelines(bundle: dict) -> None:
    applicant = {**BASE, config.LOAN_AMOUNT: 20.0, config.CREDIT_HISTORY: 0.0}
    options = recourse_options(applicant, bundle)["options"]
    assert options
    assert options[-1]["changes"][0]["feature"] == config.CREDIT_HISTORY


def test_an_unreachable_approval_is_said_plainly(bundle: dict) -> None:
    hopeless = {
        **BASE,
        config.APPLICANT_INCOME: 0.0,
        config.LOAN_AMOUNT: 400.0,
        config.CREDIT_HISTORY: 0.0,
    }
    recourse = recourse_options(hopeless, bundle)
    assert recourse["options"] == []
    assert "No change" in recourse["detail"]


def test_candidate_grids_move_in_the_helpful_direction() -> None:
    loans = loan_candidates(BASE, RANGES)
    assert loans
    assert all(10.0 <= item[config.LOAN_AMOUNT] < 120.0 for item in loans)
    assert loans[0]["effort"] < loans[-1]["effort"]
    assert all(item[config.LOAN_TERM] > 360 for item in term_candidates(BASE, RANGES))
    assert all(item[config.COAPPLICANT_INCOME] > 0 for item in coapplicant_candidates(BASE, RANGES))
    assert credit_candidates(BASE) == []
    assert loan_candidates({**BASE, config.LOAN_AMOUNT: None}, RANGES) == []
