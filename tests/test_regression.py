import json
from pathlib import Path

import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.predict import load_model_bundle, predict_applicants

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "regression_cases.json"
TOLERANCE = 1e-4

pytestmark = pytest.mark.skipif(
    not config.MODEL_PATH.exists() or not FIXTURE_PATH.exists(),
    reason="needs the committed model and regression fixture",
)


@pytest.fixture(scope="module")
def cases() -> list[dict]:
    return json.loads(FIXTURE_PATH.read_text())


@pytest.fixture(scope="module")
def results(cases: list[dict]) -> list[dict]:
    frame = pd.DataFrame([case["input"] for case in cases])
    return predict_applicants(frame, load_model_bundle())


def test_fixture_covers_sample_file_and_edge_cases(cases: list[dict]) -> None:
    assert len(cases) >= 10
    assert any(case["input"]["ApplicantIncome"] == 0 for case in cases)
    assert any(case["input"]["Credit_History"] is None for case in cases)


def test_risk_probabilities_match_saved_values(cases: list[dict], results: list[dict]) -> None:
    for case, result in zip(cases, results, strict=True):
        assert result["risk_probability"] == pytest.approx(
            case["expected_risk_probability"], abs=TOLERANCE
        )


def test_decisions_match_saved_values(cases: list[dict], results: list[dict]) -> None:
    assert [result["decision"] for result in results] == [
        case["expected_decision"] for case in cases
    ]


def test_top_reasons_match_saved_values(cases: list[dict], results: list[dict]) -> None:
    assert [result["reasons"][0]["feature"] for result in results] == [
        case["expected_top_reason"] for case in cases
    ]
