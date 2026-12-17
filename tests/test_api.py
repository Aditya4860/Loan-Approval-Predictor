import typing
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import EXAMPLE_APPLICANT, FIELD_TO_COLUMN, Applicant
from loan_predictor import config


def raise_missing_model() -> dict:
    raise FileNotFoundError("No trained model at models/loan_model.joblib. Run `make train` first.")


@pytest.fixture
def client(tree_bundle: dict, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr("api.main.load_model_bundle", lambda: tree_bundle)
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client: TestClient, tree_bundle: dict) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["threshold"] == tree_bundle["threshold"]


def test_predict_returns_decision_probabilities_and_reasons(client: TestClient) -> None:
    response = client.post("/predict", json=EXAMPLE_APPLICANT)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] in ("approve", "reject")
    assert 0.0 <= body["risk_probability"] <= 1.0
    assert len(body["reasons"]) == 3
    assert body["reasons"][0]["text"].endswith("the risk")


def test_predict_accepts_unknown_credit_history(client: TestClient) -> None:
    response = client.post("/predict", json={**EXAMPLE_APPLICANT, "credit_history": None})
    assert response.status_code == 200


def test_predict_defaults_coapplicant_income_to_zero(client: TestClient) -> None:
    applicant = {
        key: value for key, value in EXAMPLE_APPLICANT.items() if key != "coapplicant_income"
    }
    assert client.post("/predict", json=applicant).status_code == 200


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("applicant_income", -5, "greater than or equal to 0"),
        ("loan_amount", 0, "greater than 0"),
        ("loan_term_months", 0, "greater than 0"),
        ("credit_history", 3, "less than or equal to 1"),
        ("property_area", "Metro", "'Urban', 'Semiurban' or 'Rural'"),
        ("dependents", "4", "'0', '1', '2' or '3+'"),
    ],
)
def test_predict_rejects_invalid_fields_with_clear_messages(
    client: TestClient, field: str, value: object, message: str
) -> None:
    response = client.post("/predict", json={**EXAMPLE_APPLICANT, field: value})
    assert response.status_code == 422
    errors = response.json()["errors"]
    assert errors[0]["field"] == field
    assert message in errors[0]["message"]


def test_predict_lists_every_missing_field(client: TestClient) -> None:
    response = client.post("/predict", json={"applicant_income": 5000})
    fields = {error["field"] for error in response.json()["errors"]}
    assert {"loan_amount", "loan_term_months", "property_area"} <= fields


def test_predict_rejects_unexpected_fields(client: TestClient) -> None:
    response = client.post("/predict", json={**EXAMPLE_APPLICANT, "gender": "F"})
    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == "gender"


def test_batch_returns_predictions_in_order_with_counts(client: TestClient) -> None:
    risky = {**EXAMPLE_APPLICANT, "credit_history": 0, "loan_amount": 900, "applicant_income": 1500}
    response = client.post("/predict/batch", json={"applicants": [EXAMPLE_APPLICANT, risky]})
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 2
    assert body["approved_count"] + body["rejected_count"] == 2
    assert body["predictions"][1]["risk_probability"] > body["predictions"][0]["risk_probability"]


def test_batch_rejects_empty_list(client: TestClient) -> None:
    response = client.post("/predict/batch", json={"applicants": []})
    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == "applicants"


def test_batch_points_to_the_invalid_row(client: TestClient) -> None:
    bad = {**EXAMPLE_APPLICANT, "loan_amount": -1}
    response = client.post("/predict/batch", json={"applicants": [EXAMPLE_APPLICANT, bad]})
    assert response.json()["errors"][0]["field"] == "applicants.1.loan_amount"


def test_missing_model_returns_service_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.main.load_model_bundle", raise_missing_model)
    with TestClient(app) as test_client:
        prediction = test_client.post("/predict", json=EXAMPLE_APPLICANT)
        health = test_client.get("/health")
    assert prediction.status_code == 503
    assert "make train" in prediction.json()["detail"]
    assert health.status_code == 503
    assert health.json()["model_loaded"] is False


def test_api_category_choices_match_the_model_categories() -> None:
    for field, column in FIELD_TO_COLUMN.items():
        if column in config.CATEGORY_LEVELS:
            annotation = Applicant.model_fields[field].annotation
            assert set(typing.get_args(annotation)) == set(config.CATEGORY_LEVELS[column])


def test_predict_reports_inputs_outside_the_training_range(client: TestClient) -> None:
    usual = client.post("/predict", json=EXAMPLE_APPLICANT).json()
    assert usual["unusual_inputs"] == []
    response = client.post("/predict", json={**EXAMPLE_APPLICANT, "loan_amount": 5000})
    assert response.status_code == 200
    unusual = response.json()["unusual_inputs"]
    assert "LoanAmount" in [item["feature"] for item in unusual]
    assert unusual[0]["text"].endswith("so this prediction is less certain.")


def test_batch_reports_drift_only_for_large_enough_batches(client: TestClient) -> None:
    small = client.post("/predict/batch", json={"applicants": [EXAMPLE_APPLICANT] * 3}).json()
    assert small["drift"]["checked"] is False
    large_batch = {"applicants": [EXAMPLE_APPLICANT] * config.DRIFT_MIN_ROWS}
    drift = client.post("/predict/batch", json=large_batch).json()["drift"]
    assert drift["checked"] is True
    assert drift["features"][0]["level"] == "major shift"


def test_predict_returns_every_contribution_with_the_reasons_first(client: TestClient) -> None:
    body = client.post("/predict", json=EXAMPLE_APPLICANT).json()
    contributions = body["contributions"]
    sizes = [abs(item["contribution"]) for item in contributions]
    assert sizes == sorted(sizes, reverse=True)
    assert body["reasons"] == contributions[: len(body["reasons"])]


def test_recourse_explains_how_a_rejected_applicant_could_be_approved(client: TestClient) -> None:
    rejected = {**EXAMPLE_APPLICANT, "credit_history": 0, "loan_amount": 120}
    response = client.post("/recourse", json=rejected)
    assert response.status_code == 200
    body = response.json()
    assert body["already_approved"] is False
    for option in body["options"]:
        assert option["changes"]
        assert option["approval_probability"] >= 0.5


def test_recourse_validates_input_like_predict(client: TestClient) -> None:
    response = client.post("/recourse", json={**EXAMPLE_APPLICANT, "loan_amount": -1})
    assert response.status_code == 422
