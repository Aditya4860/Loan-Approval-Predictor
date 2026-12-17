import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from loan_predictor import config
from scripts import smoke_test_containers as smoke

needs_model = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="needs the committed model")


def routed_through(client: TestClient) -> Callable[..., tuple[int, str]]:
    """Answer API URLs with the in-process app and app URLs like a healthy Streamlit server."""

    def fake_request(url: str, payload: object = None) -> tuple[int, str]:
        if url.startswith(smoke.APP_URL):
            return 200, "ok" if url.endswith("/_stcore/health") else "<html></html>"
        path = url.removeprefix(smoke.API_URL)
        response = client.get(path) if payload is None else client.post(path, json=payload)
        return response.status_code, response.text

    return fake_request


@pytest.fixture
def real_api(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with TestClient(app) as client:
        monkeypatch.setattr(smoke, "http_request", routed_through(client))
        yield


@needs_model
@pytest.mark.usefixtures("real_api")
def test_every_check_passes_against_the_committed_model() -> None:
    assert smoke.run_checks(smoke.CHECKS)


@needs_model
@pytest.mark.usefixtures("real_api")
def test_fixture_check_fails_when_a_saved_decision_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = json.loads(smoke.FIXTURE_PATH.read_text(encoding="utf-8"))
    flipped = {"approve": "reject", "reject": "approve"}
    cases[0]["expected_decision"] = flipped[cases[0]["expected_decision"]]
    tampered = tmp_path / "cases.json"
    tampered.write_text(json.dumps(cases), encoding="utf-8")
    monkeypatch.setattr(smoke, "FIXTURE_PATH", tampered)
    with pytest.raises(smoke.SmokeCheckError, match="case 0"):
        smoke.check_api_matches_regression_fixture()


def test_run_checks_reports_a_failing_check(capsys: pytest.CaptureFixture[str]) -> None:
    def check_always_fails() -> str:
        raise smoke.SmokeCheckError("broken")

    def check_always_passes() -> str:
        return "fine"

    assert not smoke.run_checks([check_always_passes, check_always_fails])
    output = capsys.readouterr().out
    assert "PASS  always passes: fine" in output
    assert "FAIL  always fails" in output


def test_regression_cases_are_converted_to_api_fields() -> None:
    row = {
        config.APPLICANT_INCOME: 5000.0,
        config.COAPPLICANT_INCOME: 0.0,
        config.LOAN_AMOUNT: 40.0,
        config.LOAN_TERM: 360,
        config.CREDIT_HISTORY: 1.0,
        config.EMPLOYMENT_STATUS: "Salaried",
        config.MARITAL_STATUS: "No",
        config.DEPENDENTS: "0",
        config.EDUCATION: "Graduate",
        config.PROPERTY_AREA: "Urban",
    }
    applicant = smoke.as_api_applicant(row)
    assert applicant["credit_history"] == 1
    assert isinstance(applicant["credit_history"], int)
    assert smoke.accepted_by_api(applicant)
    assert smoke.as_api_applicant({**row, config.CREDIT_HISTORY: None})["credit_history"] is None
    assert not smoke.accepted_by_api({**applicant, "loan_amount": None})


def test_waiting_gives_up_when_nothing_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(url: str, payload: object = None) -> tuple[int, str]:
        raise ConnectionRefusedError(url)

    monkeypatch.setattr(smoke, "http_request", refuse)
    monkeypatch.setattr(smoke.time, "sleep", lambda seconds: None)
    with pytest.raises(smoke.SmokeCheckError, match="did not answer"):
        smoke.wait_until_ready("http://localhost:1/health", timeout=0.05)
