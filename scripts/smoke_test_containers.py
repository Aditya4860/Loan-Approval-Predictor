import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from api.schemas import EXAMPLE_APPLICANT, FIELD_TO_COLUMN, Applicant
from loan_predictor import config

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "regression_cases.json"
API_URL = os.environ.get("SMOKE_API_URL", "http://localhost:8000")
APP_URL = os.environ.get("SMOKE_APP_URL", "http://localhost:8501")
RISK_TOLERANCE = 1e-4
READY_TIMEOUT_SECONDS = 180
REQUEST_TIMEOUT_SECONDS = 60
COLUMN_TO_FIELD = {column: field for field, column in FIELD_TO_COLUMN.items()}


class SmokeCheckError(Exception):
    """A running container answered, but not as expected."""


def require(condition: bool, message: str) -> None:
    """Fail the current check with a message when the condition is false."""
    if not condition:
        raise SmokeCheckError(message)


def http_request(url: str, payload: Any = None) -> tuple[int, str]:
    """Status code and body text of a GET, or of a JSON POST when a payload is given."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8")


def http_json(url: str, payload: Any = None) -> tuple[int, Any]:
    """Status code and parsed JSON body."""
    status, body = http_request(url, payload)
    return status, json.loads(body) if body else None


def wait_until_ready(url: str, timeout: float = READY_TIMEOUT_SECONDS) -> None:
    """Poll a URL until it answers 200, so the checks also work without compose --wait."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if http_request(url)[0] == 200:
                return
        except OSError:
            pass
        time.sleep(2)
    raise SmokeCheckError(f"{url} did not answer 200 within {timeout:.0f} s")


def as_api_applicant(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a regression case from dataset column names to the API's field names."""
    applicant = {COLUMN_TO_FIELD[column]: value for column, value in row.items()}
    credit = applicant["credit_history"]
    applicant["credit_history"] = None if credit is None else int(credit)
    return applicant


def check_api_health() -> str:
    status, body = http_json(f"{API_URL}/health")
    require(status == 200, f"/health returned {status}: {body}")
    require(body["status"] == "ok" and body["model_loaded"], f"model not loaded: {body}")
    return f"model {body['model_name']}, threshold {body['threshold']}"


def check_api_predicts_with_reasons() -> str:
    status, body = http_json(f"{API_URL}/predict", EXAMPLE_APPLICANT)
    require(status == 200, f"/predict returned {status}: {body}")
    require(body["decision"] in {"approve", "reject"}, f"unexpected decision {body['decision']}")
    require(len(body["reasons"]) == config.TOP_REASONS, f"reasons: {body['reasons']}")
    return f"{body['decision']} at risk {body['risk_probability']:.3f}"


def accepted_by_api(applicant: dict[str, Any]) -> bool:
    """Whether the API schema accepts this applicant; the fixture also holds pipeline-only cases."""
    try:
        Applicant(**applicant)
    except ValidationError:
        return False
    return True


def check_api_matches_regression_fixture() -> str:
    all_cases = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    cases = [case for case in all_cases if accepted_by_api(as_api_applicant(case["input"]))]
    require(len(cases) >= len(all_cases) - 2, f"only {len(cases)} cases fit the API schema")
    payload = {"applicants": [as_api_applicant(case["input"]) for case in cases]}
    status, body = http_json(f"{API_URL}/predict/batch", payload)
    require(status == 200, f"/predict/batch returned {status}: {body}")
    predictions = body["predictions"]
    require(len(predictions) == len(cases), f"{len(predictions)} predictions for {len(cases)}")
    for index, (case, prediction) in enumerate(zip(cases, predictions, strict=True)):
        gap = abs(prediction["risk_probability"] - case["expected_risk_probability"])
        require(gap <= RISK_TOLERANCE, f"case {index}: risk differs by {gap:.6f}")
        require(
            prediction["decision"] == case["expected_decision"],
            f"case {index}: {prediction['decision']} != {case['expected_decision']}",
        )
        require(
            prediction["reasons"][0]["feature"] == case["expected_top_reason"],
            f"case {index}: top reason {prediction['reasons'][0]['feature']}",
        )
    skipped = len(all_cases) - len(cases)
    return f"{len(cases)} saved cases reproduced, {skipped} outside the API schema skipped"


def check_api_rejects_invalid_input() -> str:
    invalid = {**EXAMPLE_APPLICANT, "applicant_income": -1, "unexpected": 1}
    status, body = http_json(f"{API_URL}/predict", invalid)
    require(status == 422, f"invalid input returned {status}")
    fields = sorted(error["field"] for error in body["errors"])
    require(len(fields) == 2, f"errors: {body['errors']}")
    return f"422 naming {', '.join(fields)}"


def check_api_suggests_recourse() -> str:
    rejected = {**EXAMPLE_APPLICANT, "loan_amount": 120, "applicant_income": 3000}
    status, body = http_json(f"{API_URL}/recourse", rejected)
    require(status == 200, f"/recourse returned {status}: {body}")
    require(not body["already_approved"], "expected a rejection to need recourse")
    for option in body["options"]:
        changed = {change["feature"]: change["suggested"] for change in option["changes"]}
        applicant = {**rejected, **{COLUMN_TO_FIELD[key]: value for key, value in changed.items()}}
        if applicant.get("credit_history") is not None:
            applicant["credit_history"] = int(applicant["credit_history"])
        applicant["loan_term_months"] = int(applicant["loan_term_months"])
        status, rescored = http_json(f"{API_URL}/predict", applicant)
        require(rescored["decision"] == "approve", f"suggestion not approved: {option['text']}")
    return f"{len(body['options'])} suggestion(s), each approved when applied"


def check_app_health() -> str:
    status, body = http_request(f"{APP_URL}/_stcore/health")
    require(status == 200 and body.strip() == "ok", f"app health returned {status}: {body}")
    return "streamlit server healthy"


def check_app_serves_page() -> str:
    status, body = http_request(APP_URL)
    require(status == 200 and "<html" in body.lower(), f"app page returned {status}")
    return f"page served, {len(body)} bytes"


CHECKS: list[Callable[[], str]] = [
    check_api_health,
    check_api_predicts_with_reasons,
    check_api_matches_regression_fixture,
    check_api_rejects_invalid_input,
    check_api_suggests_recourse,
    check_app_health,
    check_app_serves_page,
]


def run_checks(checks: list[Callable[[], str]]) -> bool:
    """Run every check, print PASS or FAIL for each, and report whether all passed."""
    passed = True
    for check in checks:
        name = check.__name__.removeprefix("check_").replace("_", " ")
        try:
            print(f"PASS  {name}: {check()}")
        except (SmokeCheckError, KeyError, TypeError, ValueError, OSError) as error:
            print(f"FAIL  {name}: {error!r}")
            passed = False
    return passed


def main() -> None:
    wait_until_ready(f"{API_URL}/health")
    wait_until_ready(f"{APP_URL}/_stcore/health")
    sys.exit(0 if run_checks(CHECKS) else 1)


if __name__ == "__main__":
    main()
