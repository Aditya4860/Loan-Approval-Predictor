import json
import os
from pathlib import Path

import pandas as pd
import pytest

GOOD_APPLICANT = {
    "ApplicantIncome": 8000.0,
    "CoapplicantIncome": 2000.0,
    "LoanAmount": 150.0,
    "Loan_Amount_Term": 360,
    "Credit_History": 1.0,
    "Employment_Status": "Salaried",
    "Marital_Status": "Yes",
    "Dependents": "1",
    "Education": "Graduate",
    "Property_Area": "Semiurban",
}

RISKY_APPLICANT = {
    "ApplicantIncome": 3000.0,
    "CoapplicantIncome": 0.0,
    "LoanAmount": 400.0,
    "Loan_Amount_Term": 120,
    "Credit_History": 0.0,
    "Employment_Status": "Self_Employed",
    "Marital_Status": "No",
    "Dependents": "3+",
    "Education": "Not Graduate",
    "Property_Area": "Rural",
}


@pytest.fixture
def good_applicant() -> dict:
    return dict(GOOD_APPLICANT)


@pytest.fixture
def risky_applicant() -> dict:
    return dict(RISKY_APPLICANT)


@pytest.fixture
def applicant_frame() -> pd.DataFrame:
    return pd.DataFrame([GOOD_APPLICANT])


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    summary_path = os.environ.get("TEST_SUMMARY_PATH")
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if not summary_path or reporter is None:
        return
    counts = {
        outcome: len(reporter.stats.get(outcome, []))
        for outcome in ["passed", "failed", "error", "skipped"]
    }
    summary = {"tests_collected": session.testscollected, **counts, "exit_status": exitstatus}
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(summary, indent=2))
