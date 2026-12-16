import json
import os
from pathlib import Path

import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.data import load_training_frame, split_features_target
from loan_predictor.estimators import (
    LIGHTGBM,
    LOGISTIC_REGRESSION,
    NO_HANDLING,
    build_model_pipeline,
)
from loan_predictor.explain import build_explainer
from loan_predictor.metrics import bayes_threshold
from loan_predictor.train import build_bundle, calibrated_model

GOOD_APPLICANT = {
    "ApplicantIncome": 8000.0,
    "CoapplicantIncome": 2000.0,
    "LoanAmount": 40.0,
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


def small_bundle(model_name: str, params: dict) -> dict:
    frame = load_training_frame().sample(1200, random_state=config.RANDOM_SEED)
    features, target = split_features_target(frame)
    pipeline = build_model_pipeline(model_name, NO_HANDLING, params)
    model = calibrated_model(pipeline, "sigmoid").fit(features, target)
    winner = {"model": model_name, "imbalance_strategy": NO_HANDLING, "params": params}
    bundle = build_bundle(model, winner, "sigmoid", bayes_threshold(), features)
    return {**bundle, "explainer": build_explainer(bundle)}


@pytest.fixture(scope="session")
def tree_bundle() -> dict:
    return small_bundle(LIGHTGBM, {"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 8})


@pytest.fixture(scope="session")
def linear_bundle() -> dict:
    return small_bundle(LOGISTIC_REGRESSION, {"C": 1.0})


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
