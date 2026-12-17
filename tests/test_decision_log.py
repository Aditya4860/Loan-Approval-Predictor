import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import EXAMPLE_APPLICANT
from loan_predictor import config, monitoring
from loan_predictor.decision_log import (
    LOG_COLUMNS,
    append_decisions,
    decision_log_frame,
    decision_log_path,
    decision_log_summary,
    decisions_by_day,
    json_safe,
    read_logged_inputs,
)
from loan_predictor.predict import predict_applicants


@pytest.fixture
def log_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "logs" / "decisions.jsonl"
    monkeypatch.setenv(config.DECISION_LOG_ENV, str(path))
    return path


@pytest.fixture
def client(tree_bundle: dict, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr("api.main.load_model_bundle", lambda: tree_bundle)
    with TestClient(app) as test_client:
        yield test_client


def test_logging_is_off_unless_the_environment_names_a_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(config.DECISION_LOG_ENV, raising=False)
    assert decision_log_path() is None
    monkeypatch.setenv(config.DECISION_LOG_ENV, "  ")
    assert decision_log_path() is None


def test_json_safe_turns_nan_and_numpy_values_into_plain_json() -> None:
    assert json_safe(np.nan) is None
    assert json_safe(None) is None
    assert json_safe(np.int64(3)) == 3
    assert json_safe("Urban") == "Urban"


def test_logged_inputs_round_trip(
    tree_bundle: dict, applicant_frame: pd.DataFrame, log_path: Path
) -> None:
    frame = pd.concat([applicant_frame, applicant_frame], ignore_index=True)
    frame.loc[1, config.CREDIT_HISTORY] = np.nan
    append_decisions(log_path, frame, predict_applicants(frame, tree_bundle), tree_bundle)
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[1]["inputs"][config.CREDIT_HISTORY] is None
    assert records[0]["decision"] in {"approve", "reject"}
    assert records[0]["model_name"] == tree_bundle["model_name"]
    restored = read_logged_inputs(log_path)
    assert list(restored.columns) == config.FEATURE_COLUMNS
    assert restored[config.APPLICANT_INCOME].tolist() == frame[config.APPLICANT_INCOME].tolist()


def test_api_appends_one_line_per_decision_when_enabled(client: TestClient, log_path: Path) -> None:
    client.post("/predict", json=EXAMPLE_APPLICANT)
    client.post("/predict/batch", json={"applicants": [EXAMPLE_APPLICANT] * 3})
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 4


def test_api_writes_nothing_when_logging_is_off(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(config.DECISION_LOG_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert client.post("/predict", json=EXAMPLE_APPLICANT).status_code == 200
    assert list(tmp_path.iterdir()) == []


def test_monitoring_cli_reports_drift_of_a_decision_log(
    tree_bundle: dict,
    log_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    frame = pd.read_csv(config.SAMPLE_BATCH_PATH, dtype={config.DEPENDENTS: str})
    batch = pd.concat([frame] * 10, ignore_index=True)
    append_decisions(log_path, batch, predict_applicants(batch, tree_bundle), tree_bundle)
    monkeypatch.setattr(monitoring, "load_model_bundle", lambda: tree_bundle)
    monkeypatch.setattr(sys, "argv", ["monitoring", "--decision-log", str(log_path)])
    monitoring.main()
    output = capsys.readouterr().out
    assert output.startswith(f"{len(batch)} logged applicants.")
    assert "PSI" in output


def test_decision_log_frame_summary_and_daily_counts(
    tree_bundle: dict, applicant_frame: pd.DataFrame, log_path: Path
) -> None:
    frame = pd.concat([applicant_frame] * 3, ignore_index=True)
    append_decisions(log_path, frame, predict_applicants(frame, tree_bundle), tree_bundle)
    log = decision_log_frame(log_path.read_text(encoding="utf-8").splitlines())
    assert list(log.columns) == LOG_COLUMNS
    summary = decision_log_summary(log)
    assert summary["decisions"] == 3
    assert 0.0 <= summary["approval_rate"] <= 1.0
    daily = decisions_by_day(log)
    assert daily["decisions"].sum() == 3


def test_an_empty_log_summarises_to_zero_decisions() -> None:
    log = decision_log_frame([])
    assert log.empty
    assert decision_log_summary(log) == {"decisions": 0}
