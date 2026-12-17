import json
from pathlib import Path

import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.data import load_test_frame
from loan_predictor.monitoring import monitoring_summary, write_monitoring_summary


@pytest.fixture(scope="module")
def summary(tree_bundle: dict) -> dict:
    features = load_test_frame()[config.FEATURE_COLUMNS].head(300)
    return monitoring_summary(features, tree_bundle)


def test_held_out_features_are_stable_and_the_control_shift_is_caught(summary: dict) -> None:
    assert summary["test_set"]["shifted_inputs"] == []
    control = summary["loan_amount_multiplied"]
    assert control["factor"] == config.DRIFT_CONTROL_LOAN_FACTOR
    assert control["max_psi_feature"] == "Loan amount"
    assert control["max_psi"] > config.DRIFT_PSI_LEVELS[1]


def test_unusual_input_share_counts_applicants_and_inputs(summary: dict) -> None:
    unusual = summary["unusual_inputs_on_test_set"]
    assert unusual["applicants"] == 300
    assert 0.0 <= unusual["share_with_any"] <= 1.0
    assert sum(unusual["count_by_input"].values()) >= unusual["share_with_any"] * 300


def test_summary_is_written_as_json(summary: dict, tmp_path: Path) -> None:
    path = tmp_path / "reports" / "monitoring.json"
    write_monitoring_summary(summary, path)
    assert json.loads(path.read_text(encoding="utf-8"))["test_set"]["max_psi"] >= 0.0


def test_committed_summary_has_the_fields_the_docs_quote() -> None:
    committed = json.loads(config.MONITORING_PATH.read_text(encoding="utf-8"))
    assert isinstance(committed["test_set"]["max_psi"], float)
    assert isinstance(committed["unusual_inputs_on_test_set"]["share_with_any"], float)
    assert pd.notna(committed["loan_amount_multiplied"]["max_psi"])
