import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loan_predictor import config, credit_card, real_data, tracking, train
from loan_predictor.estimators import CLASS_WEIGHT, LIGHTGBM, LOGISTIC_REGRESSION, NO_HANDLING


@pytest.fixture(scope="module")
def clients() -> pd.DataFrame:
    rng = np.random.default_rng(config.RANDOM_SEED)
    rows = 900
    lateness = rng.normal(size=rows)
    frame = pd.DataFrame({"ID": np.arange(1, rows + 1)})
    frame[credit_card.CREDIT_LIMIT] = rng.integers(1, 50, size=rows) * 10_000
    frame[credit_card.SEX] = rng.integers(1, 3, size=rows)
    frame[credit_card.EDUCATION] = rng.integers(0, 7, size=rows)
    frame["MARRIAGE"] = rng.integers(0, 4, size=rows)
    frame["AGE"] = rng.integers(21, 70, size=rows)
    for column in credit_card.DELAY_COLUMNS:
        frame[column] = np.clip(np.round(lateness + rng.normal(size=rows)), -2, 8).astype(int)
    for column in credit_card.BILL_COLUMNS:
        frame[column] = rng.integers(-5_000, 200_000, size=rows)
    for column in credit_card.PAYMENT_COLUMNS:
        frame[column] = rng.integers(0, 20_000, size=rows)
    defaulted = rng.uniform(size=rows) < 1 / (1 + np.exp(1.2 - 1.5 * lateness))
    return frame.assign(**{credit_card.TARGET: defaulted.astype(int)})


def test_changed_download_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"published file")
    expected = hashlib.sha256(b"published file").hexdigest()
    assert credit_card.fetch_archive(archive, expected_sha256=expected) == archive
    archive.write_bytes(b"something else")
    with pytest.raises(ValueError, match="Unexpected dataset content"):
        credit_card.fetch_archive(archive, expected_sha256=expected)


def test_download_is_saved_only_after_its_content_is_verified(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    source.write_bytes(b"published file")
    expected = hashlib.sha256(b"published file").hexdigest()
    target = tmp_path / "external" / "archive.zip"
    with pytest.raises(ValueError, match="Unexpected dataset content"):
        credit_card.fetch_archive(target, source.as_uri(), "0" * 64)
    assert not target.exists()
    credit_card.fetch_archive(target, source.as_uri(), expected)
    assert target.read_bytes() == b"published file"


def test_repeated_clients_never_reach_both_split_sides(clients: pd.DataFrame) -> None:
    repeated = pd.concat([clients, clients.head(50).assign(ID=range(5000, 5050))])
    unique = credit_card.drop_repeated_clients(repeated)
    assert len(unique) == len(clients)
    training, test = credit_card.split_clients(unique)
    assert len(training.merge(test)) == 0
    assert training[credit_card.TARGET].mean() == pytest.approx(
        test[credit_card.TARGET].mean(), abs=0.01
    )


def test_model_inputs_exclude_personal_attributes_and_the_outcome(clients: pd.DataFrame) -> None:
    features, target = credit_card.model_inputs(clients)
    hidden = {*credit_card.EXCLUDED_COLUMNS, credit_card.TARGET, "ID"}
    assert hidden.isdisjoint(features.columns)
    assert set(target.unique()) == {0, 1}


def test_repayment_features_handle_credits_zero_bills_and_undocumented_education(
    clients: pd.DataFrame,
) -> None:
    client = clients.head(1).copy()
    client[credit_card.BILL_COLUMNS] = [[-500, 0, 0, 0, 0, 0]]
    client[credit_card.DELAY_COLUMNS] = [[2, 0, -1, 3, 0, 0]]
    client[credit_card.EDUCATION] = 0
    featured = credit_card.add_repayment_features(client).iloc[0]
    assert featured[credit_card.EDUCATION] == credit_card.OTHER_EDUCATION
    assert featured[credit_card.LATEST_UTILISATION] == 0.0
    assert featured[credit_card.PAID_SHARE] == credit_card.RATIO_CAP
    assert featured[credit_card.MONTHS_LATE] == 2
    assert featured[credit_card.WORST_DELAY] == 3


def test_preprocessor_output_is_complete_and_finite(clients: pd.DataFrame) -> None:
    features, _ = credit_card.model_inputs(clients)
    encoded = credit_card.build_credit_card_preprocessor().fit_transform(features)
    assert np.isfinite(encoded.to_numpy()).all()
    assert len(encoded) == len(features)


def test_benchmark_reports_the_model_and_both_reference_policies(
    clients: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "MODEL_NAMES", [LOGISTIC_REGRESSION, LIGHTGBM])
    monkeypatch.setattr(train, "IMBALANCE_STRATEGIES", [NO_HANDLING, CLASS_WEIGHT])
    tracking.configure_tracking((tmp_path / "mlruns").as_uri())
    path = tmp_path / "report.json"
    with tracking.start_parent_run("test"):
        report = real_data.run_real_data_benchmark(clients, 1, path)
    assert json.loads(path.read_text()) == report
    test = report["test"]
    assert test["rows"] + report["dataset"]["training_rows"] == len(clients)
    assert test["metrics"]["roc_auc"] > 0.6
    assert test["always_approve_cost"] == pytest.approx(
        config.COST_FALSE_APPROVAL * test["high_risk_rate"]
    )
    assert set(test["audit_by_sex"]["by_group"]) == set(credit_card.SEX_LABELS.values())
    assert 0.0 < test["late_payment_rule"]["recall"] < 1.0
