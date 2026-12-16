import json
from pathlib import Path

import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.data import (
    create_split_indices,
    drop_duplicate_rows,
    encode_target,
    ensure_split_indices,
    load_raw_data,
    load_split_indices,
    load_training_frame,
    sample_applicants,
    split_features_target,
)


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_raw_data()


def test_raw_data_has_expected_schema(raw: pd.DataFrame) -> None:
    assert list(raw.columns) == [*config.FEATURE_COLUMNS, config.TARGET_COLUMN]
    assert raw[config.DEPENDENTS].isin(config.CATEGORY_LEVELS[config.DEPENDENTS]).all()


def test_encode_target_marks_rejections_as_high_risk() -> None:
    assert encode_target(pd.Series(["Y", "N", "Y"])).tolist() == [0, 1, 0]


def test_split_is_stratified_and_disjoint(raw: pd.DataFrame) -> None:
    indices = create_split_indices(raw)
    assert not set(indices["train"]) & set(indices["test"])
    assert len(indices["test"]) == round(len(raw) * config.TEST_SIZE)
    train_rate = encode_target(raw[config.TARGET_COLUMN].iloc[indices["train"]]).mean()
    test_rate = encode_target(raw[config.TARGET_COLUMN].iloc[indices["test"]]).mean()
    assert train_rate == pytest.approx(test_rate, abs=0.005)


def test_split_is_deterministic(raw: pd.DataFrame) -> None:
    assert create_split_indices(raw) == create_split_indices(raw)


def test_saved_split_matches_a_fresh_split(raw: pd.DataFrame) -> None:
    assert load_split_indices() == create_split_indices(raw)


def test_ensure_split_indices_creates_then_reuses_file(raw: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    created = ensure_split_indices(raw, path)
    payload = json.loads(path.read_text())
    assert payload["seed"] == config.RANDOM_SEED
    assert ensure_split_indices(raw, path) == created


def test_ensure_split_indices_rejects_mismatched_file(raw: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    ensure_split_indices(raw.head(100), path)
    with pytest.raises(ValueError, match="does not match"):
        ensure_split_indices(raw, path)


def test_drop_duplicate_rows_keeps_first_occurrence() -> None:
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    assert drop_duplicate_rows(frame).index.tolist() == [0, 2]


def test_split_features_target_excludes_target(raw: pd.DataFrame) -> None:
    features, target = split_features_target(raw.head(10))
    assert config.TARGET_COLUMN not in features.columns
    assert set(target.unique()) <= {0, 1}


def test_sample_applicants_come_from_the_training_split_only() -> None:
    sample = sample_applicants()
    training = load_training_frame()[config.FEATURE_COLUMNS]
    matches = sample.merge(training, how="inner", on=config.FEATURE_COLUMNS)
    assert len(sample) == config.SAMPLE_APPLICANT_ROWS
    assert len(matches.drop_duplicates()) == len(sample)


def test_committed_sample_file_matches_the_generator() -> None:
    committed = pd.read_csv(config.SAMPLE_BATCH_PATH, dtype={config.DEPENDENTS: "str"})
    pd.testing.assert_frame_equal(committed, sample_applicants(), check_dtype=False)
