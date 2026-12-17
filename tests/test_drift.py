import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.data import load_test_frame, load_training_frame, split_features_target
from loan_predictor.drift import (
    MAJOR,
    MODERATE,
    STABLE,
    drift_level,
    drift_report,
    population_stability_index,
    reference_distribution,
)


@pytest.fixture(scope="module")
def reference() -> dict:
    features, _ = split_features_target(load_training_frame())
    return reference_distribution(features)


@pytest.fixture(scope="module")
def test_features() -> pd.DataFrame:
    features, _ = split_features_target(load_test_frame())
    return features


def test_reference_shares_sum_to_one_for_every_input(reference: dict) -> None:
    assert config.LOAN_AMOUNT in reference
    assert config.PROPERTY_AREA in reference
    for stored in reference.values():
        assert sum(stored["shares"].values()) == pytest.approx(1.0)


def test_identical_distributions_have_zero_psi() -> None:
    shares = {"a": 0.25, "b": 0.75}
    assert population_stability_index(shares, shares) == pytest.approx(0.0)
    assert population_stability_index(shares, {"a": 0.75, "b": 0.25}) > 0.25


def test_an_empty_bucket_keeps_psi_finite() -> None:
    assert population_stability_index({"a": 1.0}, {"b": 1.0}) < float("inf")


@pytest.mark.parametrize(
    ("psi", "level"), [(0.0, STABLE), (0.099, STABLE), (0.1, MODERATE), (0.25, MAJOR)]
)
def test_drift_levels_follow_the_conventional_limits(psi: float, level: str) -> None:
    assert drift_level(psi) == level


def test_held_out_test_set_is_stable_against_training(
    reference: dict, test_features: pd.DataFrame
) -> None:
    report = drift_report(test_features, reference)
    assert report["checked"]
    assert {item["level"] for item in report["features"]} == {STABLE}


def test_tripled_loans_are_reported_first_as_a_major_shift(
    reference: dict, test_features: pd.DataFrame
) -> None:
    shifted = test_features.assign(**{config.LOAN_AMOUNT: test_features[config.LOAN_AMOUNT] * 3})
    report = drift_report(shifted, reference)
    assert report["features"][0]["feature"] == config.LOAN_AMOUNT
    assert report["features"][0]["level"] == MAJOR
    assert "Loan amount" in report["detail"]


def test_a_new_category_mix_is_reported(reference: dict, test_features: pd.DataFrame) -> None:
    report = drift_report(test_features.assign(**{config.PROPERTY_AREA: "Urban"}), reference)
    levels = {item["feature"]: item["level"] for item in report["features"]}
    assert levels[config.PROPERTY_AREA] == MAJOR


def test_small_batches_and_missing_references_are_not_checked(
    reference: dict, test_features: pd.DataFrame
) -> None:
    small = drift_report(test_features.head(config.DRIFT_MIN_ROWS - 1), reference)
    assert not small["checked"]
    assert str(config.DRIFT_MIN_ROWS) in small["detail"]
    assert not drift_report(test_features, {})["checked"]
