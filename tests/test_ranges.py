import numpy as np
import pandas as pd

from loan_predictor import config
from loan_predictor.data import load_training_frame, split_features_target
from loan_predictor.features import DTI
from loan_predictor.predict import predict_applicant
from loan_predictor.ranges import RANGE_CHECKED_FEATURES, training_ranges, unusual_inputs

RANGES = {config.LOAN_AMOUNT: [10.0, 150.0], config.APPLICANT_INCOME: [800.0, 30000.0]}


def test_training_ranges_cover_every_checked_feature() -> None:
    features, _ = split_features_target(load_training_frame())
    ranges = training_ranges(features)
    assert list(ranges) == RANGE_CHECKED_FEATURES
    for low, high in ranges.values():
        assert np.isfinite(low)
        assert low <= high
    assert ranges[DTI][1] < 1.0


def test_values_inside_the_range_raise_nothing() -> None:
    row = pd.Series({config.LOAN_AMOUNT: 150.0, config.APPLICANT_INCOME: 800.0})
    assert unusual_inputs(row, RANGES) == []


def test_values_outside_the_range_are_named_with_their_side() -> None:
    row = pd.Series({config.LOAN_AMOUNT: 400.0, config.APPLICANT_INCOME: 100.0})
    items = {item["feature"]: item for item in unusual_inputs(row, RANGES)}
    assert set(items) == {config.LOAN_AMOUNT, config.APPLICANT_INCOME}
    assert "higher than for 99% of training applicants" in items[config.LOAN_AMOUNT]["text"]
    assert items[config.LOAN_AMOUNT]["typical_range"] == ["₹10,000", "₹150,000"]
    assert "lower than for 99% of training applicants" in items[config.APPLICANT_INCOME]["text"]


def test_missing_values_are_not_reported() -> None:
    row = pd.Series({config.LOAN_AMOUNT: np.nan, config.APPLICANT_INCOME: 5000.0})
    assert unusual_inputs(row, RANGES) == []


def test_predictions_flag_a_loan_far_above_the_training_range(
    tree_bundle: dict, good_applicant: dict
) -> None:
    assert predict_applicant(good_applicant, tree_bundle)["unusual_inputs"] == []
    large = predict_applicant({**good_applicant, config.LOAN_AMOUNT: 5000.0}, tree_bundle)
    assert config.LOAN_AMOUNT in [item["feature"] for item in large["unusual_inputs"]]


def test_bundles_saved_before_ranges_existed_still_predict(
    tree_bundle: dict, good_applicant: dict
) -> None:
    older = {key: value for key, value in tree_bundle.items() if key != "training_ranges"}
    result = predict_applicant({**good_applicant, config.LOAN_AMOUNT: 5000.0}, older)
    assert result["unusual_inputs"] == []
