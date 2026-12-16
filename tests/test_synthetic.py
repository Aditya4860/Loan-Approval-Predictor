from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.data import encode_target, load_raw_data
from loan_predictor.synthetic import (
    generate_synthetic_loan_data,
    rule_high_risk_probability,
    unaffordable_flag,
    write_new_dataset,
)


def test_generator_reproduces_the_original_dataset_exactly() -> None:
    generated = generate_synthetic_loan_data()
    original = load_raw_data()
    pd.testing.assert_frame_equal(generated, original, check_dtype=False)


def test_write_new_dataset_refuses_to_overwrite_existing_file(tmp_path: Path) -> None:
    existing = tmp_path / "loan_data.csv"
    existing.write_text("keep me")
    with pytest.raises(FileExistsError):
        write_new_dataset(existing)
    assert existing.read_text() == "keep me"


def test_unaffordable_flag_is_missing_when_loan_amount_is_missing(
    applicant_frame: pd.DataFrame,
) -> None:
    assert unaffordable_flag(applicant_frame.assign(LoanAmount=np.nan)).isna().all()


def test_rule_probability_is_a_valid_probability() -> None:
    raw = load_raw_data()
    probability = rule_high_risk_probability(raw, unaffordable_rate=0.2)
    assert np.all((probability >= 0) & (probability <= 1))


def test_rule_probability_ranks_rejections_higher() -> None:
    raw = load_raw_data()
    probability = rule_high_risk_probability(raw, unaffordable_rate=0.2)
    target = encode_target(raw[config.TARGET_COLUMN])
    assert probability[target == 1].mean() > probability[target == 0].mean()
