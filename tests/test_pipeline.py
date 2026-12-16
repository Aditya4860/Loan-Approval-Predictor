import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from loan_predictor import config
from loan_predictor.data import load_raw_data
from loan_predictor.features import build_preprocessor, human_readable_features


@pytest.fixture(scope="module")
def raw_sample() -> pd.DataFrame:
    return load_raw_data().sample(600, random_state=config.RANDOM_SEED)


@pytest.fixture(scope="module")
def fitted_preprocessor(raw_sample: pd.DataFrame) -> Pipeline:
    return build_preprocessor().fit(raw_sample)


def test_transform_output_has_no_missing_values(
    fitted_preprocessor: Pipeline, raw_sample: pd.DataFrame
) -> None:
    assert not fitted_preprocessor.transform(raw_sample).isna().any().any()


def test_feature_columns_are_stable_for_unseen_categories(
    fitted_preprocessor: Pipeline, applicant_frame: pd.DataFrame
) -> None:
    unseen = applicant_frame.assign(Property_Area="Metro", Dependents="7")
    expected = list(fitted_preprocessor.transform(applicant_frame).columns)
    assert list(fitted_preprocessor.transform(unseen).columns) == expected


def test_missing_inputs_are_imputed_from_training_statistics(
    fitted_preprocessor: Pipeline, raw_sample: pd.DataFrame, applicant_frame: pd.DataFrame
) -> None:
    missing = applicant_frame.assign(LoanAmount=np.nan, Credit_History=np.nan)
    readable = human_readable_features(fitted_preprocessor, missing)
    assert readable[config.LOAN_AMOUNT].iloc[0] == raw_sample[config.LOAN_AMOUNT].median()
    assert readable[config.CREDIT_HISTORY].iloc[0] == 1.0
    assert readable["Credit_History_missing"].iloc[0] == 1.0


def test_zero_income_applicant_gets_worst_case_ratios(
    fitted_preprocessor: Pipeline, applicant_frame: pd.DataFrame
) -> None:
    broke = applicant_frame.assign(ApplicantIncome=0.0, CoapplicantIncome=0.0)
    readable = human_readable_features(fitted_preprocessor, broke)
    assert readable["dti"].iloc[0] == config.DTI_CAP
    assert readable["lti"].iloc[0] == config.LTI_CAP
    assert not fitted_preprocessor.transform(broke).isna().any().any()


def test_imputation_statistics_come_from_fit_data_only(
    raw_sample: pd.DataFrame, applicant_frame: pd.DataFrame
) -> None:
    low = raw_sample.assign(LoanAmount=20.0)
    high = raw_sample.assign(LoanAmount=200.0)
    missing = applicant_frame.assign(LoanAmount=np.nan)
    low_value = human_readable_features(build_preprocessor().fit(low), missing)
    high_value = human_readable_features(build_preprocessor().fit(high), missing)
    assert low_value[config.LOAN_AMOUNT].iloc[0] == 20.0
    assert high_value[config.LOAN_AMOUNT].iloc[0] == 200.0


def test_scaled_numeric_features_are_centred_on_fit_data(
    fitted_preprocessor: Pipeline, raw_sample: pd.DataFrame
) -> None:
    transformed = fitted_preprocessor.transform(raw_sample)
    assert transformed["dti"].mean() == pytest.approx(0.0, abs=1e-6)
