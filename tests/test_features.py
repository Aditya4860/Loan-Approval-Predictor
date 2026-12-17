import numpy as np
import pandas as pd
import pytest

from loan_predictor import config
from loan_predictor.features import (
    CLEANED_COLUMNS,
    DTI,
    EMI,
    LTI,
    TOTAL_MONTHLY_INCOME,
    add_engineered_features,
    canonical_category,
    clean_raw_inputs,
    compute_dti,
    compute_emi,
    compute_lti,
    invalid_inputs,
    safe_ratio,
    total_monthly_income,
)


def series(*values: float | None) -> pd.Series:
    return pd.Series(values, dtype=float)


def test_total_monthly_income_adds_both_incomes() -> None:
    result = total_monthly_income(series(5000, 0), series(2000, 0))
    assert result.tolist() == [7000, 0]


def test_total_monthly_income_propagates_missing() -> None:
    assert total_monthly_income(series(None), series(100)).isna().all()


def test_emi_is_principal_divided_by_term_in_rupees() -> None:
    assert compute_emi(series(120), series(360)).iloc[0] == pytest.approx(120_000 / 360)


@pytest.mark.parametrize("term", [0, -12])
def test_emi_is_missing_for_non_positive_term(term: float) -> None:
    assert compute_emi(series(100), series(term)).isna().all()


def test_emi_propagates_missing_loan_amount() -> None:
    assert compute_emi(series(None), series(360)).isna().all()


def test_safe_ratio_divides_normally() -> None:
    assert safe_ratio(series(1), series(4), cap=10).iloc[0] == pytest.approx(0.25)


def test_safe_ratio_maps_zero_denominator_to_cap() -> None:
    assert safe_ratio(series(5), series(0), cap=10).iloc[0] == 10


def test_safe_ratio_returns_zero_when_both_are_zero() -> None:
    assert safe_ratio(series(0), series(0), cap=10).iloc[0] == 0


def test_safe_ratio_clips_to_cap() -> None:
    assert safe_ratio(series(1000), series(1), cap=10).iloc[0] == 10


def test_safe_ratio_keeps_missing_values_missing() -> None:
    result = safe_ratio(series(None, 1), series(1, None), cap=10)
    assert result.isna().all()


def test_dti_is_emi_over_monthly_income() -> None:
    assert compute_dti(series(500), series(10_000)).iloc[0] == pytest.approx(0.05)


def test_dti_for_zero_income_is_capped_at_worst_affordability() -> None:
    assert compute_dti(series(500), series(0)).iloc[0] == config.DTI_CAP


def test_lti_is_loan_over_annual_income() -> None:
    result = compute_lti(series(120), series(10_000))
    assert result.iloc[0] == pytest.approx(120_000 / 120_000)


def test_lti_for_zero_income_is_capped() -> None:
    assert compute_lti(series(120), series(0)).iloc[0] == config.LTI_CAP


def test_add_engineered_features_appends_all_columns(applicant_frame: pd.DataFrame) -> None:
    featured = add_engineered_features(applicant_frame)
    for column in [TOTAL_MONTHLY_INCOME, EMI, DTI, LTI]:
        assert column in featured.columns
    assert featured[EMI].iloc[0] == pytest.approx(40_000 / 360)


def test_add_engineered_features_does_not_modify_input(applicant_frame: pd.DataFrame) -> None:
    before = applicant_frame.copy()
    add_engineered_features(applicant_frame)
    pd.testing.assert_frame_equal(applicant_frame, before)


@pytest.mark.parametrize(
    ("raw", "levels", "expected"),
    [
        ("Self Employed", config.CATEGORY_LEVELS[config.EMPLOYMENT_STATUS], "Self_Employed"),
        (" semiurban ", config.CATEGORY_LEVELS[config.PROPERTY_AREA], "Semiurban"),
        ("not_graduate", config.CATEGORY_LEVELS[config.EDUCATION], "Not Graduate"),
        (3, config.CATEGORY_LEVELS[config.DEPENDENTS], "3+"),
        ("5", config.CATEGORY_LEVELS[config.DEPENDENTS], "3+"),
        ("1", config.CATEGORY_LEVELS[config.DEPENDENTS], "1"),
    ],
)
def test_canonical_category_normalises_spellings(raw: object, levels: list, expected: str) -> None:
    assert canonical_category(raw, levels) == expected


@pytest.mark.parametrize("raw", ["Divorced", None, np.nan])
def test_canonical_category_rejects_unknown_or_missing(raw: object) -> None:
    assert pd.isna(canonical_category(raw, config.CATEGORY_LEVELS[config.MARITAL_STATUS]))


def test_clean_raw_inputs_turns_impossible_values_into_missing(
    applicant_frame: pd.DataFrame,
) -> None:
    broken = applicant_frame.assign(
        ApplicantIncome=-1.0, LoanAmount=0.0, Loan_Amount_Term="abc", Credit_History=7.0
    )
    cleaned = clean_raw_inputs(broken)
    for column in [
        config.APPLICANT_INCOME,
        config.LOAN_AMOUNT,
        config.LOAN_TERM,
        config.CREDIT_HISTORY,
    ]:
        assert cleaned[column].isna().all()


def test_clean_raw_inputs_flags_missing_credit_history(applicant_frame: pd.DataFrame) -> None:
    cleaned = clean_raw_inputs(applicant_frame.assign(Credit_History=None))
    assert cleaned["Credit_History_missing"].iloc[0] == 1.0


def test_clean_raw_inputs_returns_expected_columns(applicant_frame: pd.DataFrame) -> None:
    assert list(clean_raw_inputs(applicant_frame).columns) == CLEANED_COLUMNS


def test_invalid_inputs_is_empty_for_valid_rows(applicant_frame: pd.DataFrame) -> None:
    assert invalid_inputs(applicant_frame).empty


@pytest.mark.parametrize(
    ("column", "value"),
    [
        (config.APPLICANT_INCOME, -5000),
        (config.APPLICANT_INCOME, "abc"),
        (config.LOAN_AMOUNT, 0),
        (config.LOAN_TERM, 0),
        (config.CREDIT_HISTORY, 2),
        (config.PROPERTY_AREA, "Metro"),
        (config.MARITAL_STATUS, "maybe"),
    ],
)
def test_invalid_inputs_names_the_row_and_column(
    applicant_frame: pd.DataFrame, column: str, value: object
) -> None:
    frame = pd.concat([applicant_frame, applicant_frame], ignore_index=True).astype(object)
    frame.loc[1, column] = value
    problems = invalid_inputs(frame)
    assert problems[["row", "column", "value"]].to_dict("records") == [
        {"row": 1, "column": column, "value": str(value)}
    ]
    assert problems.loc[0, "expected"]


@pytest.mark.parametrize("blank", [None, np.nan, "", "  "])
def test_invalid_inputs_allows_blanks_because_the_model_imputes_them(
    applicant_frame: pd.DataFrame, blank: object
) -> None:
    frame = applicant_frame.astype(object)
    for column in [config.LOAN_AMOUNT, config.CREDIT_HISTORY, config.PROPERTY_AREA]:
        frame.loc[0, column] = blank
    assert invalid_inputs(frame).empty


def test_invalid_inputs_accepts_spellings_the_cleaner_understands(
    applicant_frame: pd.DataFrame,
) -> None:
    frame = applicant_frame.astype(object)
    frame.loc[0, config.DEPENDENTS] = "5"
    frame.loc[0, config.PROPERTY_AREA] = " semiurban "
    frame.loc[0, config.CREDIT_HISTORY] = "1.0"
    assert invalid_inputs(frame).empty
