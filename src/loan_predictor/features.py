import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from loan_predictor import config

CREDIT_HISTORY_MISSING = "Credit_History_missing"
TOTAL_MONTHLY_INCOME = "total_monthly_income"
EMI = "emi"
DTI = "dti"
LTI = "lti"
ENGINEERED_COLUMNS = [TOTAL_MONTHLY_INCOME, EMI, DTI, LTI]
SKEWED_COLUMNS = [*config.RAW_NUMERIC_COLUMNS[:3], TOTAL_MONTHLY_INCOME, EMI, DTI, LTI]
UNSKEWED_COLUMNS = [config.LOAN_TERM, config.CREDIT_HISTORY, CREDIT_HISTORY_MISSING]
CLEANED_COLUMNS = [*config.FEATURE_COLUMNS, CREDIT_HISTORY_MISSING]
VALID_CREDIT_HISTORY = {0.0, 1.0}
EXPECTED_VALUES = {
    config.APPLICANT_INCOME: "a number, at least 0",
    config.COAPPLICANT_INCOME: "a number, at least 0",
    config.LOAN_AMOUNT: "a number above 0 (₹ thousands)",
    config.LOAN_TERM: "a number of months above 0",
    config.CREDIT_HISTORY: "1 (meets guidelines) or 0 (does not)",
    **{column: "one of " + ", ".join(levels) for column, levels in config.CATEGORY_LEVELS.items()},
}
INVALID_INPUT_COLUMNS = ["row", "column", "value", "expected"]
PREPROCESSING_STEPS = ("clean", "impute", "engineer", "encode")


def total_monthly_income(applicant_income: pd.Series, coapplicant_income: pd.Series) -> pd.Series:
    """Combined monthly income of applicant and co-applicant, in rupees."""
    return applicant_income + coapplicant_income


def compute_emi(loan_amount_thousands: pd.Series, term_months: pd.Series) -> pd.Series:
    """Principal-only monthly instalment in rupees; NaN when the term is not positive."""
    valid_term = term_months.where(term_months > 0)
    return loan_amount_thousands * config.LOAN_AMOUNT_UNIT_RUPEES / valid_term


def safe_ratio(numerator: pd.Series, denominator: pd.Series, cap: float) -> pd.Series:
    """Divide and clip to [0, cap]; a known zero or negative denominator maps to the cap."""
    non_positive = denominator.notna() & (denominator <= 0)
    ratio = numerator / denominator.where(~non_positive)
    ratio = ratio.mask(non_positive & (numerator > 0), cap)
    ratio = ratio.mask(non_positive & (numerator == 0), 0.0)
    return ratio.clip(lower=0.0, upper=cap)


def compute_dti(emi: pd.Series, monthly_income: pd.Series) -> pd.Series:
    """Debt-to-income: monthly instalment divided by total monthly income."""
    return safe_ratio(emi, monthly_income, config.DTI_CAP)


def compute_lti(loan_amount_thousands: pd.Series, monthly_income: pd.Series) -> pd.Series:
    """Loan-to-income: loan principal in rupees divided by total annual income."""
    loan_rupees = loan_amount_thousands * config.LOAN_AMOUNT_UNIT_RUPEES
    return safe_ratio(loan_rupees, monthly_income * config.MONTHS_PER_YEAR, config.LTI_CAP)


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Append total income, EMI, DTI and LTI computed from the raw application fields."""
    featured = frame.copy()
    income = total_monthly_income(
        featured[config.APPLICANT_INCOME], featured[config.COAPPLICANT_INCOME]
    )
    emi = compute_emi(featured[config.LOAN_AMOUNT], featured[config.LOAN_TERM])
    featured[TOTAL_MONTHLY_INCOME] = income
    featured[EMI] = emi
    featured[DTI] = compute_dti(emi, income)
    featured[LTI] = compute_lti(featured[config.LOAN_AMOUNT], income)
    return featured


def canonical_key(value: str) -> str:
    """Case-, space- and punctuation-insensitive key for matching category spellings."""
    return "".join(
        character for character in value.lower() if character.isalnum() or character == "+"
    )


def canonical_category(value: object, levels: list[str]) -> object:
    """Map a raw category spelling onto one of the known levels, or NaN if unrecognised."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text.isdigit() and levels == config.CATEGORY_LEVELS[config.DEPENDENTS] and int(text) >= 3:
        return "3+"
    lookup = {canonical_key(level): level for level in levels}
    return lookup.get(canonical_key(text), np.nan)


def to_number(values: pd.Series) -> pd.Series:
    """Convert to float, turning unparsable entries into NaN."""
    return pd.to_numeric(values, errors="coerce").astype(float)


def clean_raw_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce types, turn impossible values into NaN and add a credit-history-missing flag."""
    cleaned = pd.DataFrame(index=frame.index)
    for column in [config.APPLICANT_INCOME, config.COAPPLICANT_INCOME]:
        values = to_number(frame[column])
        cleaned[column] = values.where(values >= 0)
    for column in [config.LOAN_AMOUNT, config.LOAN_TERM]:
        values = to_number(frame[column])
        cleaned[column] = values.where(values > 0)
    credit = to_number(frame[config.CREDIT_HISTORY])
    cleaned[config.CREDIT_HISTORY] = credit.where(credit.isin(VALID_CREDIT_HISTORY))
    for column, levels in config.CATEGORY_LEVELS.items():
        mapped = frame[column].map(lambda value, known=levels: canonical_category(value, known))
        cleaned[column] = mapped.astype(object)
    cleaned[CREDIT_HISTORY_MISSING] = cleaned[config.CREDIT_HISTORY].isna().astype(float)
    return cleaned[CLEANED_COLUMNS]


def is_blank(values: pd.Series) -> pd.Series:
    """True where a raw value is absent or an empty string."""
    return values.isna() | (values.astype(str).str.strip() == "")


def invalid_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Present values that the cleaning step would discard, one row per problem; blanks are fine."""
    cleaned = clean_raw_inputs(frame)
    problems = [
        {
            "row": index,
            "column": column,
            "value": str(frame.at[index, column]),
            "expected": EXPECTED_VALUES[column],
        }
        for column in config.FEATURE_COLUMNS
        for index in frame.index[~is_blank(frame[column]) & cleaned[column].isna()]
    ]
    return pd.DataFrame(problems, columns=INVALID_INPUT_COLUMNS).sort_values(
        ["row", "column"], ignore_index=True
    )


def cleaned_feature_names(transformer: object, input_features: object) -> list[str]:
    """Column names produced by the cleaning step."""
    return CLEANED_COLUMNS


def engineered_feature_names(transformer: object, input_features: object) -> list[str]:
    """Column names produced by the feature engineering step."""
    return [*list(input_features), *ENGINEERED_COLUMNS]


def build_imputer() -> ColumnTransformer:
    """Median for numeric fields, most frequent for credit history and categories."""
    return ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), config.RAW_NUMERIC_COLUMNS),
            ("credit", SimpleImputer(strategy="most_frequent"), [config.CREDIT_HISTORY]),
            ("flag", "passthrough", [CREDIT_HISTORY_MISSING]),
            ("categorical", SimpleImputer(strategy="most_frequent"), config.CATEGORICAL_COLUMNS),
        ],
        verbose_feature_names_out=False,
    )


def build_encoder() -> ColumnTransformer:
    """Log-scale skewed amounts, standardise numerics and one-hot encode categories."""
    skewed = Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    categories = [config.CATEGORY_LEVELS[column] for column in config.CATEGORICAL_COLUMNS]
    return ColumnTransformer(
        [
            ("skewed", skewed, SKEWED_COLUMNS),
            ("numeric", StandardScaler(), UNSKEWED_COLUMNS),
            (
                "categorical",
                OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=False),
                config.CATEGORICAL_COLUMNS,
            ),
        ],
        verbose_feature_names_out=False,
    )


def build_preprocessor() -> Pipeline:
    """The single preprocessing pipeline shared by training, the API and the app."""
    return Pipeline(
        [
            (
                "clean",
                FunctionTransformer(clean_raw_inputs, feature_names_out=cleaned_feature_names),
            ),
            ("impute", build_imputer()),
            (
                "engineer",
                FunctionTransformer(
                    add_engineered_features, feature_names_out=engineered_feature_names
                ),
            ),
            ("encode", build_encoder()),
        ]
    ).set_output(transform="pandas")


def preprocessing_part(model_pipeline: Pipeline) -> Pipeline:
    """The fitted preprocessing steps of a model pipeline, without resampling or classifier."""
    return Pipeline(
        [(name, step) for name, step in model_pipeline.steps if name in PREPROCESSING_STEPS]
    )


def human_readable_features(preprocessor: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    """Cleaned, imputed and engineered values before scaling, for display and explanations."""
    return preprocessor[:-1].transform(frame)
