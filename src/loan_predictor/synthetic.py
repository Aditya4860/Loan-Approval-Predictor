from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from loan_predictor import config

APPROVAL_CUTOFF = 1.5
AFFORDABILITY_LIMIT = 0.4
CREDIT_GOOD_SHARE = 0.85
RULE_WEIGHTS = {
    "credit_good": 3.0,
    "unaffordable": -2.0,
    "graduate": 0.5,
    "salaried": 0.5,
    "semiurban": 0.3,
}


def generate_synthetic_loan_data(
    num_samples: int = 5000, seed: int = config.RANDOM_SEED
) -> pd.DataFrame:
    """Recreate the generator that produced data/raw/loan_data.csv, row for row."""
    rng = np.random.RandomState(seed)
    applicant_income = rng.lognormal(mean=8.5, sigma=0.8, size=num_samples)
    has_coapplicant = rng.choice([True, False], size=num_samples, p=[0.4, 0.6])
    coapplicant_draw = rng.lognormal(mean=8.0, sigma=0.7, size=num_samples)
    coapplicant_income = np.where(has_coapplicant, coapplicant_draw, 0.0)
    total_income = applicant_income + coapplicant_income
    base_loan = total_income * rng.uniform(1.0, 3.5, size=num_samples) / 1000.0
    loan_amount = np.maximum(base_loan + rng.normal(0, 50, size=num_samples), 10.0)
    loan_term = rng.choice(
        config.LOAN_TERM_OPTIONS, size=num_samples, p=[0.05, 0.1, 0.15, 0.1, 0.55, 0.05]
    )
    credit_history = rng.choice([1.0, 0.0], size=num_samples, p=[0.85, 0.15])
    employment = rng.choice(["Self_Employed", "Salaried"], size=num_samples, p=[0.2, 0.8])
    marital = rng.choice(["Yes", "No"], size=num_samples, p=[0.65, 0.35])
    dependents = rng.choice(["0", "1", "2", "3+"], size=num_samples, p=[0.55, 0.2, 0.15, 0.1])
    education = rng.choice(["Graduate", "Not Graduate"], size=num_samples, p=[0.75, 0.25])
    area = rng.choice(["Urban", "Semiurban", "Rural"], size=num_samples, p=[0.35, 0.4, 0.25])

    payment_to_income = (loan_amount * 1000 / loan_term) / (total_income / 12)
    score = (
        RULE_WEIGHTS["credit_good"] * credit_history
        + RULE_WEIGHTS["unaffordable"] * (payment_to_income > AFFORDABILITY_LIMIT)
        + RULE_WEIGHTS["graduate"] * (education == "Graduate")
        + RULE_WEIGHTS["salaried"] * (employment == "Salaried")
        + RULE_WEIGHTS["semiurban"] * (area == "Semiurban")
    )
    approved = score + rng.normal(0, 1.0, size=num_samples) > APPROVAL_CUTOFF

    frame = pd.DataFrame(
        {
            config.APPLICANT_INCOME: applicant_income,
            config.COAPPLICANT_INCOME: coapplicant_income,
            config.LOAN_AMOUNT: loan_amount,
            config.LOAN_TERM: loan_term,
            config.CREDIT_HISTORY: credit_history,
            config.EMPLOYMENT_STATUS: employment,
            config.MARITAL_STATUS: marital,
            config.DEPENDENTS: dependents,
            config.EDUCATION: education,
            config.PROPERTY_AREA: area,
            config.TARGET_COLUMN: np.where(approved, config.APPROVED_LABEL, config.REJECTED_LABEL),
        }
    )
    frame = frame.round({config.APPLICANT_INCOME: 0, config.COAPPLICANT_INCOME: 0})
    frame = frame.round({config.LOAN_AMOUNT: 0})
    frame.loc[rng.choice([True, False], size=num_samples, p=[0.05, 0.95]), config.LOAN_AMOUNT] = (
        np.nan
    )
    frame.loc[
        rng.choice([True, False], size=num_samples, p=[0.08, 0.92]), config.CREDIT_HISTORY
    ] = np.nan
    return frame


def write_new_dataset(path: Path, num_samples: int = 5000) -> None:
    """Write a freshly generated dataset to a new file; refuses to overwrite existing data."""
    if path.exists():
        raise FileExistsError(f"{path} already exists; original data files are never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_synthetic_loan_data(num_samples).to_csv(path, index=False)


def unaffordable_flag(frame: pd.DataFrame) -> pd.Series:
    """Apply the generator's affordability test (with its original /12 unit error)."""
    income = frame[config.APPLICANT_INCOME] + frame[config.COAPPLICANT_INCOME]
    payment = frame[config.LOAN_AMOUNT] * 1000 / frame[config.LOAN_TERM]
    ratio = payment / (income / 12)
    return (ratio > AFFORDABILITY_LIMIT).astype(float).where(ratio.notna())


def rule_high_risk_probability(frame: pd.DataFrame, unaffordable_rate: float) -> np.ndarray:
    """P(rejected | observed inputs) under the true generating rule; the noise ceiling."""
    fixed_part = (
        RULE_WEIGHTS["graduate"] * (frame[config.EDUCATION] == "Graduate")
        + RULE_WEIGHTS["salaried"] * (frame[config.EMPLOYMENT_STATUS] == "Salaried")
        + RULE_WEIGHTS["semiurban"] * (frame[config.PROPERTY_AREA] == "Semiurban")
    ).to_numpy(dtype=float)
    credit = frame[config.CREDIT_HISTORY].to_numpy(dtype=float)
    flag = unaffordable_flag(frame).to_numpy(dtype=float)
    credit_outcomes = [(1.0, CREDIT_GOOD_SHARE), (0.0, 1.0 - CREDIT_GOOD_SHARE)]
    flag_outcomes = [(1.0, unaffordable_rate), (0.0, 1.0 - unaffordable_rate)]
    probability = np.zeros(len(frame))
    for credit_value, credit_weight in credit_outcomes:
        credit_mask = np.where(np.isnan(credit), credit_weight, credit == credit_value)
        for flag_value, flag_weight in flag_outcomes:
            flag_mask = np.where(np.isnan(flag), flag_weight, flag == flag_value)
            score = (
                fixed_part
                + RULE_WEIGHTS["credit_good"] * credit_value
                + RULE_WEIGHTS["unaffordable"] * flag_value
            )
            probability += credit_mask * flag_mask * norm.cdf(APPROVAL_CUTOFF - score)
    return probability
