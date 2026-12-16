import json
from pathlib import Path

import pandas as pd

from loan_predictor import config
from loan_predictor.predict import load_model_bundle, predict_applicants

FIXTURE_PATH = config.PROJECT_ROOT / "tests" / "fixtures" / "regression_cases.json"
EDGE_CASES = [
    {
        "ApplicantIncome": 0.0,
        "CoapplicantIncome": 0.0,
        "LoanAmount": 120.0,
        "Loan_Amount_Term": 360,
        "Credit_History": 1.0,
        "Employment_Status": "Salaried",
        "Marital_Status": "No",
        "Dependents": "0",
        "Education": "Graduate",
        "Property_Area": "Urban",
    },
    {
        "ApplicantIncome": 5000.0,
        "CoapplicantIncome": 1500.0,
        "LoanAmount": None,
        "Loan_Amount_Term": 240,
        "Credit_History": None,
        "Employment_Status": "Self_Employed",
        "Marital_Status": "Yes",
        "Dependents": "3+",
        "Education": "Not Graduate",
        "Property_Area": "Rural",
    },
]


def read_batch(path: Path) -> pd.DataFrame:
    """A batch CSV with Dependents kept as text."""
    return pd.read_csv(path, dtype={config.DEPENDENTS: "str"})


def regression_inputs() -> pd.DataFrame:
    """Demo applicants, large legacy loans, and edge cases with zero income or missing values."""
    batches = [read_batch(config.SAMPLE_BATCH_PATH), read_batch(config.LEGACY_SAMPLE_BATCH_PATH)]
    return pd.concat([*batches, pd.DataFrame(EDGE_CASES)], ignore_index=True)


def main() -> None:
    """Snapshot the current model's outputs so unintended changes fail a test."""
    inputs = regression_inputs()
    results = predict_applicants(inputs, load_model_bundle(), with_reasons=True)
    cases = [
        {
            "input": {key: (None if pd.isna(value) else value) for key, value in row.items()},
            "expected_risk_probability": result["risk_probability"],
            "expected_decision": result["decision"],
            "expected_top_reason": result["reasons"][0]["feature"],
        }
        for row, result in zip(inputs.to_dict(orient="records"), results, strict=True)
    ]
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(cases, indent=2, default=float))
    print(f"Wrote {len(cases)} cases to {FIXTURE_PATH}")


if __name__ == "__main__":
    main()
